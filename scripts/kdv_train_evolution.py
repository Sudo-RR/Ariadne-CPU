#!/usr/bin/env python
"""Train the latent evolution model on tokenised KdV trajectories (window k -> window k+1).

    python scripts/kdv_train_evolution.py --epochs 150 --out .cache/ariadne_cpu/runs/kdv_evo

Data: the cached token dataset (scripts/kdv_build_tokens.py). Loss: MSE on latents (no physics, E4). Every epoch:
validation MSE and token agreement of the SNAPPED prediction with the true next window's tokens (morphology id exact,
amplitude level exact, mean |amplitude level error|), plus the persistence baseline (next = current) for reference.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from ariadne_cpu import Tokenizer
from ariadne_cpu.integrable import token_data
from ariadne_cpu.integrable.evolution import LatentEvolution, Quantizer, ids_to_latents
from ariadne_cpu.normalise import from_dict


def load_split(codec, norm, cache, split, n, nw):
    trs = token_data.build(codec, norm, split, n, nw, cache, log=None)
    z = np.stack([ids_to_latents(codec, t["morph"], t["amp"]) for t in trs])               # (T, W, 9, 32, 32)
    ids = np.stack([np.stack([t["morph"], t["amp"]], 1) for t in trs])                     # (T, W, 2, 1024)
    return z, ids


def pairs(z, ids):
    x = torch.from_numpy(z[:, :-1].reshape(-1, *z.shape[2:]))
    y = torch.from_numpy(z[:, 1:].reshape(-1, *z.shape[2:]))
    yid = torch.from_numpy(ids[:, 1:].reshape(-1, 2, 1024).astype(np.int64))
    xid = torch.from_numpy(ids[:, :-1].reshape(-1, 2, 1024).astype(np.int64))
    return x, y, xid, yid


def token_agreement(q, pred, yid):
    m, a = q.ids(pred)
    return dict(morph=float((m == yid[:, 0]).float().mean()), amp=float((a == yid[:, 1]).float().mean()),
                amp_abs_dlevel=float((a - yid[:, 1]).abs().float().mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="upstream/ariadne/weights/ariadne_final.pt")
    ap.add_argument("--cache", default=".cache/ariadne_cpu/kdv_tokens")
    ap.add_argument("--train", type=int, default=150)
    ap.add_argument("--val", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=None,
                    help="time budget: cosine learning rate over WALL TIME (3 %% warm-up) and stop before the budget "
                         "ends (--epochs becomes an upper bound); for runners with a job time limit")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    import platform
    env = dict(platform=platform.platform(), processor=platform.processor(), python=platform.python_version(),
               torch=torch.__version__, threads=torch.get_num_threads())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    codec = Tokenizer.from_checkpoint(a.checkpoint, threads=a.threads)
    norm = from_dict(json.loads((Path(a.cache) / "normalisation.json").read_text()))
    q = Quantizer(codec)
    xtr, ytr, _, _ = pairs(*load_split(codec, norm, a.cache, "train", a.train, 6))
    xva, yva, xid_va, yid_va = pairs(*load_split(codec, norm, a.cache, "val", a.val, 6))
    print(f"[evo] train pairs {len(xtr)}, val pairs {len(xva)}", flush=True)
    model = LatentEvolution(a.width, a.depth)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps_per_epoch = math.ceil(len(xtr) / a.batch)
    budget = None if a.max_minutes is None else 60.0 * a.max_minutes
    sched = (torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps_per_epoch)
             if budget is None else None)

    def time_lr(elapsed):                          # warm-up then cosine to 2 % of the peak over the wall-time budget
        f = min(1.0, elapsed / budget)
        warm = min(1.0, elapsed / (0.03 * budget))
        return a.lr * warm * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * f)))
    with torch.no_grad():
        persistence = dict(mse=float(((xva - yva) ** 2).mean()), **token_agreement(q, xva, yid_va))
    print(f"[evo] {n_params:,} parameters; persistence baseline on val: {persistence}", flush=True)
    hist, best, t0 = [], math.inf, time.perf_counter()
    g = torch.Generator().manual_seed(a.seed)
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(xtr), generator=g)
        tl = 0.0
        for i in range(0, len(xtr), a.batch):
            idx = perm[i:i + a.batch]
            loss = ((model(xtr[idx]) - ytr[idx]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if budget is None:
                opt.step()
                sched.step()
            else:
                for gp in opt.param_groups:
                    gp["lr"] = time_lr(time.perf_counter() - t0)
                opt.step()
            tl += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            pv = model(xva)
            vl = float(((pv - yva) ** 2).mean())
            ag = token_agreement(q, pv, yid_va)
        hist.append(dict(epoch=ep + 1, train_mse=tl / len(xtr), val_mse=vl, **{f"val_{k}": v for k, v in ag.items()},
                         seconds=time.perf_counter() - t0))
        if vl < best:
            best = vl
            torch.save(dict(state=model.state_dict(), width=a.width, depth=a.depth, epoch=ep + 1, val_mse=vl),
                       out / "best.pt")
        torch.save(dict(state=model.state_dict(), width=a.width, depth=a.depth, epoch=ep + 1, val_mse=vl),
                   out / "last.pt")
        (out / "train.json").write_text(json.dumps(dict(args=vars(a), n_params=n_params, env=env,
                                                        persistence_val=persistence, history=hist, best_val_mse=best,
                                                        finished=False), indent=1))
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"[evo] epoch {ep + 1}: train {tl / len(xtr):.5f} val {vl:.5f} | morph {ag['morph']:.3f} amp "
                  f"{ag['amp']:.3f} |dA| {ag['amp_abs_dlevel']:.2f} | {time.perf_counter() - t0:.0f} s", flush=True)
        if budget is not None:
            spent = time.perf_counter() - t0
            if spent + (spent / (ep + 1)) * 1.2 > budget:             # the next epoch would not fit
                print(f"[evo] time budget reached after epoch {ep + 1} ({spent / 60:.1f} min)", flush=True)
                break
    rec = dict(args=vars(a), n_params=n_params, env=env, persistence_val=persistence, history=hist, best_val_mse=best,
               finished=True)
    (out / "train.json").write_text(json.dumps(rec, indent=1))
    print(f"[evo] done; best val MSE {best:.5f} (persistence {persistence['mse']:.5f})", flush=True)


if __name__ == "__main__":
    main()
