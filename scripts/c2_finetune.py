#!/usr/bin/env python
"""Fine-tune Ariadne with the C2 conservation loss (docs/curve_hypothesis.md, Section 6). GitHub Actions only
(.github/workflows/finetune-c2.yml); locally only for a one-step check.

    python scripts/integrability_build.py --split spectral_train --n 20,20,30 --eps 0 --no-tokens
    python scripts/c2_finetune.py --split spectral_train --n 20,20,30 --out c2_out --minutes 300

Loss per step, over all windows of B KdV (eps = 0) trajectories: relative MSE of the context decode (decoders
frozen) + alpha * within/total variance ratio + beta * decorrelation of K learned window functionals
(ariadne_cpu.integrable.c2).
Trainable: the encoder (tokenizer group incl. heads) and the encoder context; the codebook and decoders stay fixed,
so the fine-tuned tokens decode with the official decoder. Memory is one window's graph: pass 1 computes every
window's functionals without gradients, the gradient dL/dF is taken on those, and pass 2 back-propagates each window's
rec / N + <f_w, dL/df_w> separately, which is the exact gradient of the batch loss.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from ariadne_cpu import geometry
from ariadne_cpu._upstream.joint.model import build_from_checkpoint
from ariadne_cpu.integrable import c2, probe_store
from ariadne_cpu.integrable.systems import SYSTEMS
from ariadne_cpu.runtime import load_checkpoint, sha256_file

FAMS = ("single", "pair", "mixed")


def trajectories(root, split, counts):
    norm = SYSTEMS["kdv"].normalisation()
    out = []
    for fam, n in zip(FAMS, counts, strict=True):
        for i in range(n):
            u = probe_store.load_field(root, split, fam, i, 0.0)["u"]
            ws = np.split(u, u.shape[1] // probe_store.W, axis=1)
            out.append([np.ascontiguousarray(norm.forward(w), np.float32) for w in ws])
    return out


class Runner:
    def __init__(self, model, heads):
        self.model, self.heads = model, heads
        self.dec_b = geometry.decode_batch()
        self.si = geometry.scatter_index()

    def window(self, y, grad):
        """-> (f (K,), relative MSE, relative L1) of one normalised window."""
        with torch.set_grad_enabled(grad):
            tk = self.model.tokens(geometry.encode_batch(y), use_ctx=True, grad=grad)
            out, _ = self.model.decode_ctx(tk["z"], self.dec_b, chunk=1 << 18)
            t = torch.from_numpy(y.ravel()[self.si])
            rec = ((out - t) ** 2).mean() / (t ** 2).mean()
            l1 = (out - t).abs().mean() / t.abs().mean()
            return self.heads(tk["z"]), rec, l1

    @torch.no_grad()
    def measure(self, trajs):
        F, traj, rec, l1 = [], [], [], []
        for j, ws in enumerate(trajs):
            for y in ws:
                f, r, a = self.window(y, False)
                F.append(f)
                traj.append(j)
                rec.append(float(r))
                l1.append(float(a))
        return torch.stack(F), torch.tensor(traj), float(np.mean(rec)), float(np.mean(l1))


def evaluate(run, trajs, alpha, beta):
    F, traj, rec, l1 = run.measure(trajs)
    ratio, dec = c2.conservation_loss(F, traj)
    return dict(ratio=float(ratio), decor=float(dec), rec=rec, rel_l1=l1, loss=rec + alpha * float(ratio)
                + beta * float(dec))


def save(path, ck, model, heads, info):
    keep = {k: ck[k] for k in ("config", "phase") if k in ck}
    torch.save(dict(keep, model=model.state_dict(), c2=dict(info, heads=heads.state_dict())), path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="spectral_train")
    ap.add_argument("--n", required=True, help="trajectories per family: single,pair,mixed (eps = 0 only)")
    ap.add_argument("--n-val", type=int, default=6, help="trajectories held out for validation (taken from the end)")
    ap.add_argument("--root", default=".cache/ariadne_cpu/integrability")
    ap.add_argument("--checkpoint", default=os.environ.get("ARIADNE_CPU_CHECKPOINT",
                                                           "upstream/ariadne/weights/ariadne_final.pt"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-5, help="encoder learning rate")
    ap.add_argument("--lr-heads", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=4, help="trajectories per step")
    ap.add_argument("--steps", type=int, default=10 ** 6)
    ap.add_argument("--minutes", type=float, default=300.0, help="wall-time budget for training steps")
    ap.add_argument("--val-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "w")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")

    trajs = trajectories(Path(a.root), a.split, [int(c) for c in a.n.split(",")])
    if a.n_val < 2 or len(trajs) - a.n_val < a.batch:
        raise SystemExit("need >= 2 validation trajectories and >= --batch training trajectories")
    # interleave families before the split so validation is not all 'mixed'
    order = rng.permutation(len(trajs))
    train, val = [trajs[i] for i in order[:-a.n_val]], [trajs[i] for i in order[-a.n_val:]]
    ck = load_checkpoint(a.checkpoint)
    model = build_from_checkpoint(ck, "cpu")
    model.requires_grad_(False)
    groups = model.param_groups()
    enc = groups["tok"] + groups["enc_ctx"]
    for p in enc:
        p.requires_grad_(True)
    heads = c2.Heads(model.tok.nm + 1, a.k)
    opt = torch.optim.Adam([dict(params=enc, lr=a.lr), dict(params=heads.parameters(), lr=a.lr_heads)])
    run = Runner(model, heads)
    info = dict(vars(a), checkpoint_sha256=sha256_file(a.checkpoint), n_train=len(train), n_val=len(val),
                trainable=int(sum(p.numel() for p in enc)), windows_per_traj=[len(t) for t in trajs])
    log(json.dumps({k: v for k, v in info.items() if k != "windows_per_traj"}))
    hist = dict(info=info, val=[], steps=[])

    t0 = time.perf_counter()
    v = evaluate(run, val, a.alpha, a.beta)
    hist["val"].append(dict(step=0, seconds=time.perf_counter() - t0, **v))
    log(f"[val] step 0 {json.dumps(v)}  ({time.perf_counter() - t0:.0f} s)")
    t_train, step, last = time.perf_counter(), 0, 0.0
    while step < a.steps and (time.perf_counter() - t_train + last) / 60 < a.minutes:
        ts = time.perf_counter()
        batch = [train[i] for i in rng.choice(len(train), a.batch, replace=False)]
        F, traj, _, _ = run.measure(batch)                           # pass 1: no gradients
        Fl = F.clone().requires_grad_(True)
        ratio, dec = c2.conservation_loss(Fl, traj)
        (a.alpha * ratio + a.beta * dec).backward()
        G = Fl.grad
        opt.zero_grad()
        n, recs = len(traj), []
        for w, y in enumerate(y for ws in batch for y in ws):        # pass 2: one window's graph at a time
            f, rec, _ = run.window(y, True)
            (rec / n + (f * G[w]).sum()).backward()
            recs.append(float(rec))
        opt.step()
        step += 1
        last = time.perf_counter() - ts
        rec = float(np.mean(recs))
        hist["steps"].append(dict(step=step, seconds=last, windows=n, ratio=float(ratio), decor=float(dec), rec=rec))
        log(f"[step {step}] windows {n} ratio {float(ratio):.4f} decor {float(dec):.4f} rec {rec:.3e}  {last:.0f} s")
        if step % a.val_every == 0:
            v = evaluate(run, val, a.alpha, a.beta)
            hist["val"].append(dict(step=step, **v))
            log(f"[val] step {step} {json.dumps(v)}")
            save(out / "c2_checkpoint.pt", ck, model, heads, info)
    if not hist["val"] or hist["val"][-1]["step"] != step:
        v = evaluate(run, val, a.alpha, a.beta)
        hist["val"].append(dict(step=step, **v))
        log(f"[val] step {step} {json.dumps(v)}")
    save(out / "c2_checkpoint.pt", ck, model, heads, info)
    hist["train_seconds"] = time.perf_counter() - t_train
    (out / "train.json").write_text(json.dumps(hist, indent=1))
    log(f"done: {step} steps in {hist['train_seconds']:.0f} s")


if __name__ == "__main__":
    main()
