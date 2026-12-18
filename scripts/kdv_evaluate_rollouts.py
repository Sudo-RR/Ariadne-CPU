#!/usr/bin/env python
"""Evaluate learned KdV rollouts in token space against ground truth, the tokenizer floor and persistence.

    python scripts/kdv_evaluate_rollouts.py --model .cache/ariadne_cpu/runs/kdv_evo/best.pt --n 10 \
        --out benchmarks/results/kdv_evolution/pilot

For each test trajectory (8 windows): window 0 is encoded from the truth; the model predicts windows 1..7, each snapped
to tokens before the next step; every window is decoded by Ariadne. Compared per horizon k with
  oracle       Ariadne's reconstruction of the TRUE window k (the floor any token-space model can reach)
  persistence  window k = window 0 (repeat the last known state)
Metrics: rel-L1 / rel-L2 / max abs vs truth; per-row conserved charges I1-I3 (median relative error); Lax bound states
at each window's centre row (kappa error, count mismatch); largest-soliton speed from peak tracking inside each window.
Physics is used only here, never in training.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ariadne_cpu import Tokenizer
from ariadne_cpu.integrable import kdv_data, token_data
from ariadne_cpu.integrable.evolution import LatentEvolution, Quantizer, ids_to_latents, rollout
from ariadne_cpu.normalise import from_dict
from ariadne_cpu.physics import kdv

L, DT = kdv_data.L, kdv_data.DT_ROW


def decode(codec, norm, morph, amp):
    return norm.inverse(codec.decode_normalised(np.asarray(morph, np.int64), np.asarray(amp, np.int64)))


def speed_of_largest(u):
    """Speed of the tallest peak across the window's rows (periodic unwrapping), or None if no clear peak."""
    pos = []
    for m in range(u.shape[1]):
        f = kdv.find_solitons(u[:, m], L, min_height=0.3)
        if not f:
            return None
        pos.append(f[0][0])
    p = np.unwrap(np.asarray(pos) * 2 * np.pi / L) * L / (2 * np.pi)
    return float(np.polyfit(np.arange(len(p)) * DT, p, 1)[0])


def window_metrics(pred, truth):
    e = pred - truth
    Qp, Qt = kdv.charges(pred.T, L), kdv.charges(truth.T, L)
    kt = kdv.bound_state_kappas(truth[:, 64], L, threshold=0.02)
    kp = kdv.bound_state_kappas(pred[:, 64], L, threshold=0.02)
    n = min(len(kt), len(kp))
    st, sp = speed_of_largest(truth), speed_of_largest(pred)
    return dict(rel_l1=float(np.abs(e).sum() / np.abs(truth).sum()),
                rel_l2=float(np.sqrt((e ** 2).sum() / (truth ** 2).sum())), max_abs=float(np.abs(e).max()),
                charge_rel_err=[float(np.median(np.abs(Qp[:, j] - Qt[:, j]) / np.abs(Qt[:, j]))) for j in range(3)],
                kappa_abs_err=(float(np.abs(kp[:n] - kt[:n]).mean()) if n else None),
                kappa_count_true=int(len(kt)), kappa_count_pred=int(len(kp)),
                speed_true=st, speed_pred=sp, speed_err=(abs(sp - st) if st is not None and sp is not None else None))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="upstream/ariadne/weights/ariadne_final.pt")
    ap.add_argument("--cache", default=".cache/ariadne_cpu/kdv_tokens")
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=10, help="test trajectories per IC kind")
    ap.add_argument("--test-total", type=int, default=30, help="test trajectories per kind in the dataset")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    codec = Tokenizer.from_checkpoint(a.checkpoint, threads=a.threads)
    norm = from_dict(json.loads((Path(a.cache) / "normalisation.json").read_text()))
    q = Quantizer(codec)
    ck = torch.load(a.model, map_location="cpu", weights_only=True)
    model = LatentEvolution(ck["width"], ck["depth"])
    model.load_state_dict(ck["state"])
    trs = [t for t in token_data.build(codec, norm, "test", a.test_total, 8, a.cache, log=None) if t["index"] < a.n]
    rows, t0 = [], time.perf_counter()
    example = None
    for ti, tr in enumerate(trs):
        z = torch.from_numpy(ids_to_latents(codec, tr["morph"][:1], tr["amp"][:1]))
        preds = rollout(model, q, z, steps=7)
        truth_w = [tr["u"][:, 128 * k:128 * (k + 1)].astype(np.float64) for k in range(8)]
        persist = decode(codec, norm, tr["morph"][0], tr["amp"][0])
        stitched = {"model": [persist], "oracle": [persist], "truth": [truth_w[0]]}
        for k in range(1, 8):
            m, am = q.ids(preds[k - 1])
            pm = decode(codec, norm, m[0], am[0])
            po = decode(codec, norm, tr["morph"][k], tr["amp"][k])
            for name, p in (("model", pm), ("oracle", po), ("persistence", persist)):
                rows.append(dict(trajectory=f"{tr['kind']}_{tr['index']}", kind=tr["kind"], horizon=k, method=name,
                                 **window_metrics(p, truth_w[k])))
            stitched["model"].append(pm)
            stitched["oracle"].append(po)
            stitched["truth"].append(truth_w[k])
        if example is None and tr["kind"] == "soliton":
            example = {k: np.concatenate(v, axis=1) for k, v in stitched.items()}
        print(f"[eval] {ti + 1}/{len(trs)} trajectories, {time.perf_counter() - t0:.0f} s", flush=True)

    def agg(sel, key):
        v = [r[key] for r in sel if r[key] is not None]
        return float(np.median(v)) if v else None
    summary = {}
    for name in ("model", "oracle", "persistence"):
        for kind in ("soliton", "bumps", "all"):
            for k in range(1, 8):
                sel = [r for r in rows if r["method"] == name and r["horizon"] == k and (kind == "all" or r["kind"] == kind)]
                summary.setdefault(name, {}).setdefault(kind, {})[k] = dict(
                    rel_l1=agg(sel, "rel_l1"), rel_l2=agg(sel, "rel_l2"), max_abs=agg(sel, "max_abs"),
                    I1=float(np.median([r["charge_rel_err"][0] for r in sel])),
                    I2=float(np.median([r["charge_rel_err"][1] for r in sel])),
                    I3=float(np.median([r["charge_rel_err"][2] for r in sel])),
                    kappa_abs_err=agg(sel, "kappa_abs_err"),
                    kappa_count_match=float(np.mean([r["kappa_count_true"] == r["kappa_count_pred"] for r in sel])),
                    speed_err=agg(sel, "speed_err"), n=len(sel))
    rep = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), model=str(a.model), n_trajectories=len(trs),
               window_time=128 * DT, summary=summary, rows=rows)
    (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    if example is not None:
        np.savez_compressed(out / "example_soliton.npz", **example)
    Lr = ["# KdV latent-evolution rollouts", "",
          f"{len(trs)} test trajectories (soliton + bump ICs), 7 predicted windows of {128 * DT:g} time units each; "
          "medians over trajectories. oracle = Ariadne reconstruction of the true window (tokenizer floor); "
          "persistence = repeat window 0.", ""]
    for kind in ("all", "soliton", "bumps"):
        Lr += [f"## {kind}", "", "| horizon | method | rel-L1 | max abs | I1 / I2 / I3 rel err | kappa err (count match) | largest-soliton speed err |",
               "|---|---|---|---|---|---|---|"]
        for k in (1, 2, 4, 7):
            for name in ("model", "oracle", "persistence"):
                s = summary[name][kind][k]
                ke = "NA" if s["kappa_abs_err"] is None else f"{s['kappa_abs_err']:.3f}"
                se = "NA" if s["speed_err"] is None else f"{s['speed_err']:.3f}"
                Lr.append(f"| {k} | {name} | {100 * s['rel_l1']:.2f} % | {s['max_abs']:.3f} | {s['I1']:.1e} / {s['I2']:.1e} / "
                          f"{s['I3']:.1e} | {ke} ({100 * s['kappa_count_match']:.0f} %) | {se} |")
        Lr.append("")
    (out / "report.md").write_text("\n".join(Lr) + "\n", encoding="utf-8")
    print("\n".join(Lr[:20]))


if __name__ == "__main__":
    main()
