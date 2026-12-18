#!/usr/bin/env python
"""Window-stride benchmark for KdV x-t tokenisation: non-overlapping (stride T = 128 rows) vs T/2 vs T/4.

    python scripts/kdv_window_benchmark.py --out benchmarks/results/kdv_windows/pilot

Pilot trajectories (6 soliton + 6 bump ICs, 512 rows each = 4 non-overlapping windows); one affine normalisation fitted
on separate calibration trajectories. Every window start used by T and T/2 is also a T/4 start, so each window is
tokenised once (official checkpoint, FP32) and shared by the strides. Metrics:
  stitched   rel-L1, rel-L2, max abs of the stitched trajectory vs the ground truth
  u_t        error of the time difference (u[:, m+1] - u[:, m]) / dt: seams show up as spikes here; reported as overall
             rel-L2 and as the mean error at window-boundary row pairs vs elsewhere
  in-window  mean |error| by row position r (time) and column (x) inside individual windows (edge effects)
  charges    per-row relative errors of I1, I2, I3 of the stitched trajectory
  cost       windows tokenised per 128 rows, encode + decode seconds per 128 rows
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ariadne_cpu import Tokenizer
from ariadne_cpu.integrable import kdv_data, windows
from ariadne_cpu.normalise import Affine
from ariadne_cpu.physics import kdv

STRIDES = (128, 64, 32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="upstream/ariadne/weights/ariadne_final.pt")
    ap.add_argument("--n", type=int, default=6, help="trajectories per IC kind")
    ap.add_argument("--n-calib", type=int, default=4)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    kinds = ("soliton", "bumps")
    calib = [kdv_data.trajectory(k, "calibration", i) for k in kinds for i in range(a.n_calib)]
    norm = Affine.fit([w for tr in calib for w in windows.windows(tr.u, 128)[0]])
    codec = Tokenizer.from_checkpoint(a.checkpoint, threads=a.threads)
    trajs = [kdv_data.trajectory(k, "pilot", i) for k in kinds for i in range(a.n)]
    dt = kdv_data.DT_ROW
    res = {s: dict(rel_l1=[], rel_l2=[], max_abs=[], ut_rel_l2=[], seam_ut=[], interior_ut=[],
                   charge_err=[[], [], []], seconds=0.0, n_windows=0) for s in STRIDES}
    row_err, col_err = np.zeros(128), np.zeros(128)
    equiv = []                     # interior agreement of windows 32 rows (8 patches) apart, relative to the error
    n_w = 0
    t_total = time.perf_counter()
    for ti, tr in enumerate(trajs):
        ws, starts = windows.windows(tr.u, STRIDES[-1])
        rec, secs = {}, {}
        for w, s0 in zip(ws, starts, strict=True):
            t0 = time.perf_counter()
            r = codec.decode(codec.encode(w.astype(np.float32), normalisation=norm, axes=("x", "t")), dtype=np.float64)
            secs[s0] = time.perf_counter() - t0
            rec[s0] = r
            e = np.abs(r - w)
            row_err += e.mean(0)
            col_err += e.mean(1)
            n_w += 1
        for s0 in starts[:-1]:
            a_, b_ = rec[s0][:, 32 + 16:128 - 16], rec[s0 + 32][:, 16:96 - 16]     # common rows, >= 16 from edges
            truth = tr.u[:, s0 + 48:s0 + 112]
            equiv.append(float(np.abs(a_ - b_).mean() / max(np.abs(a_ - truth).mean(), 1e-30)))
        for s in STRIDES:
            st = [s0 for s0 in starts if s0 % s == 0]
            u_rec = windows.stitch([rec[s0] for s0 in st], st, tr.u.shape[1])
            err = u_rec - tr.u
            R = res[s]
            R["rel_l1"].append(float(np.abs(err).sum() / np.abs(tr.u).sum()))
            R["rel_l2"].append(float(np.sqrt((err ** 2).sum() / (tr.u ** 2).sum())))
            R["max_abs"].append(float(np.abs(err).max()))
            dut = np.diff(u_rec, axis=1) / dt - np.diff(tr.u, axis=1) / dt
            R["ut_rel_l2"].append(float(np.sqrt((dut ** 2).sum() / ((np.diff(tr.u, axis=1) / dt) ** 2).sum())))
            seam_pairs = [s0 - 1 for s0 in st[1:]] if s == 128 else []
            per_pair = np.abs(dut).mean(0)
            if seam_pairs:
                R["seam_ut"].append(float(per_pair[seam_pairs].mean()))
                mask = np.ones(per_pair.size, bool)
                mask[seam_pairs] = False
                R["interior_ut"].append(float(per_pair[mask].mean()))
            Qt, Qr = kdv.charges(tr.u.T, kdv_data.L), kdv.charges(u_rec.T, kdv_data.L)
            for j in range(3):
                R["charge_err"][j].append(float(np.median(np.abs(Qr[:, j] - Qt[:, j]) / np.abs(Qt[:, j]))))
            R["seconds"] += sum(secs[s0] for s0 in st)
            R["n_windows"] += len(st)
        print(f"[win] trajectory {ti + 1}/{len(trajs)} done, {time.perf_counter() - t_total:.0f} s", flush=True)
    rows_total = sum(tr.u.shape[1] for tr in trajs)

    def med(v):
        return float(np.median(v)) if v else None
    summary = {}
    for s in STRIDES:
        R = res[s]
        summary[s] = dict(stride_rows=s, overlap=1 - s / 128, windows_per_128_rows=R["n_windows"] * 128 / rows_total,
                          encode_decode_s_per_128_rows=R["seconds"] * 128 / rows_total,
                          rel_l1_median=med(R["rel_l1"]), rel_l2_median=med(R["rel_l2"]),
                          max_abs_median=med(R["max_abs"]), max_abs_max=max(R["max_abs"]),
                          ut_rel_l2_median=med(R["ut_rel_l2"]),
                          seam_ut_over_interior=(med([a / b for a, b in zip(R["seam_ut"], R["interior_ut"], strict=True)])
                                                 if R["seam_ut"] else None),
                          charge_rel_err_median={f"I{j + 1}": med(R["charge_err"][j]) for j in range(3)})
    rep = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), n_trajectories=len(trajs), rows_per_trajectory=512,
               dt_row=dt, L=kdv_data.L, normalisation=norm.to_dict(), checkpoint=codec.checkpoint_sha256,
               summary=summary, in_window_row_mean_abs_err=(row_err / n_w).tolist(),
               in_window_col_mean_abs_err=(col_err / n_w).tolist(), raw={str(k): v for k, v in res.items()},
               patch_aligned_shift_interior_disagreement_over_error=dict(median=float(np.median(equiv)),
                                                                         p95=float(np.percentile(equiv, 95))))
    (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    rw = row_err / n_w
    cw = col_err / n_w
    L = ["# KdV window-stride benchmark", "",
         f"{len(trajs)} pilot trajectories x 512 rows (dt {dt}, L {kdv_data.L}); official checkpoint FP32; one affine "
         f"normalisation from {len(calib)} calibration trajectories. Medians over trajectories.", "",
         "| stride | overlap | windows / 128 rows | s / 128 rows | rel-L1 | rel-L2 | max abs (median / max) | u_t rel-L2 | seam/interior u_t error | I1 / I2 / I3 rel err |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for s in STRIDES:
        S = summary[s]
        c = S["charge_rel_err_median"]
        sr = S["seam_ut_over_interior"]
        L.append(f"| {s} | {100 * S['overlap']:.0f} % | {S['windows_per_128_rows']:.2f} | {S['encode_decode_s_per_128_rows']:.2f} | "
                 f"{100 * S['rel_l1_median']:.3f} % | {100 * S['rel_l2_median']:.3f} % | {S['max_abs_median']:.4f} / {S['max_abs_max']:.4f} | "
                 f"{100 * S['ut_rel_l2_median']:.2f} % | {'n/a' if sr is None else f'{sr:.2f}'} | "
                 f"{c['I1']:.1e} / {c['I2']:.1e} / {c['I3']:.1e} |")
    L += ["", "In-window edge effects (mean |error| over all tokenised windows):", "",
          f"- by time row: first 4 rows {rw[:4].mean():.4f}, last 4 rows {rw[-4:].mean():.4f}, interior (rows 16-111) "
          f"{rw[16:112].mean():.4f}",
          f"- by x column: first 4 {cw[:4].mean():.4f}, last 4 {cw[-4:].mean():.4f}, interior (16-111) {cw[16:112].mean():.4f}",
          "", "Shift equivariance: for windows 32 rows (8 patches) apart, the mean |difference| of their reconstructions "
          "on common interior rows, relative to their mean |error| there: median "
          f"{np.median(equiv):.3f}, p95 {np.percentile(equiv, 95):.3f} (0 = identical interiors: overlap only replaces "
          "edge rows)."]
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
