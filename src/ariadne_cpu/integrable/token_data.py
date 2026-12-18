"""Tokenised KdV trajectories: non-overlapping 128 x 128 x-t windows -> Ariadne token ids, cached on disk.

One .npz per trajectory: u (128, rows) float32 ground truth, morph / amp (n_windows, 1024) int16 token ids of each
window (leaf order of Ariadne's 32 x 32 patch grid: leaf = bi * 32 + bj, bi along x, bj along t), and the IC parameters.
The cache key holds the split / kind / index / window count, the checkpoint hash and the normalisation record, so a
different tokenizer or normalisation never reuses stale tokens.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ariadne_cpu.integrable import kdv_data, windows
from ariadne_cpu.normalise import Affine

KINDS = ("soliton", "bumps")


def calibration_normalisation(n_per_kind=4, n_windows=4) -> Affine:
    trs = [kdv_data.trajectory(k, "calibration", i, n_rows=128 * n_windows) for k in KINDS for i in range(n_per_kind)]
    return Affine.fit([w for tr in trs for w in windows.windows(tr.u, 128)[0]])


def _key(kind, split, index, n_windows, checkpoint_sha, norm) -> str:
    rec = json.dumps(dict(kind=kind, split=split, index=index, n_windows=n_windows, ckpt=checkpoint_sha,
                          norm=norm.to_dict(), dt=kdv_data.DT_ROW, L=kdv_data.L, dt_solver=kdv_data.DT_SOLVER, v=2),
                     sort_keys=True)
    return hashlib.sha256(rec.encode()).hexdigest()[:20]


def tokenised_trajectory(codec, norm, kind, split, index, n_windows, cache_dir) -> dict:
    cache = Path(cache_dir) / split
    p = cache / f"{kind}_{index:04d}_{_key(kind, split, index, n_windows, codec.checkpoint_sha256, norm)}.npz"
    if p.is_file():
        with np.load(p, allow_pickle=False) as z:
            return dict(u=z["u"], morph=z["morph"], amp=z["amp"], params=json.loads(str(z["params"])),
                        kind=kind, index=index, split=split)
    tr = kdv_data.trajectory(kind, split, index, n_rows=128 * n_windows)
    ws, _ = windows.windows(tr.u, 128)
    morph, amp = [], []
    for w in ws:
        e = codec.encode(w.astype(np.float32), normalisation=norm, axes=("x", "t"))
        morph.append(e.morph.astype(np.int16))
        amp.append(e.amp.astype(np.int16))
    cache.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npz")
    np.savez(tmp, u=tr.u.astype(np.float32), morph=np.stack(morph), amp=np.stack(amp),
             params=np.array(json.dumps(tr.params)))
    tmp.replace(p)
    return dict(u=tr.u.astype(np.float32), morph=np.stack(morph), amp=np.stack(amp), params=tr.params, kind=kind,
                index=index, split=split)


def build(codec, norm, split, n_per_kind, n_windows, cache_dir, log=print) -> list[dict]:
    out = []
    for k in KINDS:
        for i in range(n_per_kind):
            out.append(tokenised_trajectory(codec, norm, k, split, i, n_windows, cache_dir))
            if log and len(out) % 10 == 0:
                log(f"[tokens] {split}: {len(out)}/{len(KINDS) * n_per_kind} trajectories")
    return out
