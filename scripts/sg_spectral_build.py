#!/usr/bin/env python
"""SC4 of the spectral-curve study (docs/curve_hypothesis.md): sine-Gordon curves for every representation of a
kink-theory split (sine-Gordon eps = 0, phi^4 eps = 1; integrability_build.py --system kg).

    python scripts/sg_spectral_build.py --split pilot --stage decode      # Ariadne / untrained decoded windows
    python scripts/sg_spectral_build.py --split pilot --stage curves      # truth, sampled, decoded reps, controls
    python scripts/sg_spectral_build.py --split codebook --stage l2data   # patch features + transfer targets

Representations (sg_probe): truth (lifted 256-point solver field, exact chi_t), unlifted (sine-Gordon only: the
true field phi itself, q only), sampled (stored 128-point chi, chi_t by 4th-order differences along rows), ariadne,
untrained (decoded tokens), patchvq (dequantised patches), noise (sampled + white noise with the per-window RMS of
Ariadne's error: how much of any loss is the conditioning of the lift rather than the tokenizer).
Outputs under .cache/ariadne_cpu/spectral/<kg physics key>/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spectral_build as SB  # noqa: E402  (decode stage and helpers are system-independent)

from ariadne_cpu.integrable import controls, probe_store  # noqa: E402
from ariadne_cpu.integrable import sg_probe as P  # noqa: E402
from ariadne_cpu.normalise import from_dict  # noqa: E402

ROOT = SB.ROOT
SYSTEM = "kg"


def load_manifest(split):
    man = json.loads((ROOT / f"manifest_kg_{split}.json").read_text())
    for v in man["tokenizers"].values():
        v["dir"] = v["dir"].replace("\\", "/")
    return man


def _limit_threads():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def _window_rows(win):
    return np.asarray(win, np.float64).T[P.ROWS], P.time_derivative_rows(win)


def _seed(*key):
    return int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:8], "little")


def _curves_one(args):
    man, split, fam, i, e = args
    _limit_threads()
    p = SB.out_root(man) / "curves" / split / probe_store.name(fam, i, e)
    if p.is_file():
        return str(p), 0.0
    t0 = time.perf_counter()
    norm = from_dict(man["normalisation"])
    f = probe_store.load_field(ROOT, split, fam, i, e, system=SYSTEM)
    chi = f["u"].astype(np.float64)
    nw = chi.shape[1] // P.W
    rows_abs = P.window_rows_abs(nw)
    T = P.fine_rows(fam, e, split, i, rows_abs)
    fields = dict(truth=(T["chi"], T["chit"]))
    wins = dict(sampled=[chi[:, k * P.W:(k + 1) * P.W] for k in range(nw)])
    for rep in SB.DECODED:
        d = np.load(SB.out_root(man) / f"decoded_{rep}" / split / probe_store.name(fam, i, e))["u"].astype(np.float64)
        wins[rep] = [d[k] for k in range(nw)]
    vq = controls.PatchVQ.load(ROOT / f"patchvq_{man['physics_key']}.npz")
    wins["patchvq"] = []
    for k in range(nw):
        y = norm.forward(wins["sampled"][k])
        wins["patchvq"].append(norm.inverse(SB.patches_to_grid(vq.dequantise(*vq.encode(y)))))
    rng = np.random.default_rng(_seed("noise", split, fam, i, e))
    wins["noise"] = []
    for k in range(nw):
        sd = float(np.sqrt(np.mean((wins["ariadne"][k] - wins["sampled"][k]) ** 2)))
        wins["noise"].append(wins["sampled"][k] + rng.normal(0.0, sd, wins["sampled"][k].shape))
    for rep, ws in wins.items():
        rc = [_window_rows(w) for w in ws]
        fields[rep] = (np.concatenate([r[0] for r in rc]), np.concatenate([r[1] for r in rc]))
    out = {}
    for rep, (c, ct) in fields.items():
        cur = P.row_curves(c, ct)
        for k, v in cur.items():
            per = len(P.ROWS) if k == "q" else len(P.ROWS) // P.EIG_EVERY
            out[f"{rep}_{k}"] = v.reshape((nw, per) + v.shape[1:])
    if kd_theory(e) == "sg":
        from ariadne_cpu.physics import sg_spectral as sgs
        _, _, a = T["unlifted"]
        out["unlifted_q"] = P.q_canonical(sgs.discriminant(T["phi"], a, P.L, P.Z)).reshape(nw, len(P.ROWS), -1)
    p.parent.mkdir(parents=True, exist_ok=True)
    probe_store._atomic_savez(p, **out)
    return str(p), time.perf_counter() - t0


def kd_theory(e):
    from ariadne_cpu.integrable import kg_data
    return kg_data.THEORY_OF[float(e)]


def stage_curves(man, split, procs):
    jobs = [(man, split, fam, i, e) for fam, i, e in SB.items(man)]
    t0 = time.perf_counter()
    with Pool(procs, initializer=_limit_threads) as pool:
        for n, (p, dt) in enumerate(pool.imap_unordered(_curves_one, jobs), 1):
            print(f"[curves] {n}/{len(jobs)} {Path(p).name} {dt:.1f}s  total {time.perf_counter() - t0:.0f}s",
                  flush=True)


def _l2_one(args):
    """Patch features and interaction-picture targets (lifted truth) for n_blocks seeded time blocks per window."""
    man, split, fam, i, e, n_blocks = args
    _limit_threads()
    norm = from_dict(man["normalisation"])
    f = probe_store.load_field(ROOT, split, fam, i, e, system=SYSTEM)
    nw = f["u"].shape[1] // P.W
    rng = np.random.default_rng(_seed("l2", split, fam, i, e))
    blocks = np.stack([rng.choice(P.BLOCKS, n_blocks, replace=False) for _ in range(nw)])
    rows_abs = (np.arange(nw)[:, None, None] * P.W + blocks[:, :, None] * 4 + np.arange(4)).reshape(-1)
    T = P.fine_rows(fam, e, split, i, rows_abs)
    R = P.patch_residuals(T["chi"], T["chit"]).astype(np.complex64)          # (nw*nb*4, 32, n_z, 2, 2)
    R = R.reshape(nw, n_blocks, 4, 32, len(P.Z), 2, 2).transpose(0, 1, 3, 2, 4, 5, 6)
    vq = controls.PatchVQ.load(ROOT / f"patchvq_{man['physics_key']}.npz")
    toks = {k: probe_store.load_tokens(v["dir"], split, fam, i, e) for k, v in man["tokenizers"].items()}
    lat = None
    if probe_store.latent_path(man["tokenizers"]["official"]["dir"], split, fam, i, e).is_file():   # --latents
        lat = {t: probe_store.load_latents(man["tokenizers"][t]["dir"], split, fam, i, e)["zpre"]
               for t in ("official", "untrained")}
    raw, pq, ids, zp = [], [], [], []
    for k in range(nw):
        y = norm.forward(f["u"][:, k * P.W:(k + 1) * P.W].astype(np.float64))
        Pp = controls.raw_patches(y)
        Q = vq.dequantise(*vq.encode(y))
        leaves = (np.arange(32)[None, :] * 32 + blocks[k][:, None]).reshape(-1)   # leaf = bi * 32 + bj
        raw.append(Pp[leaves])
        pq.append(Q[leaves])
        ids.append(np.stack([np.stack([toks[t]["morph"][k][leaves], toks[t]["amp"][k][leaves]], -1)
                             for t in ("official", "untrained")], 1))
        if lat is not None:
            zp.append(np.stack([lat[t][k][leaves] for t in ("official", "untrained")], 1))
    extra = dict(zpre=np.concatenate(zp).astype(np.float32)) if lat is not None else {}
    return dict(**extra, R=R.reshape(-1, 4, len(P.Z), 2, 2), raw=np.concatenate(raw).astype(np.float32),
                patchvq=np.concatenate(pq).astype(np.float32), ids=np.concatenate(ids).astype(np.int16),
                eps=np.full(nw * n_blocks * 32, e, np.float32))


def stage_l2data(man, split, procs, n_blocks):
    jobs = [(man, split, fam, i, e, n_blocks) for fam, i, e in SB.items(man)]
    parts = []
    t0 = time.perf_counter()
    with Pool(procs, initializer=_limit_threads) as pool:
        for n, d in enumerate(pool.imap(_l2_one, jobs), 1):
            parts.append(d)
            if n % 10 == 0:
                print(f"[l2data] {n}/{len(jobs)} {time.perf_counter() - t0:.0f}s", flush=True)
    out = {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}
    p = SB.out_root(man) / "l2" / f"{split}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    probe_store._atomic_savez(p, **out)
    print(f"[l2data] {p} samples={len(out['R'])} {time.perf_counter() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--stage", choices=("decode", "curves", "l2data"), required=True)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--shard", default=None, help="k/n: decode/curves only every n-th item from k (CI matrix)")
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    man = load_manifest(a.split)
    if a.shard:
        if a.stage == "l2data":
            raise SystemExit("--shard is not supported for l2data")
        man["_shard"] = SB.parse_shard(a.shard)
    if a.stage == "decode":
        SB.stage_decode(man, a.split, a.threads)
    elif a.stage == "curves":
        stage_curves(man, a.split, a.procs)
    else:
        stage_l2data(man, a.split, a.procs, a.blocks)


if __name__ == "__main__":
    main()
