#!/usr/bin/env python
"""Spectral-curve study (docs/curve_hypothesis.md): build per-window curves for every representation of a KdV split.

    python scripts/spectral_build.py --split pilot --stage decode      # Ariadne / untrained decoded windows (torch)
    python scripts/spectral_build.py --split pilot --stage curves      # truth, sampled, decoded reps (multiprocess)
    python scripts/spectral_build.py --split codebook --stage l2data   # patch features + transfer targets (L2 train)

Inputs: the fields and tokens of integrability_build.py (manifest_<split>.json). Outputs under
.cache/ariadne_cpu/spectral/<physics key>/: decoded_<rep>/<split>/<name>.npz (float32 windows, physical units),
curves/<split>/<name>.npz (q, kappas, n_bound, gaps per representation and row), l2/<split>.npz.
Representations: truth (256-point solver field, re-solved), sampled (stored 128-point field), ariadne, untrained
(decoded tokens), patchvq (dequantised patches).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ariadne_cpu.integrable import controls, probe_store
from ariadne_cpu.integrable import spectral_probe as S
from ariadne_cpu.normalise import from_dict

ROOT = Path(".cache/ariadne_cpu/integrability")
CHECKPOINT = "upstream/ariadne/weights/ariadne_final.pt"
DECODED = ("ariadne", "untrained")
REPS = ("truth", "sampled", "ariadne", "untrained", "patchvq")
TOKDIR = dict(ariadne="official", untrained="untrained")


def out_root(man):
    return Path(".cache/ariadne_cpu/spectral") / man["physics_key"]


def items(man):
    """All (family, index, eps) of a split; only shard k of n (round robin) when man["_shard"] = (k, n)."""
    it = [(fam, i, float(e)) for fam, n in man["counts"].items() for i in range(n) for e in man["eps"]]
    k, n = man.get("_shard", (0, 1))
    return it[k::n]


def parse_shard(spec):
    """'k/n' -> (k, n), 0 <= k < n; None -> (0, 1)."""
    if not spec:
        return 0, 1
    k, n = (int(x) for x in spec.split("/"))
    if not 0 <= k < n:
        raise ValueError(f"bad shard {spec!r}")
    return k, n


def patches_to_grid(P):
    """Inverse of controls.raw_patches: (1024, 16) -> (128, 128)."""
    return np.asarray(P).reshape(32, 32, 4, 4).transpose(0, 2, 1, 3).reshape(128, 128)


def stage_decode(man, split, threads):
    import torch

    from ariadne_cpu.runtime import Tokenizer
    torch.set_num_threads(threads)
    norm = from_dict(man["normalisation"])
    codecs = dict(ariadne=Tokenizer.from_checkpoint(CHECKPOINT, threads=threads),
                  untrained=controls.untrained_tokenizer(CHECKPOINT, seed=0, threads=threads))
    t0, done = time.perf_counter(), 0
    for fam, i, e in items(man):
        toks = None
        for rep in DECODED:
            p = out_root(man) / f"decoded_{rep}" / split / probe_store.name(fam, i, e)
            if p.is_file():
                continue
            if toks is None:
                toks = {k: probe_store.load_tokens(v["dir"], split, fam, i, e) for k, v in man["tokenizers"].items()}
            m, a = toks[TOKDIR[rep]]["morph"], toks[TOKDIR[rep]]["amp"]
            out = np.stack([norm.inverse(codecs[rep].decode_normalised(m[k], a[k])) for k in range(len(m))])
            p.parent.mkdir(parents=True, exist_ok=True)
            probe_store._atomic_savez(p, u=out.astype(np.float32))
            done += 1
        print(f"[decode] {fam} {i} eps={e}  {done} files  {time.perf_counter() - t0:.0f}s", flush=True)


def _curves_one(args):
    man, split, fam, i, e = args
    p = out_root(man) / "curves" / split / probe_store.name(fam, i, e)
    if p.is_file():
        return str(p), 0.0
    t0 = time.perf_counter()
    norm = from_dict(man["normalisation"])
    f = probe_store.load_field(ROOT, split, fam, i, e)
    nw = f["u"].shape[1] // S.W
    rows_abs = S.window_rows_abs(nw)
    fine, _ = S.fine_rows(fam, e, split, i, rows_abs)
    fields = dict(truth=fine, sampled=f["u"].T[rows_abs])
    for rep in DECODED:
        d = np.load(out_root(man) / f"decoded_{rep}" / split / probe_store.name(fam, i, e))["u"].astype(np.float64)
        fields[rep] = np.concatenate([d[k].T[S.ROWS] for k in range(nw)])
    vq = controls.PatchVQ.load(ROOT / f"patchvq_{man['physics_key']}.npz")
    pv = []
    for k in range(nw):
        y = norm.forward(f["u"][:, k * S.W:(k + 1) * S.W].astype(np.float64))
        s, a = vq.encode(y)
        pv.append(norm.inverse(patches_to_grid(vq.dequantise(s, a))).T[S.ROWS])
    fields["patchvq"] = np.concatenate(pv)
    out = {}
    for rep, U in fields.items():
        c = S.row_curves(U)
        for k, v in c.items():
            out[f"{rep}_{k}"] = v.reshape((nw, len(S.ROWS)) + v.shape[1:])
    p.parent.mkdir(parents=True, exist_ok=True)
    probe_store._atomic_savez(p, **out)
    return str(p), time.perf_counter() - t0


def stage_curves(man, split, procs):
    jobs = [(man, split, fam, i, e) for fam, i, e in items(man)]
    t0 = time.perf_counter()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with Pool(procs) as pool:
        for n, (p, dt) in enumerate(pool.imap_unordered(_curves_one, jobs), 1):
            print(f"[curves] {n}/{len(jobs)} {Path(p).name} {dt:.1f}s  total {time.perf_counter() - t0:.0f}s",
                  flush=True)


def _l2_one(args):
    """Patch features and interaction-picture targets for N_L2_BLOCKS seeded time blocks of every window."""
    man, split, fam, i, e, n_blocks = args
    norm = from_dict(man["normalisation"])
    f = probe_store.load_field(ROOT, split, fam, i, e)
    nw = f["u"].shape[1] // S.W
    seed = int.from_bytes(hashlib.sha256(repr(("l2", split, fam, i, e)).encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    blocks = np.stack([rng.choice(S.BLOCKS, n_blocks, replace=False) for _ in range(nw)])
    rows_abs = (np.arange(nw)[:, None, None] * S.W + blocks[:, :, None] * 4 + np.arange(4)).reshape(-1)
    fine, _ = S.fine_rows(fam, e, split, i, rows_abs)
    R = S.patch_residuals(fine).astype(np.float32)                    # (nw*nb*4, 32, n_lam, 2, 2)
    R = R.reshape(nw, n_blocks, 4, 32, len(S.LAM), 2, 2).transpose(0, 1, 3, 2, 4, 5, 6)
    vq = controls.PatchVQ.load(ROOT / f"patchvq_{man['physics_key']}.npz")
    toks = {k: probe_store.load_tokens(v["dir"], split, fam, i, e) for k, v in man["tokenizers"].items()}
    lat = None
    if probe_store.latent_path(man["tokenizers"]["official"]["dir"], split, fam, i, e).is_file():   # --latents
        lat = {t: probe_store.load_latents(man["tokenizers"][t]["dir"], split, fam, i, e)["zpre"]
               for t in ("official", "untrained")}
    raw, pq, ids, zp = [], [], [], []
    for k in range(nw):
        y = norm.forward(f["u"][:, k * S.W:(k + 1) * S.W].astype(np.float64))
        P = controls.raw_patches(y)
        s, a = vq.encode(y)
        Q = vq.dequantise(s, a)
        leaves = (np.arange(32)[None, :] * 32 + blocks[k][:, None]).reshape(-1)   # leaf = bi * 32 + bj
        raw.append(P[leaves])
        pq.append(Q[leaves])
        ids.append(np.stack([np.stack([toks[t]["morph"][k][leaves], toks[t]["amp"][k][leaves]], -1)
                             for t in ("official", "untrained")], 1))
        if lat is not None:
            zp.append(np.stack([lat[t][k][leaves] for t in ("official", "untrained")], 1))
    extra = dict(zpre=np.concatenate(zp).astype(np.float32)) if lat is not None else {}
    return dict(**extra, R=R.reshape(-1, 4, len(S.LAM), 2, 2), raw=np.concatenate(raw).astype(np.float32),
                patchvq=np.concatenate(pq).astype(np.float32), ids=np.concatenate(ids).astype(np.int16),
                eps=np.full(nw * n_blocks * 32, e, np.float32))


def stage_l2data(man, split, procs, n_blocks):
    jobs = [(man, split, fam, i, e, n_blocks) for fam, i, e in items(man)]
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    parts = []
    t0 = time.perf_counter()
    with Pool(procs) as pool:
        for n, d in enumerate(pool.imap(_l2_one, jobs), 1):
            parts.append(d)
            if n % 20 == 0:
                print(f"[l2data] {n}/{len(jobs)} {time.perf_counter() - t0:.0f}s", flush=True)
    out = {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}
    p = out_root(man) / "l2" / f"{split}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    probe_store._atomic_savez(p, **out)
    print(f"[l2data] {p} samples={len(out['R'])} {time.perf_counter() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--stage", choices=("decode", "curves", "l2data"), required=True)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--blocks", type=int, default=2, help="time blocks per window for l2data")
    ap.add_argument("--shard", default=None, help="k/n: decode/curves only every n-th item from k (CI matrix)")
    a = ap.parse_args()
    man = json.loads((ROOT / f"manifest_{a.split}.json").read_text())
    if a.shard:
        if a.stage == "l2data":
            raise SystemExit("--shard is not supported for l2data")
        man["_shard"] = parse_shard(a.shard)
    for v in man["tokenizers"].values():
        v["dir"] = v["dir"].replace("\\", "/")
    if a.stage == "decode":
        stage_decode(man, a.split, a.threads)
    elif a.stage == "curves":
        stage_curves(man, a.split, a.procs)
    else:
        stage_l2data(man, a.split, a.procs, a.blocks)


if __name__ == "__main__":
    main()
