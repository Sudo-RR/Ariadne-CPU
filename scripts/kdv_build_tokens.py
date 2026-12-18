#!/usr/bin/env python
"""Build the tokenised KdV dataset (train / val / test) with the official checkpoint, FP32.

    python scripts/kdv_build_tokens.py --train 150 --val 20 --test 30

Per IC kind (soliton, bumps): --train trajectories of 6 windows, --val of 6, --test of 8 (longer, for rollouts).
Normalisation: one affine transform fitted on separate calibration trajectories, saved next to the cache.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ariadne_cpu import Tokenizer
from ariadne_cpu.integrable import token_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="upstream/ariadne/weights/ariadne_final.pt")
    ap.add_argument("--cache", default=".cache/ariadne_cpu/kdv_tokens")
    ap.add_argument("--train", type=int, default=150)
    ap.add_argument("--val", type=int, default=20)
    ap.add_argument("--test", type=int, default=30)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--manifest", default=None, help="write {split/file: sha256 of the token ids} (platform checks)")
    a = ap.parse_args()
    codec = Tokenizer.from_checkpoint(a.checkpoint, threads=a.threads)
    norm = token_data.calibration_normalisation()
    Path(a.cache).mkdir(parents=True, exist_ok=True)
    (Path(a.cache) / "normalisation.json").write_text(json.dumps(norm.to_dict()))
    t0 = time.perf_counter()
    for split, n, nw in (("val", a.val, 6), ("test", a.test, 8), ("train", a.train, 6)):
        token_data.build(codec, norm, split, n, nw, a.cache)
        print(f"[tokens] {split} done, {time.perf_counter() - t0:.0f} s", flush=True)
    if a.manifest:
        import hashlib
        import numpy as np
        man = {}
        for f in sorted(Path(a.cache).rglob("*.npz")):
            with np.load(f, allow_pickle=False) as z:
                h = hashlib.sha256(z["morph"].astype("<i2").tobytes() + z["amp"].astype("<i2").tobytes()).hexdigest()
            man[f.relative_to(a.cache).as_posix()] = h
        Path(a.manifest).write_text(json.dumps(dict(normalisation=norm.to_dict(), tokens=man), indent=1))
        print(f"[tokens] manifest of {len(man)} trajectories -> {a.manifest}", flush=True)


if __name__ == "__main__":
    main()
