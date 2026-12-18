#!/usr/bin/env python
"""Write the golden .acpu compatibility fixtures in tests/data/ with WHICHEVER ariadne_cpu is importable.

They were generated once from the tagged baseline v0.1.0-baseline (a516b90), not from the working tree:

    git worktree add private/baseline-wt v0.1.0-baseline
    set PYTHONPATH=private\\baseline-wt\\src
    python scripts/make_golden.py --checkpoint upstream/ariadne/weights/ariadne_final.pt --out tests/data

Contents per fixture: <name>.acpu (the file exactly as the baseline wrote it) and <name>.rec.npy (the baseline's decode
of it, float32, physical units); golden.json records hashes, token digests, the producing version and environment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch

import ariadne_cpu
from ariadne_cpu import Tokenizer
from ariadne_cpu.fields import asymmetric_gaussian, kdv_soliton, sinusoid
from ariadne_cpu.normalise import Affine, Identity

FIXTURES = {
    "kdv_soliton_identity": (kdv_soliton, Identity(), "dimensionless", ("x", "t")),
    "sinusoid_affine": (lambda: 300.0 + 25.0 * sinusoid(), Affine(300.0, 25.0), "K", ("x", "y")),
    "asym_gaussian_identity": (asymmetric_gaussian, Identity(), "", ("axis0", "axis1")),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="tests/data")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    codec = Tokenizer.from_checkpoint(a.checkpoint, threads=a.threads)
    rec = dict(producer=dict(ariadne_cpu=ariadne_cpu.__version__, module=str(Path(ariadne_cpu.__file__).resolve()),
                             torch=torch.__version__, platform=platform.platform(), threads=a.threads),
               fixtures={})
    for name, (make, norm, units, axes) in FIXTURES.items():
        enc = codec.encode(make(), normalisation=norm, units=units, axes=axes)
        p = out / f"{name}.acpu"
        codec.save(enc, p)
        r = codec.decode(codec.load(p))
        np.save(out / f"{name}.rec.npy", r, allow_pickle=False)
        rec["fixtures"][name] = dict(
            file_sha256=hashlib.sha256(p.read_bytes()).hexdigest(), file_bytes=p.stat().st_size,
            morph_sha256=hashlib.sha256(enc.morph.astype("<i8").tobytes()).hexdigest(),
            amp_sha256=hashlib.sha256(enc.amp.astype("<i8").tobytes()).hexdigest(),
            normalisation=norm.to_dict(), rec_sha256=hashlib.sha256(r.tobytes()).hexdigest())
        print(name, p.stat().st_size, "bytes")
    (out / "golden.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
