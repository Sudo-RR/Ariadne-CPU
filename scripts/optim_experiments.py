#!/usr/bin/env python
"""Candidate CPU optimisations, measured against the unchanged path under identical settings (interleaved runs).

    python scripts/optim_experiments.py --checkpoint upstream/ariadne/weights/ariadne_final.pt --threads 4 \
        --out benchmarks/results/optim_experiments.json

Variants (each must keep semantic parity; parity is measured, not assumed):
  baseline         Tokenizer.encode / decode_normalised as shipped
  cached_batch     encode reuses the collated geometry tensors of the fixed grid and only fills leaf_val / q_val
                   per field (upstream rebuilds and re-collates the whole window per field); bitwise-equal batch
  flush_denormal   torch.set_flush_denormal(True) (denormal floats -> 0 in CPU kernels); not bitwise by design,
                   so token agreement and reconstruction difference are reported
"""
from __future__ import annotations

import argparse
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from ariadne_cpu import Tokenizer, geometry
from ariadne_cpu._upstream.model.mixed_precision import precision_mode
from ariadne_cpu.fields import corpus


@lru_cache(maxsize=1)
def _base_batch():
    b = geometry.encode_batch(np.zeros(geometry.SHAPE, np.float32))
    carve = geometry.builder().gl.carve
    return b, carve, geometry.scatter_index()


def fast_encode_batch(y):
    b, carve, q_gidx = _base_batch()
    z = np.ascontiguousarray(y, np.float32).ravel()
    out = dict(b)
    out["leaf_val"] = torch.from_numpy(np.ascontiguousarray(z[carve]))
    out["q_val"] = torch.from_numpy(np.ascontiguousarray(z[q_gidx]))
    return out


def tokens(codec, b):
    with torch.no_grad(), precision_mode("fp32", torch.device("cpu")):
        tk = codec.model.tokens(b, use_ctx=True)
    return tk["morph_idx"].numpy(), tk["amp_idx"].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    codec = Tokenizer.from_checkpoint(a.checkpoint, threads=a.threads)
    y = corpus((0,))[2][1]                                            # sinusoid/s0

    # parity first
    par = {}
    for name, x in corpus((0, 1)):
        b0 = geometry.encode_batch(x)
        b1 = fast_encode_batch(x)
        same_batch = set(b0) == set(b1) and all(torch.equal(b0[k], b1[k]) for k in b0 if torch.is_tensor(b0[k]))
        m0, a0 = tokens(codec, b0)
        r0 = codec.decode_normalised(m0, a0)
        torch.set_flush_denormal(True)
        m2, a2 = tokens(codec, b0)
        r2 = codec.decode_normalised(m2, a2)
        torch.set_flush_denormal(False)
        par[name] = dict(cached_batch_bitwise=bool(same_batch),
                         flush_denormal=dict(token_agree=float(np.mean((m0 == m2) & (a0 == a2))),
                                             rec_max_abs_diff=float(np.abs(r2 - r0).max())))

    # interleaved timing: encode (batch + tokens) and decode for each variant
    def enc_base():
        return tokens(codec, geometry.encode_batch(y))

    def enc_fast():
        return tokens(codec, fast_encode_batch(y))

    def dec():
        return codec.decode_normalised(m, am)

    m, am = enc_base()
    variants = {"baseline": (enc_base, False), "cached_batch": (enc_fast, False), "flush_denormal": (enc_base, True)}
    t = {v: dict(encode=[], decode=[]) for v in variants}
    for i in range(a.warmup + a.runs):
        for v, (fn, fd) in variants.items():
            torch.set_flush_denormal(fd)
            t0 = time.perf_counter()
            fn()
            t1 = time.perf_counter()
            dec()
            t2 = time.perf_counter()
            torch.set_flush_denormal(False)
            if i >= a.warmup:
                t[v]["encode"].append(t1 - t0)
                t[v]["decode"].append(t2 - t1)
    res = dict(threads=a.threads, warmup=a.warmup, runs=a.runs, parity=par,
               timing={v: {k: dict(median=float(np.median(x)), p95=float(np.percentile(x, 95)), n=len(x))
                           for k, x in d.items()} for v, d in t.items()})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    for v, d in res["timing"].items():
        print(f"{v:15s} encode {d['encode']['median']:.4f} (p95 {d['encode']['p95']:.4f})  decode "
              f"{d['decode']['median']:.4f} (p95 {d['decode']['p95']:.4f})")
    print("cached_batch bitwise on all:", all(p["cached_batch_bitwise"] for p in par.values()))
    print("flush_denormal token agreement min:", min(p["flush_denormal"]["token_agree"] for p in par.values()),
          "max rec diff:", max(p["flush_denormal"]["rec_max_abs_diff"] for p in par.values()))


if __name__ == "__main__":
    main()
