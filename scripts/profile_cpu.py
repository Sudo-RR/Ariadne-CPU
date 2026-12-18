#!/usr/bin/env python
"""torch.profiler breakdown of Ariadne-CPU encode and decode on one 128x128 field (FP32, CPU).

    python scripts/profile_cpu.py --checkpoint upstream/ariadne/weights/ariadne_final.pt --threads 4 \
        --out benchmarks/results/profile_t4.txt
"""
from __future__ import annotations

import argparse
import io
import platform
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from ariadne_cpu import Tokenizer
from ariadne_cpu.fields import sinusoid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rows", type=int, default=25)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    codec = Tokenizer.from_checkpoint(a.checkpoint, threads=a.threads)
    y = sinusoid()
    for _ in range(2):                                       # warm-up
        enc = codec.encode(y)
        codec.decode(enc)
    buf = io.StringIO()
    buf.write(f"torch {torch.__version__}, threads {torch.get_num_threads()}, {platform.platform()}\n\n")
    for name, fn in [("encode", lambda: codec.encode(y)), ("decode", lambda: codec.decode(enc))]:
        with profile(activities=[ProfilerActivity.CPU], record_shapes=False) as prof:
            with record_function(name):
                fn()
        buf.write(f"=== {name} (self CPU time) ===\n")
        buf.write(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=a.rows))
        buf.write("\n")
    text = buf.getvalue()
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
