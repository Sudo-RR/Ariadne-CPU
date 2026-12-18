"""ariadne-cpu command line: encode / decode / inspect / benchmark / demo.

  ariadne-cpu encode wave.npy wave.acpu --checkpoint ariadne_final.pt [--normalisation affine:<c>,<s> | --fit a.npy ...]
  ariadne-cpu decode wave.acpu reconstruction.npy --checkpoint ariadne_final.pt
  ariadne-cpu inspect wave.acpu
  ariadne-cpu benchmark --checkpoint ariadne_final.pt --output benchmarks/results/fp32.json
  ariadne-cpu demo --checkpoint ariadne_final.pt --output demo.html

The checkpoint defaults to $ARIADNE_CPU_CHECKPOINT. Inputs are .npy files loaded with allow_pickle=False. Everything
runs on the CPU; decode makes no network request and needs only the token file and the same checkpoint.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def _checkpoint(a) -> str:
    ck = a.checkpoint or os.environ.get("ARIADNE_CPU_CHECKPOINT")
    if not ck:
        raise SystemExit("error: pass --checkpoint or set ARIADNE_CPU_CHECKPOINT")
    return ck


def _codec(a):
    from ariadne_cpu.runtime import Tokenizer
    return Tokenizer.from_checkpoint(_checkpoint(a), threads=a.threads, precision=a.precision,
                                     allow_unknown_checkpoint=a.allow_unknown_checkpoint)


def _load_npy(path) -> np.ndarray:
    return np.load(path, allow_pickle=False)


def cmd_encode(a):
    from ariadne_cpu import normalise
    x = _load_npy(a.input)
    if a.fit:
        norm = normalise.Affine.fit(_load_npy(p) for p in a.fit)
    else:
        norm = normalise.parse(a.normalisation)
    codec = _codec(a)
    t0 = time.perf_counter()
    enc = codec.encode(x, normalisation=norm, units=a.units, axes=tuple(a.axes.split(",")))
    dt = time.perf_counter() - t0
    n = codec.save(enc, a.output)
    print(f"encoded {a.input} {x.shape} -> {a.output}: {enc.n_tokens} tokens, {enc.header['tokens']['payload_bytes']} "
          f"payload bytes, {n} bytes on disk; normalisation {norm.to_dict()}; encode {dt:.3f} s")


def cmd_decode(a):
    from ariadne_cpu.tokenfile import read
    enc = read(a.input)
    codec = _codec(a)
    t0 = time.perf_counter()
    rec = codec.decode(enc)
    dt = time.perf_counter() - t0
    np.save(a.output, rec, allow_pickle=False)
    print(f"decoded {a.input} -> {a.output}: {rec.shape} {rec.dtype}; decode {dt:.3f} s")


def cmd_inspect(a):
    from ariadne_cpu.tokenfile import read
    p = Path(a.input)
    enc = read(p)
    h = enc.header
    size = p.stat().st_size
    raw = int(np.prod(h["grid"]["shape"])) * 4
    info = dict(file=str(p), file_bytes=size, payload_bytes=h["tokens"]["payload_bytes"],
                header_bytes=size - h["tokens"]["payload_bytes"],
                ratio_vs_float32_payload=raw / h["tokens"]["payload_bytes"], ratio_vs_float32_file=raw / size,
                tokens=enc.n_tokens, unique_morph=int(np.unique(enc.morph).size),
                unique_amp=int(np.unique(enc.amp).size), amp_range=[int(enc.amp.min()), int(enc.amp.max())],
                header=h)
    print(json.dumps(info, indent=1))


def cmd_benchmark(a):
    from ariadne_cpu import benchmark
    up = None if a.no_upstream else (a.upstream or benchmark.DEFAULT_UPSTREAM)
    if up is not None and not (Path(up) / "ariadne" / "joint" / "model.py").is_file():
        print(f"note: upstream reference not found at {up}; benchmarking without it", file=sys.stderr)
        up = None
    rep = benchmark.run(_checkpoint(a), a.output, threads_list=[int(t) for t in a.threads_list.split(",")],
                        threads=a.threads or 4, warmup=a.warmup, runs=a.runs, upstream=up, bf16=not a.no_bf16,
                        seeds=[int(s) for s in a.seeds.split(",")])
    print(f"wrote {a.output} (+ .csv, .md); pooled rel-L1 {rep['accuracy']['pooled_rel_l1']:.5f}")


def cmd_demo(a):
    try:
        from ariadne_cpu import demo
        import plotly  # noqa: F401
    except ImportError:
        raise SystemExit("error: the demo needs plotly: pip install ariadne-cpu[demo]")
    bj = a.benchmark
    if bj is None:
        cand = Path(__file__).resolve().parents[2] / "benchmarks" / "results" / "baseline_fp32.json"
        bj = cand if cand.is_file() else None
    out = demo.build(_checkpoint(a), a.output, threads=a.threads or 4, benchmark_json=bj, runs=a.runs)
    print(f"open {out.resolve()} in a browser")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ariadne-cpu", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def model_args(p):
        p.add_argument("--checkpoint", help="official ariadne_final.pt (default $ARIADNE_CPU_CHECKPOINT)")
        p.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: torch's)")
        p.add_argument("--precision", choices=["fp32", "bf16"], default="fp32", help="bf16 is experimental")
        p.add_argument("--allow-unknown-checkpoint", action="store_true",
                       help="load a checkpoint whose SHA256 is not the official one (still weights_only)")

    e = sub.add_parser("encode", help="field .npy -> token file .acpu")
    e.add_argument("input")
    e.add_argument("output")
    model_args(e)
    g = e.add_mutually_exclusive_group()
    g.add_argument("--normalisation", default="identity", help="identity | affine:<center>,<scale>")
    g.add_argument("--fit", nargs="+", metavar="NPY", help="fit an affine normalisation on these calibration arrays")
    e.add_argument("--units", default="", help="physical units of the field (stored in the header)")
    e.add_argument("--axes", default="axis0,axis1", help="names of array axis 0 and 1, e.g. x,t")
    e.set_defaults(fn=cmd_encode)

    d = sub.add_parser("decode", help="token file .acpu -> reconstruction .npy (physical units, float32)")
    d.add_argument("input")
    d.add_argument("output")
    model_args(d)
    d.set_defaults(fn=cmd_decode)

    bm = sub.add_parser("benchmark", help="measure latency, thread scaling, accuracy, sizes (JSON + CSV + MD)")
    bm.add_argument("--output", required=True, help="results .json (a .csv and .md are written next to it)")
    model_args(bm)
    bm.add_argument("--threads-list", default="1,2,4,8,12")
    bm.add_argument("--warmup", type=int, default=5)
    bm.add_argument("--runs", type=int, default=20)
    bm.add_argument("--seeds", default="0,1", help="corpus seeds (6 fixtures each)")
    bm.add_argument("--upstream", default=None, help="upstream checkout for the reference (default: the submodule)")
    bm.add_argument("--no-upstream", action="store_true")
    bm.add_argument("--no-bf16", action="store_true")
    bm.set_defaults(fn=cmd_benchmark)

    dm = sub.add_parser("demo", help="run the real pipeline on KdV / sinusoid fields; write one self-contained HTML page")
    dm.add_argument("--output", default="demo.html")
    model_args(dm)
    dm.add_argument("--runs", type=int, default=5, help="timed runs per field (after 1 warm-up)")
    dm.add_argument("--benchmark", default=None, help="benchmark JSON for the thread-scaling chart "
                    "(default: benchmarks/results/baseline_fp32.json when present)")
    dm.set_defaults(fn=cmd_demo)

    i = sub.add_parser("inspect", help="print header and sizes of a token file (no model needed)")
    i.add_argument("input")
    i.set_defaults(fn=cmd_inspect)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    try:
        a.fn(a)
    except (ValueError, TypeError, FileNotFoundError) as ex:
        print(f"error: {ex}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
