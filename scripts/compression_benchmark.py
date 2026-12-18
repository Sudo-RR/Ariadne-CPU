#!/usr/bin/env python
"""Phase II-C: Ariadne vs ZFP / SZ3 / Zstandard / DCT truncation / wavelet coding on the Phase B corpus.

    python scripts/compression_benchmark.py --split pilot --out benchmarks/results/compression/pilot
    python scripts/compression_benchmark.py --split evaluation --out benchmarks/results/compression/evaluation

Inputs are the identical float32 fields of Phase B in physical units. Ariadne's reconstructions and file sizes are
read from the Phase B result cache (implementation --impl, never recomputed here); every other compressor runs here.
Per-field results stream to <out>/fields.jsonl (resumable). Then: summary.json, report.md and three figures.
Cold start / peak memory are measured per compressor in fresh subprocesses (--no-cold to skip).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ariadne_cpu import Tokenizer
from ariadne_cpu.compression_bench import RAW_BYTES, compare_field, quality
from ariadne_cpu.compressors import UNSUPPORTED, baselines
from ariadne_cpu.datasets import synthetic
from ariadne_cpu.evalcache import ResultCache, compute
from ariadne_cpu.evaluation import fit_normalisations

CKPT_BYTES = 62_049_699
ORDER = ["ariadne", "sz3_abs", "zfp_accuracy", "zfp_rate", "wavelet_bior4.4", "dct_truncate", "zstd"]
COLORS = dict(zip(ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2", "#666666"], strict=True))


def load_fields(split, public):
    calib = synthetic.corpus("calibration")
    fields = synthetic.corpus(split)
    if public:
        from ariadne_cpu.datasets import public as P
        r = P.PublicReader(log=lambda *a: None)
        calib += r.corpus("calibration")
        fields += r.corpus(split)
    return fields, fit_normalisations(calib)


def run_fields(a, out):
    fields, norms = load_fields(a.split, a.public)
    codec = Tokenizer.from_checkpoint(a.checkpoint, threads=12)
    cache = ResultCache(a.cache)
    comps = baselines()
    done = set()
    jl = out / "fields.jsonl"
    if jl.is_file():
        done = {json.loads(line)["key"] for line in jl.read_text(encoding="utf-8").splitlines() if line.strip()}
    t0 = time.perf_counter()
    with open(jl, "a", encoding="utf-8") as fh:
        for i, f in enumerate(fields):
            if f.key in done:
                continue
            norm = norms[f.meta.dataset]
            scale = float(getattr(norm, "scale", 1.0))
            morph, amp, rec, info, _ = compute(codec, f, norm, cache, a.impl, require_cached=True)
            ari = dict(bytes=info["file_bytes"], payload_bytes=2944, quality=quality(rec, f.values, scale),
                       encode_s=info["encode_s"], decode_s=info["decode_s"], threads=12)
            res = compare_field(comps, f.values, scale, ari)
            res.update(key=f.key, dataset=f.meta.dataset, distribution=f.meta.distribution,
                       category=f.meta.category, scale=scale)
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            if (i + 1) % 25 == 0:
                print(f"[cmp] {i + 1}/{len(fields)} fields, {time.perf_counter() - t0:.0f} s", flush=True)
    return [json.loads(line) for line in jl.read_text(encoding="utf-8").splitlines() if line.strip()]


# ──────────────────────────────────────────────────────────────────────────────
# cold start + memory (fresh subprocesses)
# ──────────────────────────────────────────────────────────────────────────────
COLD = r"""
import json, sys, time
t0 = time.perf_counter()
import numpy as np, psutil
from ariadne_cpu.fields import kdv_soliton
name, knob, ckpt = sys.argv[1], (None if sys.argv[2] == "none" else float(sys.argv[2])), sys.argv[3]
x = kdv_soliton()
if name == "ariadne":
    from ariadne_cpu import Tokenizer
    c = Tokenizer.from_checkpoint(ckpt, threads=12)
    enc = lambda: c.encode(x); dec = lambda e: c.decode(e)
else:
    from ariadne_cpu import compressors as C
    c = {k.name: k for k in C.baselines()}[name]
    enc = lambda: c.compress(x, knob); dec = lambda b: c.decompress(b)
t_import = time.perf_counter() - t0
t1 = time.perf_counter(); e = enc(); t2 = time.perf_counter(); dec(e); t3 = time.perf_counter()
we, wd = [], []
for _ in range(10):
    a = time.perf_counter(); e = enc(); b = time.perf_counter(); dec(e); d = time.perf_counter()
    we.append(b - a); wd.append(d - b)
m = psutil.Process().memory_info()
print(json.dumps(dict(import_and_setup_s=t_import, first_encode_s=t2 - t1, first_decode_s=t3 - t2,
                      cold_total_s=t3 - t0, warm_encode_s=float(np.median(we)), warm_decode_s=float(np.median(wd)),
                      peak_mib=(getattr(m, "peak_wset", None) or m.rss) / 2**20)))
"""


def cold_memory(ckpt, knobs):
    out = {}
    for name in ORDER:
        k = knobs.get(name, "none")
        r = subprocess.run([sys.executable, "-c", COLD, name, str(k), str(ckpt)], capture_output=True, text=True)
        out[name] = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else dict(error=r.stderr[-400:])
        out[name]["knob"] = k
    base = subprocess.run([sys.executable, "-c", "import psutil, numpy; m = psutil.Process().memory_info();"
                           "print((getattr(m, 'peak_wset', None) or m.rss) / 2**20)"], capture_output=True, text=True)
    out["_python_numpy_baseline_peak_mib"] = float(base.stdout.strip())
    return out


# ──────────────────────────────────────────────────────────────────────────────
# aggregation
# ──────────────────────────────────────────────────────────────────────────────
def q(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], np.float64)
    if not v.size:
        return None
    return dict(p5=float(np.percentile(v, 5)), p25=float(np.percentile(v, 25)), p50=float(np.median(v)),
                p75=float(np.percentile(v, 75)), p95=float(np.percentile(v, 95)), n=int(v.size))


def summarise(rows):
    names = [c.name for c in baselines()]
    groups = {"all": rows}
    for r in rows:
        groups.setdefault(f"class:{r['distribution']}", []).append(r)
        groups.setdefault(f"dataset:{r['dataset']}", []).append(r)
    S = dict(n_fields=len(rows), groups={})
    for g, rs in groups.items():
        ga = dict(n=len(rs), ariadne=dict(bytes=q(r["ariadne"]["bytes"] for r in rs),
                                         rel_l1=q(r["ariadne"]["quality"]["rel_l1"] for r in rs),
                                         max_abs=q(r["ariadne"]["quality"]["max_abs"] for r in rs)))
        for n in names:
            cs = [r["compressors"].get(n, {}) for r in rs]
            errs = sum("error" in c for c in cs)
            if n == "zstd":
                ok = [c for c in cs if "fixed" in c]
                ga[n] = dict(bytes=q(c["fixed"]["bytes"] for c in ok), errors=errs,
                             ratio_vs_ariadne=q(c["fixed"]["bytes"] / r["ariadne"]["bytes"]
                                                for c, r in zip(cs, rs, strict=True) if "fixed" in c))
                continue
            me = [(c.get("matched_error"), r) for c, r in zip(cs, rs, strict=True) if "matched_error" in c]
            ms = [(c.get("matched_size"), r) for c, r in zip(cs, rs, strict=True) if "matched_size" in c]
            mok = [(m, r) for m, r in me if m["matched"]]
            sok = [(m, r) for m, r in ms if m["matched"]]
            ga[n] = dict(
                errors=errs,
                matched_error=dict(
                    n_matched=len(mok), n_unmatched=len(me) - len(mok),
                    n_non_monotone=sum(not m["monotone"] for m, _ in me),
                    bytes=q(m["point"]["bytes"] for m, _ in mok),
                    bytes_over_ariadne=q(m["point"]["bytes"] / r["ariadne"]["bytes"] for m, r in mok),
                    achieved_error_over_target=q(m["achieved_over_target"] for m, _ in mok),
                    fraction_smaller_than_ariadne=(float(np.mean([m["point"]["bytes"] < r["ariadne"]["bytes"]
                                                                  for m, r in mok])) if mok else None),
                    max_abs_over_ariadne=q(m["point"]["max_abs"] / r["ariadne"]["quality"]["max_abs"]
                                           for m, r in mok if r["ariadne"]["quality"]["max_abs"] > 0),
                    encode_s=q(m["timing"]["encode_s"] for m, _ in mok), decode_s=q(m["timing"]["decode_s"] for m, _ in mok)),
                matched_size=dict(
                    n_matched=len(sok), n_unmatched=len(ms) - len(sok),
                    rel_l1=q(m["point"]["rel_l1"] for m, _ in sok),
                    rel_l1_over_ariadne=q(m["point"]["rel_l1"] / r["ariadne"]["quality"]["rel_l1"] for m, r in sok
                                          if m["point"]["rel_l1"] is not None and r["ariadne"]["quality"]["rel_l1"]),
                    achieved_bytes_over_target=q(m["achieved_over_target"] for m, _ in sok),
                    fraction_lower_error_than_ariadne=(float(np.mean(
                        [(m["point"]["rel_l1"] if m["point"]["rel_l1"] is not None else math.inf)
                         < (r["ariadne"]["quality"]["rel_l1"] or math.inf) for m, r in sok])) if sok else None)))
        S["groups"][g] = ga
    # storage amortisation at matched error (all fields): Ariadne total = checkpoint + sum(files)
    s_a = np.mean([r["ariadne"]["bytes"] for r in rows])
    am = dict(checkpoint_bytes=CKPT_BYTES, ariadne_mean_file_bytes=float(s_a), raw_float32_bytes=RAW_BYTES,
              break_even_vs_raw_fields=CKPT_BYTES / (RAW_BYTES - s_a), vs={})
    for n in names:
        if n == "zstd":
            sz = [r["compressors"]["zstd"]["fixed"]["bytes"] for r in rows if "fixed" in r["compressors"].get("zstd", {})]
            per = [None for _ in sz]
        else:
            pairs = [(r["compressors"][n]["matched_error"], r) for r in rows if "matched_error" in r["compressors"].get(n, {})]
            sz = [m["point"]["bytes"] for m, _ in pairs if m["matched"]]
            per = [(CKPT_BYTES / (m["point"]["bytes"] - r["ariadne"]["bytes"]) if m["point"]["bytes"] > r["ariadne"]["bytes"]
                    else None) for m, r in pairs if m["matched"]]
        mean_c = float(np.mean(sz)) if sz else None
        am["vs"][n] = dict(mean_file_bytes_at_matched_error=mean_c, n_fields=len(sz),
                           break_even_fields=(CKPT_BYTES / (mean_c - s_a) if mean_c and mean_c > s_a else None),
                           never_breaks_even=bool(mean_c is not None and mean_c <= s_a),
                           per_field_break_even=q(per), per_field_never_fraction=(
                               float(np.mean([p is None for p in per])) if per and n != "zstd" else None))
    S["amortisation"] = am
    return S


# ──────────────────────────────────────────────────────────────────────────────
# figures
# ──────────────────────────────────────────────────────────────────────────────
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c2c2c2")
    ax.tick_params(colors="#666666", labelsize=8)
    ax.grid(color="#e7e7e7", linewidth=0.7)
    ax.set_axisbelow(True)


def fig_rd(rows, path, datasets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), dpi=130)
    for ax, ds in zip(axes.ravel(), datasets, strict=False):
        rs = [r for r in rows if r["dataset"] == ds]
        for n in ORDER[1:6]:
            pts = [p for r in rs for p in r["compressors"].get(n, {}).get("sweep", [])]
            if not pts:
                continue
            ks = sorted({p["knob"] for p in pts})
            curve = []
            for k in ks:
                sel = [p for p in pts if p["knob"] == k and p["rel_l1"] is not None]
                if len(sel) >= max(1, len(rs) // 2):
                    curve.append((np.median([p["bits_per_value"] for p in sel]), np.median([p["rel_l1"] for p in sel])))
            if curve:
                c = np.array(sorted(curve))
                ax.plot(c[:, 0], c[:, 1], color=COLORS[n], linewidth=1.6, label=n)
        bpv = [8 * r["ariadne"]["bytes"] / 16384 for r in rs]
        e = [r["ariadne"]["quality"]["rel_l1"] for r in rs if r["ariadne"]["quality"]["rel_l1"] is not None]
        if e:
            ax.errorbar(np.median(bpv), np.median(e), yerr=[[np.median(e) - np.percentile(e, 25)],
                                                              [np.percentile(e, 75) - np.median(e)]],
                        fmt="o", color=COLORS["ariadne"], markersize=8, markeredgecolor="white", label="ariadne (fixed)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.05, 40)
        ax.set_ylim(1e-7, 3)
        ax.set_title(ds.replace("synthetic/", "").replace("pdebench/", "").replace("the_well/", ""), fontsize=9)
        ax.set_xlabel("bits per value (complete file)", fontsize=8, color="#666666")
        ax.set_ylabel("rel-L1 (median over fields)", fontsize=8, color="#666666")
        _style(ax)
    h, lab = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def fig_latency(S, cold, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = S["groups"]["all"]
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=130)
    for n in ORDER:
        if n == "zstd":
            continue
        if n == "ariadne":
            c = cold.get("ariadne", {})
            t = c["warm_encode_s"] + c["warm_decode_s"] if "warm_encode_s" in c else None
        else:
            me = g[n]["matched_error"]
            t = me["encode_s"]["p50"] + me["decode_s"]["p50"] if me["encode_s"] else None
        if t is None:
            continue
        ax.barh(n, t, color=COLORS[n], height=0.6)
        ax.text(t * 1.15, n, f"{t * 1e3:.2f} ms" if t < 1 else f"{t:.2f} s", va="center", fontsize=8, color="#191919")
    ax.set_xscale("log")
    ax.set_xlabel("median encode + decode per 128x128 field, warm (s, log); baselines at Ariadne-matched error",
                  fontsize=8, color="#666666")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_amortisation(S, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    am = S["amortisation"]
    N = np.logspace(0, 7, 200)
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=130)
    ax.plot(N, N * am["raw_float32_bytes"], color="#191919", linewidth=1.2, label="raw float32")
    ax.plot(N, am["checkpoint_bytes"] + N * am["ariadne_mean_file_bytes"], color=COLORS["ariadne"], linewidth=2.2,
            label="ariadne (checkpoint + files)")
    ends = [("raw float32", N[-1] * am["raw_float32_bytes"], "#191919", am["raw_float32_bytes"]),
            ("ariadne", am["checkpoint_bytes"] + N[-1] * am["ariadne_mean_file_bytes"], COLORS["ariadne"],
             am["ariadne_mean_file_bytes"])]
    for n, v in am["vs"].items():
        if v["mean_file_bytes_at_matched_error"]:
            ax.plot(N, N * v["mean_file_bytes_at_matched_error"], color=COLORS.get(n, "#999999"), linewidth=1.4,
                    linestyle="-", label=f"{n} (matched error)" if n != "zstd" else "zstd (lossless)")
            ends.append((n, N[-1] * v["mean_file_bytes_at_matched_error"], COLORS.get(n, "#999999"),
                         v["mean_file_bytes_at_matched_error"]))
    # direct labels at the right edge (nudged apart in log space so overlapping lines stay identifiable)
    ends.sort(key=lambda e: e[1])
    ys, last = [], None
    for _, y, _, _ in ends:
        y = y if last is None or math.log10(y) - math.log10(last) > 0.18 else 10 ** (math.log10(last) + 0.18)
        ys.append(y)
        last = y
    for (name, _, col, per), y in zip(ends, ys, strict=True):
        ax.text(N[-1] * 1.25, y, f"{name}: {per / 1e3:.1f} kB/field", fontsize=7, color=col, va="center")
    ax.set_xlim(1, N[-1] * 40)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of 128x128 fields stored", fontsize=8, color="#666666")
    ax.set_ylabel("total bytes", fontsize=8, color="#666666")
    ax.legend(fontsize=7, frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
def fmt(x, nd=3):
    if x is None:
        return "NA"
    return f"{x:.{nd}f}" if 1e-3 <= abs(x) < 1e5 else f"{x:.2e}"


def write_md(path, S, cold, meta):
    g = S["groups"]["all"]
    L = [f"# Compression benchmark: split `{meta['split']}` ({meta['created']})", "",
         f"{S['n_fields']} fields (Phase B corpus, identical float32 inputs in physical units). Ariadne: its actual "
         f".acpu files and reconstructions from the Phase B run (implementation `{meta['impl']}`, FP32, 12 threads). "
         "Baselines: complete self-describing byte strings; single-threaded libraries. Matching metric: rel-L1 "
         "(RMSE where rel-L1 is NA). Sizes and errors are deterministic; millisecond baseline latencies are indicative "
         "where the run shared the CPU with other work (the evaluation-split run did).", "",
         "## Matched error: bytes a baseline needs to be at least as accurate as Ariadne (rel-L1 ≤ Ariadne's)", "",
         "| compressor | matched | unmatched | non-monotone | bytes / Ariadne bytes, median [p5–p95] | smaller than Ariadne | achieved err / target (median) | max-abs / Ariadne max-abs (median) |",
         "|---|---|---|---|---|---|---|---|"]
    for n in ORDER[1:6]:
        m = g[n]["matched_error"]
        r = m["bytes_over_ariadne"]
        L.append(f"| {n} | {m['n_matched']} | {m['n_unmatched']} | {m['n_non_monotone']} | "
                 + (f"{fmt(r['p50'])} [{fmt(r['p5'])}–{fmt(r['p95'])}]" if r else "NA")
                 + f" | {fmt(100 * m['fraction_smaller_than_ariadne'], 1) if m['fraction_smaller_than_ariadne'] is not None else 'NA'} % | "
                 f"{fmt((m['achieved_error_over_target'] or {}).get('p50'))} | {fmt((m['max_abs_over_ariadne'] or {}).get('p50'))} |")
    z = g["zstd"]
    L += ["", f"Lossless reference (zstd level 19 on raw float32): median {fmt(z['bytes']['p50'], 0)} B "
              f"({fmt(z['ratio_vs_ariadne']['p50'])}× Ariadne's file).", "",
          "## Matched size: error a baseline reaches within Ariadne's file size", "",
          "| compressor | matched | unmatched | rel-L1 / Ariadne rel-L1, median [p5–p95] | lower error than Ariadne |",
          "|---|---|---|---|---|"]
    for n in ORDER[1:6]:
        m = g[n]["matched_size"]
        r = m["rel_l1_over_ariadne"]
        L.append(f"| {n} | {m['n_matched']} | {m['n_unmatched']} | "
                 + (f"{fmt(r['p50'])} [{fmt(r['p5'])}–{fmt(r['p95'])}]" if r else "NA")
                 + f" | {fmt(100 * m['fraction_lower_error_than_ariadne'], 1) if m['fraction_lower_error_than_ariadne'] is not None else 'NA'} % |")
    L += ["", "## By distribution class (matched error: median bytes / Ariadne bytes)", "",
          "| class | n | " + " | ".join(ORDER[1:6]) + " |", "|---|---|" + "---|" * 5]
    for k, v in S["groups"].items():
        if k.startswith("class:"):
            L.append(f"| {k[6:]} | {v['n']} | " + " | ".join(
                fmt((v[n]["matched_error"]["bytes_over_ariadne"] or {}).get("p50")) for n in ORDER[1:6]) + " |")
    L += ["", "## By dataset (matched error: median bytes / Ariadne bytes; < 1 means the baseline is smaller)", "",
          "| dataset | n | Ariadne median rel-L1 | " + " | ".join(ORDER[1:6]) + " |", "|---|---|---|" + "---|" * 5]
    for k, v in sorted(S["groups"].items()):
        if k.startswith("dataset:"):
            L.append(f"| {k[8:]} | {v['n']} | {fmt((v['ariadne']['rel_l1'] or {}).get('p50'), 4)} | " + " | ".join(
                fmt((v[n]["matched_error"]["bytes_over_ariadne"] or {}).get("p50")) for n in ORDER[1:6]) + " |")
    am = S["amortisation"]
    L += ["", "## Storage amortisation (checkpoint 62,049,699 B counted once)", "",
          f"Ariadne mean file {fmt(am['ariadne_mean_file_bytes'], 0)} B. Break-even against raw float32 after "
          f"{fmt(am['break_even_vs_raw_fields'], 0)} fields.", "",
          "| vs | mean bytes per field | break-even (fields) | per-field: never breaks even |", "|---|---|---|---|"]
    for n, v in am["vs"].items():
        be = "never" if v["never_breaks_even"] else fmt(v["break_even_fields"], 0)
        L.append(f"| {n}{' (lossless)' if n == 'zstd' else ' (matched error)'} | {fmt(v['mean_file_bytes_at_matched_error'], 0)} | {be} | "
                 f"{fmt(100 * v['per_field_never_fraction'], 1) + ' %' if v['per_field_never_fraction'] is not None else 'n/a'} |")
    L += ["", "## Latency and memory (fresh process per compressor, KdV soliton field)", "",
          "| compressor | knob | cold total (import + setup + first encode/decode) | warm encode | warm decode | peak memory |",
          "|---|---|---|---|---|---|"]
    for n in ORDER:
        c = cold.get(n, {})
        if "error" in c:
            L.append(f"| {n} | | error: {c['error'][:80]} | | | |")
            continue
        L.append(f"| {n} | {c.get('knob')} | {fmt(c['cold_total_s'])} s | {fmt(c['warm_encode_s'] * 1e3)} ms | "
                 f"{fmt(c['warm_decode_s'] * 1e3)} ms | {fmt(c['peak_mib'], 1)} MiB |")
    L += ["", f"Python + NumPy interpreter alone: {fmt(cold['_python_numpy_baseline_peak_mib'], 1)} MiB. Ariadne runs "
              "with 12 threads; the baselines are single-threaded libraries (thread budgets differ and are stated).", "",
          "Unsupported: " + "; ".join(f"{k}: {v}" for k, v in UNSUPPORTED.items())]
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="upstream/ariadne/weights/ariadne_final.pt")
    ap.add_argument("--split", choices=["pilot", "evaluation"], required=True)
    ap.add_argument("--public", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--impl", default="80eb422ec2282dcf", help="Phase B implementation version (cached results)")
    ap.add_argument("--cache", default=".cache/ariadne_cpu/results")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-cold", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = run_fields(a, out)
    S = summarise(rows)
    knobs = {}
    for n in ORDER[1:6]:
        ks = [r["compressors"][n]["matched_error"]["point"]["knob"] for r in rows
              if r["compressors"].get(n, {}).get("matched_error", {}).get("matched")]
        if ks:
            knobs[n] = float(np.median(ks))
    cold = {} if a.no_cold else cold_memory(a.checkpoint, knobs)
    meta = dict(split=a.split, created=time.strftime("%Y-%m-%dT%H:%M:%S"), impl=a.impl)
    (out / "summary.json").write_text(json.dumps(dict(meta=meta, summary=S, cold_memory=cold,
                                                      compressors=[c.describe() for c in baselines()],
                                                      unsupported=UNSUPPORTED), indent=1), encoding="utf-8")
    ds = ["synthetic/kdv_2_soliton", "synthetic/burgers_cole_hopf", "synthetic/multiscale_fourier",
          "pdebench/2d_cfd_m1.0_eta0.01/density", "pdebench/2d_diff_react/u", "the_well/gray_scott/B"]
    fig_rd(rows, out / "rate_distortion.png", ds)
    fig_amortisation(S, out / "amortisation.png")
    if cold:
        fig_latency(S, cold, out / "latency.png")
        write_md(out / "report.md", S, cold, meta)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
