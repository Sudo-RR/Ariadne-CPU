#!/usr/bin/env python
"""Evaluate Ariadne-CPU on the synthetic corpus (and, later, public subsets) and write a dataset report.

    python scripts/evaluate_corpus.py --split pilot --out benchmarks/results/datasets/pilot
    python scripts/evaluate_corpus.py --split evaluation --out benchmarks/results/datasets/evaluation

The pilot split is for development; the evaluation split is reserved for final validation (do not tune on it).
Normalisation per dataset is fitted on the calibration split only. Results are cached under --cache.
Writes <out>/report.json (every field row + summaries), report.md and rel_l2_anomaly.png.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from ariadne_cpu import Tokenizer, __version__
from ariadne_cpu.benchmark import cpu_name
from ariadne_cpu.datasets import synthetic
from ariadne_cpu.evaluation import ResultCache, evaluate, fit_normalisations, implementation_version, summarise


def fmt(x, nd=4):
    return "NA" if x is None else (f"{x:.{nd}f}" if abs(x) >= 1e-3 else f"{x:.2e}")


def write_md(path, rep):
    S = rep["summary"]
    L = [f"# Dataset evaluation: split `{rep['split']}` ({rep['created']})", "",
         f"{S['overall']['n']} fields; checkpoint `{rep['checkpoint_sha256'][:12]}`; implementation `{rep['impl']}`; "
         f"backend torch FP32, {rep['threads']} threads; {rep['env']['cpu']}; torch {rep['env']['torch']}."
         + (" Re-scored from cached reconstructions of that implementation (model not re-run)." if rep.get("rescored") else ""),
         "Normalisation: one affine transform per dataset fitted on its calibration split "
         f"({rep['n_calibration']} fields), applied unchanged. Errors are in physical units.", "",
         "`rel_l2_anomaly` = ||error|| / ||field − mean(field)||: error relative to the field's variation (rel-L1 and "
         "rel-L2 are relative to the field's magnitude, which hides structural loss on fields with a large offset). "
         "Relative metrics are NA when the reference norm is below 1e-6 x the dataset's normalisation scale "
         "(numerically zero); absolute errors are always given.", "",
         "Pooled rel-L1 over the whole corpus is dominated by the largest-magnitude fields (high-dynamic-range "
         f"stress test) and is not a useful summary: overall {fmt(S['overall']['pooled_rel_l1'])}. Use the per-dataset "
         "and per-class rows.", "",
         "## By dataset (median [p5–p95])", "",
         "| dataset | class | category | n | pooled rel-L1 | rel-L1 | rel-L2 anomaly | max abs | |y|>50 | amp-saturated |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, d in sorted(S["datasets"].items()):
        r1, ra, ma = d["rel_l1"], d["rel_l2_anomaly"], d["max_abs"]
        L.append(f"| {k} | {d['distribution']} | {d['category']} | {d['n']} | {fmt(d['pooled_rel_l1'])} | "
                 f"{fmt(r1['p50'])} [{fmt(r1['p5'])}–{fmt(r1['p95'])}] | "
                 + (f"{fmt(ra['p50'])} [{fmt(ra['p5'])}–{fmt(ra['p95'])}]" if ra else "NA")
                 + f" | {fmt(ma['p50'])} | {d['y_warn']} | {d['amp_saturated_fields']} |")
    L += ["", "## By distribution class", "", "| class | n | pooled rel-L1 | median rel-L2 anomaly |", "|---|---|---|---|"]
    for k, d in sorted(S["distribution_classes"].items()):
        L.append(f"| {k} | {d['n']} | {fmt(d['pooled_rel_l1'])} | {fmt((d['rel_l2_anomaly'] or {}).get('p50'))} |")
    o = S["overall"]
    enc, dec = o["encode_s"], o["decode_s"]
    L += ["", "## Performance", "",
          f"Per field, as measured when each result was computed (12 threads): encode median {enc['p50']:.3f} s "
          f"(p95 {enc['p95']:.3f}), decode median {dec['p50']:.3f} s (p95 {dec['p95']:.3f}), n = {enc['n']}. "
          f"This report's wall time: {rep['wall_s']:.0f} s.",
          f"File size: {o['file_bytes']['p50']:.0f} B median (max {o['file_bytes']['max']:.0f} B).", "",
          "## Failure cases: 15 worst fields by rel-L2 anomaly", "",
          "| field | rel-L2 anomaly | rel-L1 | max abs | field std |", "|---|---|---|---|---|"]
    for w in S["worst_by_rel_l2_anomaly"]:
        L.append(f"| {w['key']} | {fmt(w['rel_l2_anomaly'])} | {fmt(w['rel_l1'])} | {fmt(w['max_abs'])} | "
                 f"{fmt(w['field_std'])} |")
    na = S["relative_na_fields"]
    L += ["", f"Fields with relative metrics NA (numerically zero reference): {len(na)}."]
    for w in na:
        L.append(f"- {w['key']}: RMSE {fmt(w['rmse'])}, max abs {fmt(w['max_abs'])}; {w['reason']}")
    flagged = [r for r in rep["rows"] if r["y_warn"] or r["amp_saturated_frac"] > 0]
    L += ["", f"Fields with normalised |y| > 50 or saturated amplitude codes: {len(flagged)}."]
    for r in flagged[:20]:
        L.append(f"- {r['key']}: |y|max {r['y_abs_max']:.3g}, amplitude codes at 0/1023: "
                 f"{100 * r['amp_saturated_frac']:.1f} %, rel-L2 anomaly {fmt(r['rel_l2_anomaly'])}")
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def plot(path, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ds = sorted({r["dataset"] for r in rows})
    data = [[r["rel_l2_anomaly"] for r in rows if r["dataset"] == d and r["rel_l2_anomaly"]] for d in ds]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(ds) + 1.2), dpi=130)
    ax.boxplot(data, orientation="horizontal", widths=0.55, showfliers=True, patch_artist=True,
               boxprops=dict(facecolor="#cce3fd", edgecolor="#2370cd", linewidth=1),
               medianprops=dict(color="#0e3d7e", linewidth=2), whiskerprops=dict(color="#2370cd"),
               capprops=dict(color="#2370cd"), flierprops=dict(marker="o", markersize=3, markerfacecolor="#2370cd",
                                                               markeredgecolor="none", alpha=0.6))
    ax.set_yticks(range(1, len(ds) + 1), [d.split("/", 1)[1] for d in ds], fontsize=9)
    ax.set_xscale("log")
    ax.axvline(1.0, color="#666666", linewidth=1)
    ax.text(1.05, len(ds) + 0.45, "error = field variation", fontsize=8, color="#666666", va="bottom")
    ax.set_xlabel("rel-L2 anomaly error  ||error|| / ||field − mean||  (log scale)", fontsize=9, color="#666666")
    ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c2c2c2")
    ax.tick_params(colors="#666666", labelsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="upstream/ariadne/weights/ariadne_final.pt")
    ap.add_argument("--split", choices=["pilot", "evaluation"], required=True)
    ap.add_argument("--n", type=int, default=None, help="fields per family (default: the split's)")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--cache", default=".cache/ariadne_cpu/results")
    ap.add_argument("--public", action="store_true", help="add the public PDEBench / The Well subsets (network)")
    ap.add_argument("--synthetic", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--impl", default=None, help="use cached results of this implementation version")
    ap.add_argument("--rescore", action="store_true", help="never run the model: re-score cached results only")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    codec = Tokenizer.from_checkpoint(a.checkpoint, threads=a.threads)
    calib = synthetic.corpus("calibration") if a.synthetic else []
    fields = synthetic.corpus(a.split, a.n) if a.synthetic else []
    reader = None
    if a.public:
        from ariadne_cpu.datasets import public
        reader = public.PublicReader()
        calib += reader.corpus("calibration")
        fields += reader.corpus(a.split)
    norms = fit_normalisations(calib)
    t0 = time.perf_counter()
    impl = a.impl or implementation_version()
    rows = evaluate(codec, fields, norms, ResultCache(a.cache), impl=impl, require_cached=a.rescore)
    wall = time.perf_counter() - t0
    rep = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), split=a.split, threads=a.threads, wall_s=wall,
               checkpoint_sha256=codec.checkpoint_sha256, impl=impl, rescored=a.rescore, ariadne_cpu=__version__,
               env=dict(cpu=cpu_name(), os=platform.platform(), torch=torch.__version__, numpy=np.__version__),
               n_calibration=len(calib), normalisations={k: v.to_dict() for k, v in norms.items()},
               field_meta={f.key: f.meta.to_dict() for f in fields}, rows=rows, summary=summarise(rows, fields))
    if reader is not None:
        from ariadne_cpu.datasets import public
        rep["public"] = dict(sources=public.manifest(), bytes_fetched_this_run=reader.fetched(),
                             cache_bytes=reader.cache_bytes())
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
    write_md(out / "report.md", rep)
    plot(out / "rel_l2_anomaly.png", rows)
    print(f"wrote {out}/report.{{json,md}} and rel_l2_anomaly.png; pooled rel-L1 "
          f"{rep['summary']['overall']['pooled_rel_l1']:.5f}; wall {wall:.0f} s")


if __name__ == "__main__":
    main()
