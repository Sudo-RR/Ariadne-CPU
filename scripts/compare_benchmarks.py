#!/usr/bin/env python
"""Is a benchmark run a reproduction of a reference run? Rules fixed BEFORE looking at the new numbers:

  sizes, token parity, thread agreement   exact (deterministic quantities)
  accuracy (rel-L1 / rel-L2 / max abs)    |difference| <= 1e-9 relative (deterministic FP32 path on the same machine)
  latency medians                         |median_new - median_ref| / median_ref <= tol, with
                                          tol = max(5 %, spread_ref, spread_new), spread = (p95 - median) / median.
                                          The reference run (benchmark schema v1) stored no raw samples, so its upper
                                          dispersion is the only available uncertainty proxy; documented as such.
  BF16 timings (n = 5) and stages with a median < 1 ms are reported, not judged (too few runs / timer resolution).

    python scripts/compare_benchmarks.py benchmarks/results/baseline_fp32.json \
        benchmarks/results/phase2A_repro_fp32.json \
        --out benchmarks/results/phase2A_repro_comparison.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def spread(s):
    return (s["p95"] - s["median"]) / s["median"] if s["median"] > 0 else 0.0


def judge(ref, new, floor=0.05):
    tol = max(floor, spread(ref), spread(new))
    d = (new["median"] - ref["median"]) / ref["median"]
    return d, tol, abs(d) <= tol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("new")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = json.loads(Path(a.reference).read_text(encoding="utf-8"))
    N = json.loads(Path(a.new).read_text(encoding="utf-8"))
    lines, fails = [f"# Reproduction check: `{Path(a.new).name}` vs `{Path(a.reference).name}`", "",
                    f"Reference created {R['created']}, new created {N['created']}; same protocol: "
                    f"{R['protocol'] == {k: N['protocol'][k] for k in R['protocol']}}.", ""], []

    lines += ["## Deterministic quantities (must match exactly)", "", "| quantity | reference | new | match |",
              "|---|---|---|---|"]
    for k in ("payload_bytes", "file_bytes"):
        ok = R["file"][k] == N["file"][k]
        fails += [] if ok else [k]
        lines.append(f"| {k} | {R['file'][k]} | {N['file'][k]} | {'yes' if ok else 'NO'} |")
    for name, rf in R["accuracy"]["fields"].items():
        nf = N["accuracy"]["fields"][name]
        for m in ("rel_l1", "rel_l2", "max_abs"):
            r, n = rf["vs_true"][m], nf["vs_true"][m]
            both = r is not None and n is not None
            ok = (r is None and n is None) or (both and abs(n - r) <= 1e-9 * max(abs(r), 1e-30))
            if not ok:
                fails.append(f"{name}.{m}")
        vu = nf.get("vs_upstream", {})
        up_ok = vu.get("morph_agree") == 1.0 and vu.get("amp_agree") == 1.0
        th_ok = all(v == 1.0 for v in nf["token_agreement_vs_threads"].values())
        fails += [] if up_ok else [f"{name}.upstream_tokens"]
        fails += [] if th_ok else [f"{name}.thread_tokens"]
    n_fields = len(R["accuracy"]["fields"])
    lines.append(f"| accuracy metrics, {n_fields} fields x 3 | | | "
                 f"{'yes' if not any('.rel' in f or '.max' in f for f in fails) else 'NO'} |")
    lines.append(f"| tokens = upstream, all fields | 100 % | "
                 f"{'100 %' if not any('upstream' in f for f in fails) else 'NOT 100 %'} | "
                 f"{'yes' if not any('upstream' in f for f in fails) else 'NO'} |")
    lines.append(f"| tokens identical across threads | yes | "
                 f"{'yes' if not any('thread' in f for f in fails) else 'NO'} | "
                 f"{'yes' if not any('thread' in f for f in fails) else 'NO'} |")
    lines.append(f"| pooled rel-L1 | {R['accuracy']['pooled_rel_l1']:.6f} | {N['accuracy']['pooled_rel_l1']:.6f} | |")

    lines += ["", "## Latency medians (tolerance = max(5 %, reference spread, new spread))", "",
              "| stage | threads | ref median (s) | new median (s) | change | tolerance | reproduced |",
              "|---|---|---|---|---|---|---|"]
    rows = [(k, N["protocol"]["threads"], R["latency"][k], N["latency"][k]) for k in R["latency"] if k in N["latency"]]
    for t, d in R["thread_sweep"].items():
        for k, s in d.items():
            if isinstance(s, dict) and k in N["thread_sweep"].get(t, {}):
                rows.append((k, t, s, N["thread_sweep"][t][k]))
    for k, t, r, n in rows:
        if r["median"] < 1e-3 or r["n"] < 10:
            lines.append(f"| {k} | {t} | {r['median']:.4g} | {n['median']:.4g} | | | not judged |")
            continue
        d, tol, ok = judge(r, n)
        fails += [] if ok else [f"latency {k}@{t}"]
        lines.append(f"| {k} | {t} | {r['median']:.4f} | {n['median']:.4f} | {100 * d:+.1f} % | {100 * tol:.1f} % | "
                     f"{'yes' if ok else 'NO'} |")
    rb, nb = R.get("bf16", {}).get("timing", {}), N.get("bf16", {}).get("timing", {})
    for k in rb:
        lines.append(f"| bf16 {k} (n={rb[k]['n']}) | {R['protocol']['threads']} | {rb[k]['median']:.3f} | "
                     f"{nb.get(k, {}).get('median', float('nan')):.3f} | | | not judged |")
    rm, nm = (R.get("memory") or {}).get("peak_mib"), (N.get("memory") or {}).get("peak_mib")
    lines += ["", f"Peak memory: reference {rm} MiB, new {nm} MiB.", "",
              "## Verdict", "", "REPRODUCED" if not fails else "NOT REPRODUCED: " + ", ".join(fails)]
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-3:]))


if __name__ == "__main__":
    main()
