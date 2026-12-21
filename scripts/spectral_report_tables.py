#!/usr/bin/env python
"""Tables of the spectral-curve study for the report and docs/curve_hypothesis.md, read from results.json.

    python scripts/spectral_report_tables.py --results benchmarks/results/spectral/eval --tag kdv
    python scripts/spectral_report_tables.py --results benchmarks/results/spectral/sg_eval --tag sg

Writes docs/report/generated/spectral_<tag>.tex and prints the same tables as Markdown. Cells are medians with
bootstrap 95 % CIs over trajectories, as stored by the analysis scripts; nothing is recomputed here.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

NAME = dict(truth="truth", sampled="sampled truth", ariadne="Ariadne", patchvq="PatchVQ", raw="raw patches",
            untrained="untrained Ariadne", specvq="option B", noise="noise reference", unlifted="unlifted")

SG_COL = {"1.0": "SG vs phi4", "mixed": "mixed (not scored)"}


def g(x):
    return f"{x:.3g}" if abs(x) >= 1e-3 or x == 0 else f"{x:.2e}"


def ci(v):
    return f"{g(v[0])} [{g(v[1])}, {g(v[2])}]"


def emit(title, head, rows):
    """-> (tex, markdown)."""
    tex = ("\\begin{table}[h]\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}\\caption{" + title
           + "}\n\\begin{tabular}{l" + "r" * (len(head) - 1)
           + "}\\toprule\n" + " & ".join(head) + "\\\\\\midrule\n"
           + "\n".join(" & ".join(r).replace("%", "\\%") + "\\\\" for r in rows) + "\n\\bottomrule\\end{tabular}"
           "\\end{table}\n")
    mdt = title.replace("$\\ge$", "≥").replace("$>$", ">")
    md = (f"**{mdt}**\n\n| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
          + "\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n")
    return tex, md


def tables(r, tag):
    out = []
    zk = "kappa_rel_err" if tag == "kdv" else "z_rel_err"
    zero = "0.0" if tag == "kdv" else None
    rows = []
    for rep, d in r["L1"].items():
        if "all" not in d:                                              # diagnostics such as the SG lift effect
            continue
        a = d["all"]
        row = [NAME.get(rep, rep), f"{100 * a['count_correct']:.1f}%", ci(a[zk]), ci(a["gap_rel_err"])]
        if zero:
            row.append(g(d[zero]["gap_rel_err"][0]))
        rows.append(row)
    head = ["representation", "count correct", "rel. eigenvalue err.", "rel. gap-width err."]
    out.append(emit(f"L1 (curve of the decoded field), all trajectories; gap floor {g(r['gap_floor'])}",
                    head + (["gap err., KdV"] if zero else []), rows))
    raw = r["L2"]["raw"]["all"]
    rows = [[NAME.get(rep, rep), ci(d["all"]["e_q_bound"]), f"{d['all']['e_q_bound'][0] / raw['e_q_bound'][0]:.2f}",
             ci(d["all"]["e_q_cont"]), f"{d['all']['e_q_cont'][0] / raw['e_q_cont'][0]:.2f}"]
            for rep, d in r["L2"].items()]
    out.append(emit("L2 (patch-local MLP, exact composition): RMS error of q; ratio to raw patches (bar: 2)",
                    ["representation", "bound region", "/ raw", "continuum", "/ raw"], rows))
    for w, title in (("static", "SC3s static witness"), ("dynamic_L1", "SC3d dynamic witness, L1 curves"),
                     ("dynamic_L2", "SC3d dynamic witness, L2 curves")):
        block = r["L3"][w]
        cols = list(next(iter(block.values())).keys())
        rows = [[NAME.get(rep, rep)] + [f"{v[c][0]:.3f} [{v[c][1]:.3f}]" for c in cols] for rep, v in block.items()]
        out.append(emit(f"{title}: AUC [CI lower bound]; pass = AUC $\\ge$ 0.9 and lower bound $>$ 0.5",
                        ["representation"] + [f"eps = {c}" if tag == "kdv" else SG_COL.get(c, c) for c in cols], rows))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--tag", choices=("kdv", "sg"), required=True)
    a = ap.parse_args()
    r = json.loads((Path(a.results) / "results.json").read_text())
    t = tables(r, a.tag)
    sys.stdout.reconfigure(encoding="utf-8")                            # Windows consoles default to cp1252
    Path(f"docs/report/generated/spectral_{a.tag}.tex").write_text("\n".join(x for x, _ in t), encoding="utf-8")
    print("\n".join(m for _, m in t))


if __name__ == "__main__":
    main()
