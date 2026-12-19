#!/usr/bin/env python
"""LaTeX tables for the report, generated from results.json (no number is typed by hand).

    python scripts/integrability_report_tables.py --results benchmarks/results/integrability/eval \
        --out docs/report/generated/tables_kdv.tex
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPS = ("ariadne", "untrained", "patchvq", "raw")
NAME = {"ariadne": "Ariadne", "untrained": "Ariadne (untrained)", "patchvq": "PatchVQ", "raw": "raw patches",
        "oracle": "physical densities"}


def f3(v):
    return "--" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.3f}"


def lab(res, e):
    if res.get("system", "kdv") == "kg":
        return {"sine-Gordon": "sine-Gordon", "phi^4": "$\\phi^4$"}[res["eps_labels"][res["eps"].index(e)]]
    return f"$\\varepsilon={e:g}$"


def tex_h1(res, tag):
    e0, e1 = res["eps"][0], res["eps"][-1]
    t = "\\kappa" if res.get("target_name", "kappa") == "kappa" else "v"
    rows = []
    for r in REPS:
        cells = []
        for e in (e0, e1):
            h = res["H1"][f"{e:.2f}"]
            cells += [f3(h.get(f"{r}_morph_r2")), f3(h.get(f"{r}_amp_r2")), f3(h.get(f"{r}_knn_r2"))]
        rows.append(f"{NAME[r]} & " + " & ".join(cells) + " \\\\")
    n = res["H1"][f"{e0:.2f}"]["n_core_patches"]
    return (f"\\begin{{table}}[h]\\centering\\small\n\\caption{{H1: held-out $R^2$ of ${t}$ predicted from ONE core "
            f"patch ({n} core patches at {lab(res, e0)}); code lookup (morphology / amplitude) and $k$NN on the vector."
            f"}}\\label{{tab:h1-{tag}}}\n\\begin{{tabular}}{{lcccccc}}\\toprule\n"
            f" & \\multicolumn{{3}}{{c}}{{{lab(res, e0)}}} & \\multicolumn{{3}}{{c}}{{{lab(res, e1)}}}\\\\\n"
            "representation & morph. & amp. & $k$NN & morph. & amp. & $k$NN\\\\\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\\end{tabular}\\end{table}\n")


def tex_h2(res, tag):
    rows = []
    S = res["H2"]["summary"]
    A = res["H2"]["auc"]
    sur = res["H2"]["surrogate"]
    for e in res["eps"]:
        pre, post = S[f"{e:.2f}_pre"], S[f"{e:.2f}_post"]
        auc = A.get(f"{e:.2f}_post")
        rows.append(" & ".join([lab(res, e), str(pre["n"]), str(post["n"]),
                                f"{pre['d_phys']:.1e}" if pre["n"] else "--",
                                f"{post['d_phys']:.1e}" if post["n"] else "--",
                                f3(pre["ariadne_any"]) if pre["n"] else "--", f3(post["ariadne_any"]) if post["n"] else "--",
                                f3(post["patchvq_any"]) if post["n"] else "--",
                                f3(sur[f"{e:.2f}"]["ariadne_any"]["median_ratio"]),
                                f3(sur[f"{e:.2f}"]["patchvq_any"]["median_ratio"]),
                                f3(auc["ariadne_any"]) if auc else "--"]) + " \\\\")
    return ("\\begin{table}[h]\\centering\\small\n\\caption{H2: separated windows before (pre) and after (post) "
            "collisions; medians of the physical deviation from the ideal-elastic twin $d_{\\rm phys}$ and of the share "
            "of patches whose token changes; ratio real / phase-randomised surrogate (post, median); AUC of Ariadne's "
            f"token change against the integrable system (post).}}\\label{{tab:h2-{tag}}}\n"
            "\\begin{tabular}{lrrccccccccc}\\toprule\n"
            " & \\multicolumn{2}{c}{windows} & \\multicolumn{2}{c}{$d_{\\rm phys}$} & \\multicolumn{3}{c}{token change} "
            "& \\multicolumn{2}{c}{real/surr.} & AUC\\\\\n"
            "system & pre & post & pre & post & Ar.\\ pre & Ar.\\ post & PVQ post & Ar. & PVQ & Ar.\\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def tex_sens(res, tag):
    s = res["H2"]["sensitivity"]
    d = np.array(s["deltas"])

    def half(y):
        y = np.asarray(y, float)
        i = np.flatnonzero(y >= 0.5)
        return f"{d[i[0]]:.0e}" if len(i) else "$>10^{-1}$"
    rows = [f"{NAME[r]} & {half(s[r]['bg'])} & {half(s[r]['fg'])} \\\\" for r in ("ariadne", "untrained", "patchvq")]
    return ("\\begin{table}[h]\\centering\\small\n\\caption{Sensitivity: smallest perturbation amplitude $\\delta$ "
            f"(physical units, smooth random field) that changes at least half of the tokens, over {s['n_windows']} "
            "separated windows of the integrable system; background = patches within $10^{-2}$ of a vacuum value on all 16 points.}"
            f"\\label{{tab:sens-{tag}}}\n\\begin{{tabular}}{{lcc}}\\toprule\n"
            "representation & background & foreground\\\\\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\\end{tabular}\\end{table}\n")


def tex_h3a(res, tag):
    P = res["H3"]["probes"]
    targets = res.get("targets") or ["T1", "T2", "T3", "T4", "lax_N", "lax_kmax", "lax_ksum"]
    feats = ["oracle", "ariadne_pooled", "ariadne_hist", "untrained_pooled", "patchvq_pooled", "patchvq_hist",
             "raw_pooled", "raw_linear"]
    head = " & ".join(t.replace("_", "\\_") for t in targets)
    rows = [f"{fn.replace('_', ' ')} & " + " & ".join(f3(P[f'{fn}:{t}']['r2_all']) for t in targets) + " \\\\"
            for fn in feats]
    return ("\\begin{table}[h]\\centering\\small\n\\caption{H3a: held-out $R^2$ of ridge probes on additive window "
            f"features (all systems pooled for training).}}\\label{{tab:h3a-{tag}}}\n"
            f"\\begin{{tabular}}{{l{'c' * len(targets)}}}\\toprule\nfeatures & {head}\\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def tex_h3b(res, tag, n_dir=6):
    Sp = res["H3"]["spectra"]
    rows = []
    for fn in ("oracle", "ariadne_pooled", "ariadne_hist", "untrained_pooled", "patchvq_pooled", "raw_pooled"):
        for e in res["eps"]:
            s = Sp[f"{fn}:{e:.2f}"]
            cells = []
            for j in range(min(n_dir, len(s["lam_test"]))):
                cells.append(f"{s['lam_test'][j]:.1e}")
            cells += ["--"] * (n_dir - len(cells))
            rows.append(f"{fn.replace('_', ' ')} & {lab(res, e)} & " + " & ".join(cells) + " \\\\")
        rows.append("\\addlinespace")
    j = res.get("key_direction", 3) + 1
    return ("\\begin{table}[h]\\centering\\footnotesize\n\\caption{H3b: held-out conservation spectra $\\lambda_j$ "
            f"(within- / total-variance ratio of the training eigen-directions); direction {j} is the first that the "
            f"oracle predicts to be conserved only in the integrable system.}}\\label{{tab:h3b-{tag}}}\n"
            f"\\begin{{tabular}}{{ll{'c' * n_dir}}}\\toprule\nfeatures & system & "
            + " & ".join(f"$\\lambda_{i + 1}$" for i in range(n_dir)) + "\\\\\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\\end{tabular}\\end{table}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = json.loads((Path(a.results) / "results.json").read_text())
    tag = res.get("system", "kdv")
    txt = (f"% generated by scripts/integrability_report_tables.py from {a.results}/results.json\n"
           + tex_h1(res, tag) + tex_h2(res, tag) + tex_sens(res, tag) + tex_h3a(res, tag) + tex_h3b(res, tag))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(txt, encoding="utf-8")
    for name, fn in (("h1", tex_h1), ("h2", tex_h2), ("sens", tex_sens), ("h3a", tex_h3a), ("h3b", tex_h3b)):
        (out.parent / f"{out.stem}_{name}.tex").write_text(fn(res, tag), encoding="utf-8")
    print(f"wrote {out} and its per-table parts")


if __name__ == "__main__":
    main()
