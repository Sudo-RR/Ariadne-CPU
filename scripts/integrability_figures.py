#!/usr/bin/env python
"""Static figures (PDF + PNG) of the integrability probes for the LaTeX report, from results.json and the cache.

    python scripts/integrability_figures.py --split eval --results benchmarks/results/integrability/eval \
        --out docs/report/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from ariadne_cpu.integrable import probe_data as pd  # noqa: E402
from ariadne_cpu.integrable import probe_store  # noqa: E402

INK, INK2 = "#191919", "#666666"
REP_COLOR = {"ariadne": "#257de0", "patchvq": "#f47230", "raw": "#00b894", "untrained": "#6a4ce2", "oracle": INK}
REP_NAME = {"ariadne": "Ariadne", "untrained": "Ariadne (untrained)", "patchvq": "PatchVQ", "raw": "raw patches",
            "oracle": "physical densities"}
EPS_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#efefef", "#dc3c3d"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9.5, "legend.frameon": False, "figure.dpi": 150})


def lab(res, e):
    if res.get("system", "kdv") == "kg":
        return {"sine-Gordon": "sine-Gordon", "phi^4": "$\\phi^4$"}[res["eps_labels"][res["eps"].index(e)]]
    return f"$\\varepsilon = {e:g}$"


def xaxis(res, ax, values):
    """x positions for eps-dependent summaries: log eps (0 drawn at 0.01) for KdV, categories for kg."""
    if res.get("system", "kdv") == "kg":
        ax.set_xticks(range(len(values)), [lab(res, e) for e in values])
        ax.set_xlim(-0.5, len(values) - 0.5)
        return list(range(len(values)))
    ax.set_xscale("log")
    ax.set_xlabel("$\\varepsilon$ (0 drawn at 0.01)")
    return [max(e, 0.01) for e in values]


def tname(res):
    return "$\\kappa$" if res.get("target_name", "kappa") == "kappa" else "$v$"


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", bbox_inches="tight", dpi=170)
    plt.close(fig)


def code_hue(c):
    return ((np.asarray(c, np.uint64) * np.uint64(2654435761)) % np.uint64(4096)).astype(float) / 4096.0


def fig_worldlines(root, man, split, eps_pair, out, res):
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex=True, sharey=True, constrained_layout=True)
    for c, e in enumerate(eps_pair):
        sysarg = None if res.get("system", "kdv") == "kdv" else res["system"]
        f = probe_store.load_field(root, split, "pair", 0, e, sysarg)
        tok = probe_store.load_tokens(man["tokenizers"]["official"]["dir"], split, "pair", 0, e)
        T = f["u"].shape[1] * pd.DT_ROW
        lo, hi = (-0.1, 2.9) if res.get("system", "kdv") == "kdv" else (-1.2, 1.2)
        im = ax[0, c].imshow(f["u"], origin="lower", aspect="auto", cmap=SEQ, vmin=lo, vmax=hi,
                             extent=[0, T, -pd.L / 2, pd.L / 2], interpolation="nearest")
        M = np.concatenate([m.reshape(32, 32) for m in tok["morph"]], axis=1)
        ax[1, c].imshow(code_hue(M), origin="lower", aspect="auto", cmap="hsv", vmin=0, vmax=1,
                        extent=[0, T, -pd.L / 2, pd.L / 2], interpolation="nearest")
        ax[0, c].set_title(("$u(x,t)$, " if res.get("system", "kdv") == "kdv" else "$\\chi(x,t)$, ") + lab(res, e))
        ax[1, c].set_title("Ariadne morphology code per patch, " + lab(res, e))
        for r in range(2):
            for k in range(1, f["u"].shape[1] // pd.W):
                ax[r, c].axvline(k * pd.W * pd.DT_ROW, color="white", lw=0.6)
        ax[1, c].set_xlabel("$t$")
    ax[0, 0].set_ylabel("$x$")
    ax[1, 0].set_ylabel("$x$")
    fig.colorbar(im, ax=ax[0, :], shrink=0.8, label="$u$" if res.get("system", "kdv") == "kdv" else "$\\chi$")
    save(fig, out, "worldlines")


def fig_h1(res, out):
    h = res["H1"][f"{res['eps'][0]:.2f}"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), constrained_layout=True)
    metrics = [("morph", "morph. code"), ("amp", "amp. code"), ("joint", "both codes"), ("knn", "vector (kNN)")]
    reps = ["ariadne", "untrained", "patchvq", "raw"]
    w = 0.2
    for j, r in enumerate(reps):
        ys = [h.get(f"{r}_{m}_r2" if m != "knn" else f"{r}_knn_r2", np.nan) for m, _ in metrics]
        ax[0].bar(np.arange(4) + (j - 1.5) * w, ys, w, color=REP_COLOR[r], label=REP_NAME[r])
    ax[0].set_xticks(range(4), [m_lab for _, m_lab in metrics])
    ax[0].set_ylim(-0.2, 1)
    ax[0].axhline(0, color=INK2, lw=0.6)
    ax[0].set_ylabel("held-out $R^2$ of " + tname(res))
    ax[0].set_title(tname(res) + " from one core patch")
    ax[0].legend(fontsize=7, ncol=2, loc="lower left")
    for r in ("ariadne", "untrained", "patchvq"):
        jd = h[f"{r}_jaccard_vs_dkappa"]
        ax[1].plot(range(len(jd)), list(jd.values()), "o-", color=REP_COLOR[r], label=REP_NAME[r], ms=4)
        ax[1].plot([len(jd)], [h[f"{r}_jaccard_same_soliton_w0_w2"]], "D", color=REP_COLOR[r], ms=5)
        labels = list(jd) + ["same\nsoliton"]
    ax[1].set_xticks(range(len(labels)), labels, fontsize=7)
    ax[1].set_xlabel("$|\\Delta " + tname(res).strip("$") + "|$")
    ax[1].set_ylabel("Jaccard of core code sets")
    ax[1].set_title("soliton vocabulary overlap")
    save(fig, out, "h1")


def fig_h2(res, out):
    rows = res["H2"]["rows"]
    eps_list = res["eps"]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6), constrained_layout=True)
    for c, r in enumerate(("ariadne", "patchvq")):
        for j, e in enumerate(eps_list):
            for typ, mfc in (("pre", "none"), ("post", None)):
                sel = [x for x in rows if x["eps"] == e and ((x["n_coll"] == 0) == (typ == "pre"))]
                ax[c].scatter([x["d_phys"] for x in sel], [x[f"{r}_any"] for x in sel], s=10,
                              facecolors=mfc or EPS_RAMP[j], edgecolors=EPS_RAMP[j], lw=0.8,
                              label=lab(res, e) if typ == "post" else None)
        ax[c].set_xscale("log")
        ax[c].set_xlabel("$\\|U-V\\|_2/\\|V\\|_2$")
        ax[c].set_title(f"{REP_NAME[r]}: token change")
        ax[c].set_ylim(-0.02, 1.02)
    ax[0].set_ylabel("share of patches changed")
    ax[0].legend(fontsize=6.5, loc="upper left")
    sur = res["H2"]["surrogate"]
    xs = xaxis(res, ax[2], eps_list)
    for r in ("ariadne", "patchvq", "untrained"):
        ax[2].plot(xs, [sur[f"{e:.2f}"][f"{r}_any"]["median_ratio"] for e in eps_list],
                   "o-", color=REP_COLOR[r], ms=4, label=REP_NAME[r])
    ax[2].axhline(1, color=INK2, ls=":", lw=0.8)
    ax[2].set_ylim(0, 1.3)
    ax[2].set_ylabel("real / surrogate (median)")
    ax[2].set_title("radiation vs random-phase surrogate")
    ax[2].legend(fontsize=6.5)
    save(fig, out, "h2")


def fig_h2_maps(ex, eps_pair, out, res):
    have = [e for e in eps_pair if f"U_{e:.2f}" in ex]
    fig, ax = plt.subplots(len(have), 3, figsize=(7.2, 2.3 * len(have)), constrained_layout=True, squeeze=False)
    for r, e in enumerate(have):
        d = ex[f"U_{e:.2f}"] - ex[f"V_{e:.2f}"]
        a = float(np.abs(d).max())
        ax[r, 0].imshow(d, origin="lower", aspect="auto", cmap=DIV, vmin=-a, vmax=a)
        ax[r, 0].set_title(f"$U-V$, {lab(res, e)} (range $\\pm${a:.0e})")
        for c, (k, title) in enumerate((("morph_changed", "Ariadne morph. changed"),
                                      ("vq_changed", "PatchVQ shape changed")), 1):
            ax[r, c].imshow(ex[f"{k}_{e:.2f}"].reshape(32, 32), origin="lower", aspect="auto",
                            cmap=LinearSegmentedColormap.from_list("ch", ["#efefef", "#dc3c3d"]), vmin=0, vmax=1)
            ax[r, c].set_title(title)
        for c in range(3):
            ax[r, c].set_xticks([])
            ax[r, c].set_yticks([])
    for c in range(3):
        ax[-1, c].set_xlabel("$t$ (window)")
    for r in range(len(have)):
        ax[r, 0].set_ylabel("$x$")
    save(fig, out, "h2_maps")


def fig_h3(res, out):
    P = res["H3"]["probes"]
    feats = ["oracle", "ariadne_pooled", "ariadne_hist", "untrained_pooled", "untrained_hist", "patchvq_pooled",
             "patchvq_hist", "raw_pooled", "raw_linear"]
    targets = res.get("targets", ["T1", "T2", "T3", "T4", "lax_N", "lax_kmax", "lax_ksum"])
    nice = {"T1": "$T_1$", "T2": "$T_2$", "T3": "$T_3$", "T4": "$T_4$", "lax_N": "$N$", "lax_kmax": "$\\kappa_{\\max}$",
            "lax_ksum": "$\\sum\\kappa$", "E": "$E$", "P": "$P$", "Q3p": "$Q_3^+$", "Q3m": "$Q_3^-$",
            "n_kinks": "kinks"}
    tlab = [nice.get(t, t) for t in targets]
    Z = np.array([[P[f"{f}:{t}"]["r2_all"] for t in targets] for f in feats])
    fig, ax = plt.subplots(figsize=(6.4, 3.4), constrained_layout=True)
    im = ax.imshow(np.clip(Z, 0, 1), cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            ax.text(j, i, f"{Z[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if Z[i, j] > 0.6 else INK)
    ax.set_xticks(range(len(targets)), tlab)
    ax.set_yticks(range(len(feats)), [f.replace("_", " ") for f in feats])
    fig.colorbar(im, ax=ax, label="held-out $R^2$ (clipped at 0)")
    save(fig, out, "h3_probes")


def fig_spectra(res, out):
    eps_list = res["eps"]
    feats = ["oracle", "ariadne_pooled", "patchvq_pooled", "raw_pooled"]
    fig, ax = plt.subplots(1, 5, figsize=(7.6, 2.4), constrained_layout=True, sharey=True)
    for c, f in enumerate(feats):
        for j, e in enumerate(eps_list):
            S = res["H3"]["spectra"][f"{f}:{e:.2f}"]
            lam = np.maximum(S["lam_test"], 1e-8)
            ax[c].plot(np.arange(1, len(lam) + 1), lam, "o-", color=EPS_RAMP[j], ms=3, lw=1.2,
                       label=lab(res, e))
        ax[c].set_yscale("log")
        ax[c].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax[c].set_title(REP_NAME[f.split("_")[0]])
        ax[c].set_xlabel("direction $j$")
    ax[0].set_ylabel("held-out $\\lambda_j$")
    ax[0].legend(fontsize=6, loc="lower right")
    j = res.get("key_direction", 3)
    x = xaxis(res, ax[4], eps_list)
    for f in feats:
        S = [res["H3"]["spectra"][f"{f}:{e:.2f}"] for e in eps_list]
        y = np.array([max(s["lam_test"][j], 1e-8) for s in S])
        lo = np.array([max(s["lam_test_lo"][j], 1e-8) for s in S])
        hi = np.array([max(s["lam_test_hi"][j], 1e-8) for s in S])
        ax[4].plot(x, y, "o-", color=REP_COLOR[f.split("_")[0]], ms=3, label=REP_NAME[f.split("_")[0]])
        ax[4].fill_between(x, lo, hi, color=REP_COLOR[f.split("_")[0]], alpha=0.15, lw=0)
    ax[4].set_title(f"$\\lambda_{j + 1}$ (first non-shared)")
    ax[4].legend(fontsize=6)
    ax[0].set_ylim(1e-8, 2)
    save(fig, out, "h3_spectra")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True)
    ap.add_argument("--root", default=".cache/ariadne_cpu/integrability")
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = json.loads((Path(a.results) / "results.json").read_text())
    prefix = "" if res.get("system", "kdv") == "kdv" else f"{res['system']}_"
    man = json.loads((root / f"manifest_{prefix}{a.split}.json").read_text())
    ex = dict(np.load(Path(a.results) / "h2_examples.npz"))
    eps_pair = (res["eps"][0], res["eps"][-1])
    fig_worldlines(root, man, a.split, eps_pair, out, res)
    fig_h1(res, out)
    fig_h2(res, out)
    fig_h2_maps(ex, eps_pair, out, res)
    fig_h3(res, out)
    fig_spectra(res, out)
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
