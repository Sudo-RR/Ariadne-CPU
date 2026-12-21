#!/usr/bin/env python
"""Self-contained HTML spectral explorer for the KdV spectral-curve study (docs/curve_hypothesis.md, Section 8).

    python scripts/spectral_explorer.py --root <cache root> --results benchmarks/results/spectral/eval \
        --out benchmarks/results/spectral/eval/explorer.html

With --system kg the same pages are built for sine-Gordon vs phi^4 (SC4): q against the index of the zeta grid
and eigenvalue worldlines (Im zeta); the real section and the patch assembly are KdV-only (Delta is complex there).

<cache root> has the layout of `.cache/ariadne_cpu` (integrability/ and spectral/<physics key>/curves/), e.g. one or
more downloaded shard artifacts of the spectral-study workflow. Example trajectories are the first pair and single
indices present at both eps = 0 and the largest eps. Sections: q(lambda) animated over t (truth and the decoded
representations, L1; L2 compositions where l2_q.npz has them), spectral worldlines, the real section of Gamma, and the
patch-by-patch assembly of M(lambda) (truth and the decoded Ariadne field of one row, decoded here from the stored
tokens). Every curve number is read from the stored curves; only the dense-lambda plots recompute Delta.
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import integrability_explorer as ie
import numpy as np
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

from ariadne_cpu.integrable import probe_store
from ariadne_cpu.integrable import sg_probe as SG
from ariadne_cpu.integrable import spectral_probe as S
from ariadne_cpu.physics import spectral as sp

CHECKPOINT = "upstream/ariadne/weights/ariadne_final.pt"
L1_REPS = ("truth", "ariadne", "patchvq", "untrained")
COLOR = dict(ie.REP_COLOR, truth=ie.INK, specvq="#d4a20b")
NAME = dict(ie.REP_NAME, truth="truth (solver grid)", specvq="option B (spectral codebook)")
CFG = dict(kdv=dict(x=S.LAM, xlab="λ", lo="KdV (eps = 0)", hi="KdV-BBM (eps = {e:g})", man="manifest_{s}.json"),
           kg=dict(x=np.arange(SG.Z.size), xlab="index of ζ (0-23 kinks iℝ, 24-31 breather arc, 32-63 continuum ℝ)",
                   lo="sine-Gordon", hi="φ⁴", man="manifest_kg_{s}.json"))
SYS = CFG["kdv"]


def curves(root, man, split, fam, i, e):
    p = Path(root) / "spectral" / man["physics_key"] / "curves" / split / probe_store.name(fam, i, e)
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def times(n_windows):
    return (S.window_rows_abs(n_windows) + 0.5) * 0.05


def pick(root, man, split, fam, e_hi):
    have = {p.name for p in (Path(root) / "spectral" / man["physics_key"] / "curves" / split).glob("*.npz")}
    for i in range(man["counts"][fam]):
        if {probe_store.name(fam, i, 0.0), probe_store.name(fam, i, e_hi)} <= have:
            return i
    raise SystemExit(f"no {fam} index present at both eps = 0 and {e_hi} under {root}")


def fig_q_movie(C, l2, labels, step=4):
    """Re q (Lyapunov exponent) and Im q L / pi against lambda, one frame per `step` probed rows."""
    lam = SYS["x"]
    n = C[0]["truth_q"].reshape(-1, lam.size).shape[0]
    fig = make_subplots(rows=2, cols=2, shared_xaxes=True, vertical_spacing=0.08, horizontal_spacing=0.06,
                        subplot_titles=[f"{labels[0]}: Re q", f"{labels[1]}: Re q",
                                        f"{labels[0]}: Im q L / π", f"{labels[1]}: Im q L / π"])
    series = []                                                          # (col, rep, dash, q (n, n_lam))
    for c, (cv, lq) in enumerate(zip(C, l2, strict=True)):
        for rep in L1_REPS:
            series.append((c, rep, "solid", cv[f"{rep}_q"].reshape(n, -1)))
        for rep, q in lq.items():
            series.append((c, f"{rep} (L2)", "dot", q.reshape(n, -1)))

    def traces(k):
        out = []
        for c, rep, dash, q in series:
            base = rep.split(" ")[0]
            for r, y in ((1, q[k].real), (2, q[k].imag * S.L / np.pi)):
                out.append(go.Scatter(x=lam, y=y, mode="lines", line=dict(color=COLOR[base], dash=dash, width=1.6),
                                      name=NAME[base] + (" L2" if dash == "dot" else ""), legendgroup=rep,
                                      showlegend=(c == 0 and r == 1)))
        return out

    pos = [(r, c + 1) for c, *_ in series for r in (1, 2)]
    for tr, (r, c) in zip(traces(0), pos, strict=True):
        fig.add_trace(tr, row=r, col=c)
    t = times(n // len(S.ROWS))
    ks = list(range(0, n, step))
    fig.frames = [go.Frame(data=traces(k), name=str(k)) for k in ks]
    fig.update_layout(sliders=[dict(active=0, y=-0.12, currentvalue=dict(prefix="t = "), steps=[
        dict(label=f"{t[k]:.2f}", method="animate", args=[[str(k)], dict(mode="immediate", frame=dict(duration=0))])
        for k in ks])], updatemenus=[dict(type="buttons", x=0, y=1.12, buttons=[
            dict(label="play", method="animate", args=[None, dict(frame=dict(duration=80), fromcurrent=True)])])])
    fig.update_xaxes(title_text=SYS["xlab"], row=2)
    return ie.layout(fig, f"q over time: {labels[0]} (left, isospectral) vs {labels[1]} (right)", h=720)


def fig_worldlines_sg(C, labels):
    """Eigenvalues zeta with Im zeta > IM_MIN (kinks, breathers) on the first row of each probed block."""
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, subplot_titles=labels, horizontal_spacing=0.05)
    for c, cv in enumerate(C):
        z = cv["truth_eigs"]
        t = times(z.shape[0]).reshape(z.shape[0], len(S.ROWS))[:, ::SG.EIG_EVERY].reshape(-1)
        for rep in L1_REPS:
            z = cv[f"{rep}_eigs"].reshape(t.size, -1)
            tt = np.repeat(t, z.shape[1])
            fig.add_trace(go.Scatter(x=tt, y=z.imag.ravel(), mode="markers", marker=dict(size=4, color=COLOR[rep]),
                                     customdata=z.real.ravel(), hovertemplate="t %{x:.2f}, Im ζ %{y:.4f}, "
                                     "Re ζ %{customdata:.4f}", name=NAME[rep], legendgroup=rep, showlegend=(c == 0)),
                          row=1, col=c + 1)
        fig.update_xaxes(title_text="t", row=1, col=c + 1)
    fig.update_yaxes(title_text="Im ζ (bound eigenvalues)", row=1, col=1)
    return ie.layout(fig, "Spectral worldlines: discrete eigenvalues of the sine-Gordon Lax operator", h=460)


def fig_worldlines(C, labels):
    if SYS is CFG["kg"]:
        return fig_worldlines_sg(C, labels)
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, subplot_titles=labels, horizontal_spacing=0.05)
    for c, cv in enumerate(C):
        n = cv["truth_kappas"].reshape(-1, S.K_MAX).shape[0]
        t = times(n // len(S.ROWS))
        for rep in L1_REPS:
            k = cv[f"{rep}_kappas"].reshape(n, -1)
            for j in range(k.shape[1]):
                fig.add_trace(go.Scatter(x=t, y=-k[:, j] ** 2, mode="markers", marker=dict(size=3, color=COLOR[rep]),
                                         name=NAME[rep], legendgroup=rep, showlegend=(c == 0 and j == 0)),
                              row=1, col=c + 1)
        fig.update_xaxes(title_text="t", row=1, col=c + 1)
    fig.update_yaxes(title_text="bound state λ = −κ²", row=1, col=1)
    return ie.layout(fig, "Spectral worldlines: bound states of L = −∂² − u along the probed rows", h=460)


def section(u_row, lam):
    """Real section of Gamma: mu^2 = Delta^2 - 4 is real where |Delta| >= 2; returned as asinh(mu / 2)."""
    d = sp.discriminant(u_row[None], S.L, lam)[0]
    m = np.sqrt(np.maximum(d * d - 4.0, 0.0))
    m[np.abs(d) < 2] = np.nan
    return np.arcsinh(m / 2)


def fig_section(rows, labels):
    lam = np.linspace(-1.8, 4.0, 1500)
    fig = make_subplots(rows=1, cols=len(rows), shared_yaxes=True, subplot_titles=labels, horizontal_spacing=0.05)
    for c, row in enumerate(rows):
        for rep, u in row.items():
            y = section(u, lam)
            for s in (1, -1):
                fig.add_trace(go.Scatter(x=lam, y=s * y, mode="lines", line=dict(color=COLOR[rep], width=1.4),
                                         name=NAME[rep], legendgroup=rep, showlegend=(c == 0 and s == 1)),
                              row=1, col=c + 1)
        fig.update_xaxes(title_text="λ", row=1, col=c + 1)
    fig.update_yaxes(title_text="asinh(μ / 2)", row=1, col=1)
    return ie.layout(fig, "Real section of Γ = {μ² = Δ(λ)² − 4} for one row (ovals over gaps; bound states far left)",
                     h=440)


def fig_assembly(row, lam_pts):
    """|u| per patch, the per-patch interaction-picture residual |R_p| and log10 |M_k| of the partial products."""
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        subplot_titles=["field row u(x) (patch boundaries every 1.25)",
                                        "per-patch residual ‖F⁻¹T_p − I‖ at the first λ",
                                        "log10 ‖T_k ⋯ T_1‖ (partial monodromy)"])
    x = (np.arange(128) + 0.5) * S.L / 128 - S.L / 2
    xp = -S.L / 2 + S.H_PATCH * (np.arange(32) + 1)
    for rep, u in row.items():
        fig.add_trace(go.Scatter(x=x, y=u, mode="lines", line=dict(color=COLOR[rep]), name=NAME[rep],
                                 legendgroup=rep), row=1, col=1)
        R = S.patch_residuals(u[None], lam=lam_pts)[0]                   # (32, n_lam, 2, 2)
        fig.add_trace(go.Bar(x=xp - S.H_PATCH / 2, y=np.linalg.norm(R[:, 0], axis=(-2, -1)), marker_color=COLOR[rep],
                             name=NAME[rep], legendgroup=rep, showlegend=False), row=2, col=1)
        T = sp.patch_transfers(u[None], S.L, lam_pts)[0]
        for j, lm in enumerate(lam_pts):
            M, acc = np.eye(2), []
            for p in range(32):
                M = T[p, j] @ M
                acc.append(np.log10(np.linalg.norm(M)))
            fig.add_trace(go.Scatter(x=xp, y=acc, mode="lines+markers", marker=dict(size=4),
                                     line=dict(color=COLOR[rep], dash=["solid", "dash", "dot"][j % 3]),
                                     name=f"{NAME[rep]}, λ = {lm:g}", legendgroup=rep, showlegend=False),
                          row=3, col=1)
    fig.update_xaxes(title_text="x", row=3, col=1)
    note = ", ".join(f"{s} λ = {lm:g}" for s, lm in zip(["solid", "dashed", "dotted"], lam_pts, strict=False))
    return ie.layout(fig, f"Patch-by-patch assembly of M(λ) = T₃₂ ⋯ T₁ ({note})", h=760)


def decoded_row(root, man, split, fam, i, e, win, row):
    from ariadne_cpu.normalise import from_dict
    from ariadne_cpu.runtime import Tokenizer
    tdir = Path(root) / "integrability" / Path(man["tokenizers"]["official"]["dir"]).name
    t = probe_store.load_tokens(tdir, split, fam, i, e)
    tok = Tokenizer.from_checkpoint(CHECKPOINT, threads=1)
    norm = from_dict(man["normalisation"])
    return norm.inverse(tok.decode_normalised(t["morph"][win], t["amp"][win]))[:, row].astype(np.float64)


def verdict_table(res):
    v = res["verdicts"]
    if "SC4_1a" in v:
        rows = [("SC4 L1 bound states", v["SC4_1a"]), ("SC4 L1 gaps", v["SC4_1b"]),
                ("SC4 L2 bound region", v["SC4_2_e_q_bound"]), ("SC4 L2 continuum", v["SC4_2_e_q_cont"])]
        rows += [(w, v[w]["ariadne"]) for w in ("SC4_3s", "SC4_3d_L1", "SC4_3d_L2") if "ariadne" in v[w]]
        body = "".join(f"<tr><td style='text-align:left'>{html.escape(k)}</td><td>{'pass' if ok else 'fail'}</td>"
                       "</tr>" for k, ok in rows)
        return f"<table><tr><th style='text-align:left'>criterion</th><th>Ariadne</th></tr>{body}</table>"
    rows = [("SC1a (L1 soliton part)", v["SC1a"]), ("SC1b (L1 fine structure)", v["SC1b"]),
            ("SC2 bound region", v["SC2_e_q_bound"]), ("SC2 continuum", v["SC2_e_q_cont"])]
    for w in ("SC3s", "SC3d_L1", "SC3d_L2"):
        for e, ok in v[w].get("ariadne", {}).items():
            rows.append((f"{w} Ariadne, eps = {e}", ok))
    body = "".join(f"<tr><td style='text-align:left'>{html.escape(k)}</td><td>{'pass' if ok else 'fail'}</td></tr>"
                   for k, ok in rows)
    return f"<table><tr><th style='text-align:left'>criterion</th><th>Ariadne</th></tr>{body}</table>"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--split", default="spectral")
    ap.add_argument("--system", choices=("kdv", "kg"), default="kdv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    global SYS
    SYS = CFG[a.system]
    root, rdir = Path(a.root), Path(a.results)
    res = json.loads((rdir / "results.json").read_text())
    man = json.loads((root / "integrability" / SYS["man"].format(s=a.split)).read_text())
    e_hi = float(man["eps"][-1])
    l2q = dict(np.load(rdir / "l2_q.npz")) if (rdir / "l2_q.npz").is_file() else {}
    labels = [SYS["lo"], SYS["hi"].format(e=e_hi)]
    figs = []
    for fam in ("pair", "single"):
        i = pick(root, man, a.split, fam, e_hi)
        C = [curves(root, man, a.split, fam, i, e) for e in (0.0, e_hi)]
        l2 = [{r: l2q[f"{r}|{fam}|{i}|{e}"] for r in ("ariadne", "raw") if f"{r}|{fam}|{i}|{e}" in l2q}
              for e in (0.0, e_hi)]
        figs.append((f"{fam} {i}", fig_q_movie(C, l2, labels),
                     f"{fam} trajectory {i}. Solid: L1 (curve of the decoded field); dotted: L2 (patch-local MLP "
                     "composed exactly). Re q > 0 marks bound states and gaps; Im q L / π counts the band."))
        figs.append(("worldlines", fig_worldlines(C, labels), ""))
    if a.system == "kg":
        return write(a, res, figs, labels)
    # Real section and assembly: first probed row of the pair example (sampled field and the decoded Ariadne field).
    i = pick(root, man, a.split, "pair", e_hi)
    rows = []
    for e in (0.0, e_hi):
        f = probe_store.load_field(root / "integrability", a.split, "pair", i, e)
        rows.append(dict(truth=f["u"][:, S.ROWS[0]].astype(np.float64),
                         ariadne=decoded_row(root, man, a.split, "pair", i, e, 0, S.ROWS[0])))
    figs.append(("section", fig_section(rows, labels),
                 "truth here is the stored 128-point field (the pilot's sampled truth reproduces the solver-grid curve "
                 "to about 1e-8)."))
    kap = curves(root, man, a.split, "pair", i, 0.0)["truth_kappas"].reshape(-1, S.K_MAX)[0]
    figs.append(("assembly", fig_assembly(rows[0], [-float(kap[0]) ** 2, -float(np.nanmin(kap)) ** 2, 1.0]),
                 "KdV row. The decoded Ariadne factors are those of the decoded field (L1), not of the L2 MLP, whose "
                 "per-patch outputs are not stored."))
    write(a, res, figs, labels)


def write(a, res, figs, labels):
    parts = []
    for k, (_n, fig, note) in enumerate(figs):
        div = fig.to_html(full_html=False, include_plotlyjs=False, div_id=f"fig{k}",
                          config=dict(displaylogo=False, responsive=True))
        parts.append(f"<section>{div}<p class='note'>{html.escape(note)}</p></section>")
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Ariadne and the spectral curve - explorer ({html.escape(a.system)}, {html.escape(a.split)})</title>
<script>{get_plotlyjs()}</script><style>{ie.CSS}</style></head><body><main>
<h1>Is the classical spectral curve encoded in Ariadne's tokens?</h1>
<p>Pre-registered study (docs/curve_hypothesis.md), split <b>{html.escape(a.split)}</b>.
{html.escape(labels[0])} against {html.escape(labels[1])}. Light mode only.
Tokens and decoded fields derive from CC BY-NC 4.0 weights (non-commercial use).</p>
<section><h2>Pre-registered verdicts (Ariadne)</h2>{verdict_table(res)}</section>
{''.join(parts)}
</main></body></html>"""
    Path(a.out).write_text(page, encoding="utf-8")
    print(f"wrote {a.out} ({len(page) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
