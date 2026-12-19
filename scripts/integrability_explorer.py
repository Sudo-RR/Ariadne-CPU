#!/usr/bin/env python
"""Self-contained HTML explorer of the integrability probes (Plotly, inlined; light mode).

    python scripts/integrability_explorer.py --split pilot --results benchmarks/results/integrability/pilot \
        --out benchmarks/results/integrability/pilot/explorer.html

Sections: token worldlines (field + per-patch morphology codes, KdV vs the most non-integrable control), an animated
collision with the token strip, H1 soliton words, H2 elastic scattering, H3 charges / Lax data / conservation spectra.
Every number is read from results.json and the stored fields / tokens of the same split.
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

from ariadne_cpu.integrable import probe_store
from ariadne_cpu.integrable import probe_data as pd

INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
REP_COLOR = {"ariadne": "#257de0", "patchvq": "#f47230", "raw": "#00b894", "untrained": "#6a4ce2", "oracle": INK}
REP_NAME = {"ariadne": "Ariadne (official)", "untrained": "Ariadne, untrained", "patchvq": "PatchVQ (k-means)",
            "raw": "raw patches", "oracle": "physical densities (oracle)"}
EPS_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]          # ordinal: eps ascending
SEQ = [[0, "#f4f8fe"], [0.25, "#9dc8f7"], [0.5, "#338ced"], [0.75, "#1757ac"], [1, "#0e3d7e"]]
DIV = [[0, "#1757ac"], [0.5, "#efefef"], [1, "#dc3c3d"]]


CTX = dict(system="kdv", labels={}, sysarg=None, tname="kappa", keydir=3)


def LAB(e):
    return CTX["labels"].get(float(e), f"eps = {e:g}")


def KDV():
    return CTX["system"] == "kdv"


def eps_x(values):
    """x values and axis settings for eps-dependent summaries."""
    if KDV():
        return [max(e, 0.01) for e in values], dict(type="log", title_text="eps (0 plotted at 0.01)")
    return [LAB(e) for e in values], dict(type="category", title_text="theory")


def layout(fig, title, h=420):
    fig.update_layout(title=dict(text=title, font=dict(size=15, color=INK), x=0, xanchor="left"), height=h,
                      paper_bgcolor=SURF, plot_bgcolor=SURF, font=dict(family="Inter, Segoe UI, sans-serif",
                                                                        size=12, color=INK2),
                      margin=dict(l=60, r=30, t=60, b=50), hoverlabel=dict(bgcolor=SURF, font_color=INK),
                      legend=dict(orientation="h", y=-0.18, x=0))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


def code_hue(codes):
    """Stable hashed hue in [0, 1) per code id (identity among 8,192 codes; exact id on hover)."""
    c = np.asarray(codes, np.uint64)
    return ((c * np.uint64(2654435761)) % np.uint64(4096)).astype(np.float64) / 4096.0


def load_pair(root, man, split, i, eps):
    f = probe_store.load_field(root, split, "pair", i, eps, CTX["sysarg"])
    tok = probe_store.load_tokens(man["tokenizers"]["official"]["dir"], split, "pair", i, eps)
    return f, tok


def morph_map(tok):
    """(n_w, 1024) morph ids -> (32 x, 32 n_w t) map in x-t layout."""
    return np.concatenate([m.reshape(32, 32) for m in tok["morph"]], axis=1)


def fig_worldlines(root, man, split, eps_pair):
    fig = make_subplots(rows=2, cols=2, shared_xaxes=True, shared_yaxes=True, horizontal_spacing=0.06,
                        vertical_spacing=0.1, subplot_titles=[("u(x, t), " if KDV() else "chi(x, t), ") + LAB(e) for e in eps_pair]
                        + ["Ariadne morphology code per patch, " + LAB(e) for e in eps_pair])
    for c, e in enumerate(eps_pair, 1):
        f, tok = load_pair(root, man, split, 0, e)
        u = f["u"][:, ::2]
        t = (np.arange(f["u"].shape[1]) + 0.5)[::2] * pd.DT_ROW
        x = np.linspace(-pd.L / 2, pd.L / 2, 129)[:-1] + pd.L / 256
        zlo, zhi = (-0.1, 2.9) if KDV() else (-1.2, 1.2)
        fig.add_trace(go.Heatmap(z=u, x=t, y=x, colorscale=SEQ, zmin=zlo, zmax=zhi, showscale=(c == 2),
                                 colorbar=dict(title="u", len=0.42, y=0.79, x=1.01),
                                 hovertemplate="t %{x:.2f}<br>x %{y:.2f}<br>u %{z:.4f}<extra></extra>"),
                      row=1, col=c)
        M = morph_map(tok)
        tp = (np.arange(M.shape[1]) * 4 + 2) * pd.DT_ROW
        fig.add_trace(go.Heatmap(z=code_hue(M), x=tp, y=pd.window_centre_x(), customdata=M, colorscale="Phase",
                                 showscale=False, zmin=0, zmax=1,
                                 hovertemplate="t %{x:.2f}<br>x %{y:.2f}<br>code %{customdata}<extra></extra>"),
                      row=2, col=c)
        for k in range(1, f["u"].shape[1] // pd.W):
            for r in (1, 2):
                fig.add_vline(x=k * pd.W * pd.DT_ROW, line=dict(color="#9c9c9c", width=1), row=r, col=c)
    fig.update_xaxes(title_text="t", row=2)
    fig.update_yaxes(title_text="x", col=1)
    return layout(fig, "Token worldlines: an overtaking pair under KdV (left) and the strongest non-integrable "
                       "control (right)", h=640)


def fig_animation(root, man, split, eps_pair, step=8):
    frames_data = []
    fs = [load_pair(root, man, split, 0, e) for e in eps_pair]
    x = np.linspace(-pd.L / 2, pd.L / 2, 129)[:-1] + pd.L / 256
    n_rows = fs[0][0]["u"].shape[1]
    rows = list(range(0, n_rows, step))
    fig = make_subplots(rows=2, cols=2, row_heights=[0.8, 0.2], vertical_spacing=0.08, shared_xaxes=True,
                        subplot_titles=[LAB(e) for e in eps_pair] + ["tokens at this time", "tokens at this time"])

    def traces(r):
        out = []
        for c, (f, tok) in enumerate(fs):
            u = f["u"][:, r].astype(np.float64)
            ax_l = dict(xaxis="x" if c == 0 else "x2", yaxis="y" if c == 0 else "y2")
            ax_h = dict(xaxis="x3" if c == 0 else "x4", yaxis="y3" if c == 0 else "y4")
            out.append(go.Scatter(x=x, y=u, mode="lines", line=dict(color=REP_COLOR["ariadne"], width=2),
                                  name="u", showlegend=(c == 0), **ax_l))
            rad = np.minimum(u, 0) * 100 if KDV() else np.full_like(u, np.nan)
            out.append(go.Scatter(x=x, y=rad, mode="lines", **ax_l,
                                  line=dict(color="#dc3c3d", width=1.5), name="negative part x 100 (radiation)",
                                  showlegend=(c == 0)))
            k, col = r // pd.W, (r % pd.W) // 4
            m = tok["morph"][k].reshape(32, 32)[:, col]
            out.append(go.Scatter(x=pd.window_centre_x(), y=np.zeros(32), mode="markers", customdata=m, **ax_h,
                                  marker=dict(symbol="square", size=15, color=code_hue(m), colorscale="Phase",
                                              cmin=0, cmax=1, line=dict(width=0)), showlegend=False,
                                  hovertemplate="x %{x:.2f}<br>code %{customdata}<extra></extra>"))
        return out
    for tr in traces(0):
        fig.add_trace(tr)
    for r in rows:
        frames_data.append(go.Frame(data=traces(r), name=f"{r}", traces=list(range(6))))
    fig.frames = frames_data
    steps = [dict(method="animate", label=f"{(r + 0.5) * pd.DT_ROW:.1f}",
                  args=[[f"{r}"], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                       transition=dict(duration=0))]) for r in rows]
    fig.update_layout(updatemenus=[dict(type="buttons", x=0, y=-0.16, xanchor="left", yanchor="top",
                                        direction="right", showactive=False,
                                        buttons=[dict(label="play", method="animate",
                                                      args=[None, dict(frame=dict(duration=60, redraw=True),
                                                                       fromcurrent=True)]),
                                                 dict(label="pause", method="animate",
                                                      args=[[None], dict(mode="immediate",
                                                                         frame=dict(duration=0))])])],
                      sliders=[dict(steps=steps, x=0.16, len=0.84, y=-0.1, currentvalue=dict(prefix="t = "))])
    fig.update_yaxes(range=[-1.2, 3.0] if KDV() else [-1.9, 1.9], row=1)
    fig.update_yaxes(showticklabels=False, range=[-1, 1], showgrid=False, row=2)
    fig.update_xaxes(title_text="x", row=2)
    fig = layout(fig, "Collision movie: the field and its Ariadne token strip (red: negative part x 100, the "
                      "radiation shed by non-integrable collisions)", h=620)
    fig.update_layout(margin=dict(b=130), legend=dict(y=1.08, x=0.6))
    return fig


def fig_h1(res):
    h = res["H1"][f"{res['eps'][0]:.2f}"]
    fig = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45], horizontal_spacing=0.12,
                        subplot_titles=[f"{CTX['tname']} from ONE core patch: held-out R^2",
                                        f"shared vocabulary of two solitons (Jaccard) vs their {CTX['tname']} difference"])
    metrics = [("morph", "morphology code"), ("amp", "amplitude code"), ("joint", "both codes"), ("knn", "vector (kNN)")]
    for rep in ("ariadne", "untrained", "patchvq", "raw"):
        ys = [h.get(f"{rep}_{m}_r2" if m != "knn" else f"{rep}_knn_r2") for m, _ in metrics]
        fig.add_trace(go.Bar(x=[lab for _, lab in metrics], y=[np.nan if v is None else v for v in ys],
                             name=REP_NAME[rep], marker_color=REP_COLOR[rep],
                             hovertemplate="%{x}: R^2 %{y:.3f}<extra>" + REP_NAME[rep] + "</extra>"), row=1, col=1)
    for rep in ("ariadne", "untrained", "patchvq"):
        jd = h[f"{rep}_jaccard_vs_dkappa"]
        fig.add_trace(go.Scatter(x=list(jd), y=list(jd.values()), mode="lines+markers", name=REP_NAME[rep],
                                 line=dict(color=REP_COLOR[rep], width=2), marker=dict(size=8), showlegend=False),
                      row=1, col=2)
        fig.add_trace(go.Scatter(x=["same soliton, other window"], y=[h[f"{rep}_jaccard_same_soliton_w0_w2"]],
                                 mode="markers", marker=dict(size=11, symbol="diamond", color=REP_COLOR[rep]),
                                 showlegend=False, name=REP_NAME[rep]), row=1, col=2)
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[-0.1, 1], row=1, col=1)
    fig.update_xaxes(title_text=f"|delta {CTX['tname']}|", row=1, col=2)
    return layout(fig, "H1 - solitons as words (KdV, single solitary waves)", h=440)


def fig_h2(res, ex):
    rows = res["H2"]["rows"]
    eps_list = res["eps"]
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.08,
                        subplot_titles=["Ariadne: share of patches whose token changes",
                                        "PatchVQ: share of patches whose token changes",
                                        "real radiation vs same-spectrum random phases"])
    for c, rep in ((1, "ariadne"), (2, "patchvq")):
        for j, e in enumerate(eps_list):
            for typ, sym in (("pre", "circle-open"), ("post", "circle")):
                sel = [r for r in rows if r["eps"] == e and ((r["n_coll"] == 0) == (typ == "pre"))]
                fig.add_trace(go.Scatter(x=[r["d_phys"] for r in sel], y=[r[f"{rep}_any"] for r in sel],
                                         mode="markers", marker=dict(size=8, color=EPS_RAMP[j], symbol=sym),
                                         name=f"{LAB(e)} ({typ})", showlegend=(c == 1),
                                         hovertemplate="d_phys %{x:.2e}<br>token change %{y:.3f}<extra></extra>"),
                              row=1, col=c)
        fig.update_xaxes(type="log", title_text="physical difference from the ideal-elastic twin (rel. L2)",
                         row=1, col=c)
    sur = res["H2"]["surrogate"]
    for s, lab, color in (("ariadne_any", REP_NAME["ariadne"], REP_COLOR["ariadne"]),
                          ("patchvq_any", REP_NAME["patchvq"], REP_COLOR["patchvq"]),
                          ("untrained_any", REP_NAME["untrained"], REP_COLOR["untrained"])):
        ys = [sur[f"{e:.2f}"][s]["median_ratio"] for e in eps_list]
        fig.add_trace(go.Scatter(x=eps_x(eps_list)[0], y=ys, mode="lines+markers", name=lab,
                                 line=dict(color=color, width=2), marker=dict(size=8), showlegend=False),
                      row=1, col=3)
    fig.add_hline(y=1, line=dict(color=INK2, dash="dot", width=1), row=1, col=3)
    fig.update_yaxes(range=[0, 1.3], title_text="token change: real / surrogate (median)", row=1, col=3)
    fig.update_xaxes(**eps_x(eps_list)[1], row=1, col=3)
    fig.update_yaxes(title_text="token change", col=1)
    return layout(fig, "H2 - elastic scattering in token space", h=470)


def fig_h2_maps(ex, eps_pair):
    have = [e for e in eps_pair if f"U_{e:.2f}" in ex]
    if not have:
        return None
    fig = make_subplots(rows=len(have), cols=3, horizontal_spacing=0.06, vertical_spacing=0.12,
                        subplot_titles=sum([[f"field - ideal-elastic twin, {LAB(e)}", f"Ariadne morph changed, {LAB(e)}",
                                             f"PatchVQ shape changed, {LAB(e)}"] for e in have], []))
    for r, e in enumerate(have, 1):
        d = ex[f"U_{e:.2f}"] - ex[f"V_{e:.2f}"]
        a = float(np.abs(d).max()) or 1.0
        fig.add_trace(go.Heatmap(z=d, colorscale=DIV, zmin=-a, zmax=a, showscale=False,
                                 hovertemplate="u - twin %{z:.2e}<extra></extra>"), row=r, col=1)
        fig.layout.annotations[3 * (r - 1)].text += f" (colour range +/- {a:.1e})"
        for c, key in ((2, "morph_changed"), (3, "vq_changed")):
            fig.add_trace(go.Heatmap(z=ex[f"{key}_{e:.2f}"].reshape(32, 32).astype(float),
                                     colorscale=[[0, "#efefef"], [1, "#dc3c3d"]], zmin=0, zmax=1, showscale=False),
                          row=r, col=c)
    fig.update_xaxes(title_text="t (rows / patches)")
    fig.update_yaxes(title_text="x")
    return layout(fig, "Where the tokens see the radiation: one post-collision window", h=330 * len(have))


def fig_h3(res):
    P = res["H3"]["probes"]
    feats = ["oracle", "ariadne_pooled", "ariadne_hist", "untrained_pooled", "untrained_hist", "patchvq_pooled",
             "patchvq_hist", "raw_pooled", "raw_linear"]
    targets = res.get("targets", ["T1", "T2", "T3", "T4", "lax_N", "lax_kmax", "lax_ksum"])
    Z = np.array([[P[f"{f}:{t}"]["r2_all"] for t in targets] for f in feats])
    fig = go.Figure(go.Heatmap(z=np.clip(Z, -1, 1), x=targets, y=feats, colorscale=SEQ, zmin=0, zmax=1,
                               text=np.round(Z, 3), texttemplate="%{text}", colorbar=dict(title="R^2"),
                               hovertemplate="%{y} -> %{x}: R^2 %{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return layout(fig, "H3a - linear (additive) probes of KdV charges and Lax data, held-out trajectories", h=440)


def fig_spectra(res):
    eps_list = res["eps"]
    feats = ["oracle", "ariadne_pooled", "patchvq_pooled", "raw_pooled"]
    fig = make_subplots(rows=1, cols=len(feats) + 1, horizontal_spacing=0.05,
                        subplot_titles=[REP_NAME[f.split("_")[0]] for f in feats]
                        + [f"direction {CTX['keydir'] + 1} (first non-shared)"])
    for c, f in enumerate(feats, 1):
        for j, e in enumerate(eps_list):
            lam = res["H3"]["spectra"][f"{f}:{e:.2f}"]["lam_test"]
            fig.add_trace(go.Scatter(x=np.arange(1, len(lam) + 1), y=np.maximum(lam, 1e-7), mode="lines+markers",
                                     line=dict(color=EPS_RAMP[j], width=2), marker=dict(size=6),
                                     name=LAB(e), showlegend=(c == 1)), row=1, col=c)
        fig.update_yaxes(type="log", range=[-7, 0.3], row=1, col=c)
        fig.update_xaxes(title_text="direction j", row=1, col=c)
    for f in feats:
        ys = [max(res["H3"]["spectra"][f"{f}:{e:.2f}"]["lam_test"][CTX["keydir"]], 1e-7) for e in eps_list]
        fig.add_trace(go.Scatter(x=eps_x(eps_list)[0], y=ys, mode="lines+markers",
                                 line=dict(color=REP_COLOR[f.split("_")[0]], width=2), marker=dict(size=8),
                                 name=REP_NAME[f.split("_")[0]]), row=1, col=len(feats) + 1)
    fig.update_xaxes(**eps_x(eps_list)[1], col=len(feats) + 1)
    fig.update_yaxes(type="log", range=[-7, 0.3], col=len(feats) + 1)
    fig.update_yaxes(title_text="held-out lambda (within / total variance)", col=1)
    return layout(fig, "H3b - conservation spectra: how many linear functionals of the features are conserved?", h=460)


INTRO = dict(
    kdv="KdV (eps = 0, integrable) against the KdV-BBM family u_t + 6uu_x + (1-eps)u_xxx - eps u_xxt = 0 (eps &gt; 0, "
        "not integrable), tokenised as 128 x 128 x-t windows by the official Ariadne checkpoint and by three "
        "physics-agnostic controls.",
    kg="sine-Gordon (integrable) against phi^4 (not integrable), phi_tt - phi_xx + V'(phi) = 0. The tokenised "
       "observable is chi = -cos(phi/2) for sine-Gordon and chi = phi for phi^4, under which both theories' kinks are "
       "exactly tanh(gamma (x - vt)): only the dynamics differ. 128 x 128 x-t windows, official Ariadne checkpoint and "
       "three physics-agnostic controls.")


CSS = """body{font-family:Inter,Segoe UI,sans-serif;color:#191919;background:#f9f9f9;margin:0}
main{max-width:1280px;margin:0 auto;padding:24px}section{background:#fff;border-radius:8px;padding:12px 16px;
margin:16px 0}h1{font-size:24px}h2{font-size:18px;margin:6px 0}p{color:#333;line-height:1.5;max-width:980px}
table{border-collapse:collapse;font-size:13px}td,th{padding:4px 10px;border-bottom:1px solid #e6e6e6;text-align:right}
th:first-child,td:first-child{text-align:left}.note{color:#666;font-size:13px}"""


def summary_table(res):
    eps_list = res["eps"]
    h1 = res["H1"][f"{eps_list[0]:.2f}"]
    rows = [(f"H1: {CTX['tname']} from one patch, best code probe (R^2)",
             *[f"{max(h1.get(f'{r}_{m}_r2', float('nan')) for m in ('morph', 'amp', 'joint')):.3f}"
               for r in ("ariadne", "untrained", "patchvq")], "-"),
            (f"H1: {CTX['tname']} from one patch vector, kNN (R^2)", *[f"{h1[f'{r}_knn_r2']:.3f}"
                                                           for r in ("ariadne", "untrained", "patchvq", "raw")])]
    e_max = eps_list[-1]
    a = res["H2"]["auc"][f"{e_max:.2f}_post"]
    rows.append((f"H2: AUC {LAB(eps_list[0])} vs {LAB(e_max)} after collisions (field itself: {a['d_phys']:.2f})",
                 f"{a['ariadne_any']:.2f}", f"{a['untrained_any']:.2f}", f"{a['patchvq_any']:.2f}",
                 f"{a['raw_vec']:.2f}"))
    P = res["H3"]["probes"]
    key_t = "T4" if KDV() else "Q3p"
    rows.append((f"H3: hidden charge {key_t} from pooled features (R^2)",
                 *[f"{P[f'{r}_pooled:{key_t}']['r2_all']:.3f}" for r in ("ariadne", "untrained", "patchvq", "raw")]))
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    head = "<tr><th>measure</th>" + "".join(f"<th>{REP_NAME[r]}</th>" for r in ("ariadne", "untrained", "patchvq",
                                                                               "raw")) + "</tr>"
    return f"<table>{head}{body}</table>"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True)
    ap.add_argument("--root", default=".cache/ariadne_cpu/integrability")
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    res = json.loads((Path(a.results) / "results.json").read_text())
    CTX.update(system=res.get("system", "kdv"), sysarg=None if res.get("system", "kdv") == "kdv" else res["system"],
               labels={float(e): lab for e, lab in zip(res["eps"], res.get("eps_labels", []), strict=False)},
               tname=res.get("target_name", "kappa"), keydir=res.get("key_direction", 3))
    prefix = "" if KDV() else f"{CTX['system']}_"
    man = json.loads((root / f"manifest_{prefix}{a.split}.json").read_text())
    ex = dict(np.load(Path(a.results) / "h2_examples.npz"))
    eps_pair = (res["eps"][0], res["eps"][-1])
    figs = [("Token worldlines", fig_worldlines(root, man, a.split, eps_pair),
             "Top: the field. Bottom: each 4x4 patch coloured by its Ariadne morphology code (colour = hashed code "
             "id, so equal colours mean equal codes; hover for the id). Grey lines: window boundaries (each 6.4 "
             "time units is one Ariadne field)."),
            ("Collision movie", fig_animation(root, man, a.split, eps_pair), ""),
            ("H1", fig_h1(res), ""), ("H2", fig_h2(res, ex), ""), ("H2 maps", fig_h2_maps(ex, eps_pair), ""),
            ("H3a", fig_h3(res), ""), ("H3b", fig_spectra(res), "")]
    parts = []
    for i, (_name, fig, note) in enumerate(figs):
        if fig is None:
            continue
        div = fig.to_html(full_html=False, include_plotlyjs=False, div_id=f"fig{i}",
                          config=dict(displaylogo=False, responsive=True))
        parts.append(f"<section>{div}<p class='note'>{html.escape(note)}</p></section>")
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Ariadne and integrability - probe explorer ({html.escape(a.split)})</title>
<script>{get_plotlyjs()}</script><style>{CSS}</style></head><body><main>
<h1>Does Ariadne's token space encode integrable structure?</h1>
<p>{INTRO[CTX["system"]]} Split: <b>{html.escape(a.split)}</b> ({html.escape(json.dumps(res['counts']))} trajectories per eps).
Light mode only. Tokens and figures derive from CC BY-NC 4.0 weights (non-commercial use).</p>
<section><h2>Headline numbers</h2>{summary_table(res)}</section>
{''.join(parts)}
</main></body></html>"""
    Path(a.out).write_text(page, encoding="utf-8")
    print(f"wrote {a.out} ({len(page) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
