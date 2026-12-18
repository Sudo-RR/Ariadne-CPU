"""`ariadne-cpu demo`: run the real pipeline on analytical fields and write ONE self-contained HTML page.

Every number and image on the page is produced by this run (encode -> .acpu bytes -> load -> decode on this CPU),
except the optional thread-scaling chart, which is read from a saved `ariadne-cpu benchmark` JSON and labelled with
that run's date and hardware. Requires plotly (pip install ariadne-cpu[demo]).
"""
from __future__ import annotations

import base64
import html
import json
import time
from pathlib import Path

import numpy as np

from ariadne_cpu import __version__, metrics, tokenfile
from ariadne_cpu.benchmark import cpu_name
from ariadne_cpu.fields import KDV_WINDOW, kdv_soliton, kdv_two_soliton, sinusoid
from ariadne_cpu.normalise import Identity
from ariadne_cpu.runtime import UPSTREAM_COMMIT, Tokenizer

# Reference palette (dataviz skill, light mode). Roles, not decoration.
INK, INK2, GRID, AXIS, SURFACE, PAGE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff", "#f9f9f9"
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE_SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
ORANGE_SEQ = ["#fde6d8", "#f9c3a2", "#f69a6a", "#f47230", "#d65a1c", "#a8440f", "#7a300a"]
DIVERGING = [[0.0, "#0e3d7e"], [0.25, "#6aabf1"], [0.5, "#efefef"], [0.75, "#f08a8b"], [1.0, "#9e1c1d"]]

DEMO_FIELDS = [
    dict(key="kdv_soliton", title="KdV single soliton", make=kdv_soliton, axes=("x", "t"), units="dimensionless",
         extent=(KDV_WINDOW["x"], KDV_WINDOW["t"]),
         about="u(x,t) = 2κ² sech²(κ(x − 4κ²t − x₀)), κ = 0.8, x₀ = −8: a soliton of u_t + 6uu_x + u_xxx = 0 sampled on a "
               "128×128 x–t window (x ∈ [−20, 20], t ∈ [0, 5]). Synthetic, dimensionless; t is just the second array "
               "axis of an offline space-time array (no causal modelling)."),
    dict(key="kdv_two_soliton", title="KdV two-soliton collision", make=kdv_two_soliton, axes=("x", "t"),
         units="dimensionless", extent=(KDV_WINDOW["x"], KDV_WINDOW["t"]),
         about="Hirota two-soliton solution (κ₁ = 1.0 overtakes κ₂ = 0.6) on the same window; the phase shift at the "
               "collision is part of the exact solution."),
    dict(key="sinusoid", title="Sinusoid", make=sinusoid, axes=("x", "y"), units="dimensionless", extent=((0.0, 1.0), (0.0, 1.0)),
         about="sin(2π·2x)·cos(2π·3y) on the unit square: a smooth signed field."),
]


def _med(xs):
    return float(np.median(xs))


def _hash8(ids):
    """Stable colour slot per morphology id (Knuth multiplicative hash): identical ids share a colour."""
    return ((np.asarray(ids, np.uint64) * np.uint64(2654435761)) % np.uint64(2 ** 32) % np.uint64(8)).astype(np.int64)


def _discrete(colors):
    n = len(colors)
    out = []
    for i, c in enumerate(colors):
        out += [[i / n, c], [(i + 1) / n, c]]
    return out


def _seq(colors):
    return [[i / (len(colors) - 1), c] for i, c in enumerate(colors)]


def measure_field(codec, spec, warmup=1, runs=5):
    x = spec["make"]()
    norm = Identity()
    for _ in range(warmup):
        codec.decode(codec.encode(x, norm, units=spec["units"], axes=spec["axes"]))
    te, td, tf = [], [], []
    for _ in range(runs):
        t0 = time.perf_counter()
        enc = codec.encode(x, norm, units=spec["units"], axes=spec["axes"])
        t1 = time.perf_counter()
        data = tokenfile.dumps(enc)
        loaded = tokenfile.loads(data)
        t2 = time.perf_counter()
        rec = codec.decode(loaded, dtype=np.float64)
        t3 = time.perf_counter()
        te.append(t1 - t0)
        tf.append(t2 - t1)
        td.append(t3 - t2)
    return dict(x=x, enc=loaded, data=data, rec=rec, err=metrics.errors(rec, x),
                encode_s=_med(te), decode_s=_med(td), packio_s=_med(tf), runs=runs, warmup=warmup)


def field_figure(spec, res):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    x, rec = res["x"].astype(np.float64), res["rec"]
    (x0, x1), (y0, y1) = spec["extent"]
    n = x.shape[0]
    cx = x0 + (x1 - x0) * (np.arange(n) + 0.5) / n
    cy = y0 + (y1 - y0) * (np.arange(n) + 0.5) / n
    m = n // 4
    px = x0 + (x1 - x0) * (np.arange(m) + 0.5) / m
    py = y0 + (y1 - y0) * (np.arange(m) + 0.5) / m
    morph = res["enc"].morph.reshape(m, m)                 # leaf b = bi*32 + bj -> [bi, bj]; bi along array axis 0
    amp = res["enc"].amp.reshape(m, m)
    resid = rec - x
    lo, hi = float(min(x.min(), rec.min())), float(max(x.max(), rec.max()))
    signed = lo < 0 < hi
    if signed:
        a = max(abs(lo), abs(hi))
        fkw = dict(colorscale=DIVERGING, zmin=-a, zmax=a)
    else:
        fkw = dict(colorscale=_seq(BLUE_SEQ), zmin=lo, zmax=hi)
    r = float(np.abs(resid).max()) or 1.0
    ax0, ax1 = spec["axes"]
    titles = ["original", "morphology id (colour = hash)", "amplitude level", "reconstruction (decoded from file)",
              "residual (reconstruction − original)"]
    fig = make_subplots(rows=1, cols=5, subplot_titles=titles, horizontal_spacing=0.065)
    dom = [fig.layout[f"xaxis{'' if c == 1 else c}"].domain for c in range(1, 6)]

    def cbar(col):                                      # colour bar hugging its own panel's right edge
        return dict(x=dom[col - 1][1] + 0.004, xanchor="left", len=0.82, thickness=9,
                    tickfont=dict(size=10, color=INK2), outlinewidth=0)

    hv = f"{ax0}=%{{x:.3g}}<br>{ax1}=%{{y:.3g}}<br>"
    # display: array axis 0 (first coordinate) horizontal, axis 1 vertical -> transpose for plotly's z[row=y][col=x]
    fig.add_trace(go.Heatmap(z=x.T, x=cx, y=cy, **fkw, colorbar=cbar(1),
                             hovertemplate=hv + "u=%{z:.4g}<extra>original</extra>"), 1, 1)
    fig.add_trace(go.Heatmap(z=_hash8(morph).T, x=px, y=py, customdata=morph.T, colorscale=_discrete(CATEGORICAL),
                             zmin=-0.5, zmax=7.5, showscale=False, xgap=1, ygap=1,
                             hovertemplate=hv + "morphology id %{customdata}<extra></extra>"), 1, 2)
    fig.add_trace(go.Heatmap(z=amp.T, x=px, y=py, colorscale=_seq(ORANGE_SEQ), xgap=1, ygap=1,
                             colorbar=cbar(3),
                             hovertemplate=hv + "amplitude level %{z}<extra></extra>"), 1, 3)
    fig.add_trace(go.Heatmap(z=rec.T, x=cx, y=cy, **fkw, showscale=False,
                             hovertemplate=hv + "u=%{z:.4g}<extra>reconstruction</extra>"), 1, 4)
    fig.add_trace(go.Heatmap(z=resid.T, x=cx, y=cy, colorscale=DIVERGING, zmin=-r, zmax=r,
                             colorbar=cbar(5),
                             hovertemplate=hv + "residual %{z:.3g}<extra></extra>"), 1, 5)
    for c in range(1, 6):
        fig.update_xaxes(title_text=ax0, row=1, col=c, showgrid=False, linecolor=AXIS, ticks="outside",
                         tickcolor=AXIS, color=INK2)
        fig.update_yaxes(title_text=ax1 if c == 1 else None, row=1, col=c, showgrid=False, linecolor=AXIS,
                         ticks="outside", tickcolor=AXIS, color=INK2)
    fig.update_layout(height=330, margin=dict(l=50, r=45, t=40, b=45), paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
                      font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", color=INK, size=12))
    fig.update_annotations(font=dict(size=12, color=INK2))
    return fig


def latency_figure(bench):
    import plotly.graph_objects as go
    sw = bench["thread_sweep"]
    th = [int(t) for t in sw]
    ours = [sw[t]["ours_encode_plus_decode_median"] for t in sw]
    ups = [sw[t]["upstream_reconstruct"]["median"] if "upstream_reconstruct" in sw[t] else None for t in sw]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=th, y=ours, name="Ariadne-CPU encode + decode", mode="lines+markers",
                             line=dict(color=CATEGORICAL[0], width=2), marker=dict(size=8),
                             hovertemplate="%{x} threads: %{y:.3f} s<extra>Ariadne-CPU</extra>"))
    if any(u is not None for u in ups):
        fig.add_trace(go.Scatter(x=th, y=ups, name="upstream eval pipeline (reconstruct)", mode="lines+markers",
                                 line=dict(color=CATEGORICAL[1], width=2), marker=dict(size=8),
                                 hovertemplate="%{x} threads: %{y:.3f} s<extra>upstream</extra>"))
    fig.update_layout(height=320, margin=dict(l=60, r=20, t=20, b=50), paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
                      font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", color=INK, size=12),
                      legend=dict(orientation="h", y=1.12, x=0), hovermode="closest")
    fig.update_xaxes(title_text="torch threads", type="log", tickvals=th, ticktext=[str(t) for t in th],
                     gridcolor=GRID, linecolor=AXIS, color=INK2)
    fig.update_yaxes(title_text="median latency per 128×128 field (s)", rangemode="tozero", gridcolor=GRID,
                     linecolor=AXIS, color=INK2)
    return fig


CSS = f"""
body{{margin:0;background:{PAGE};color:{INK};font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{max-width:1480px;margin:0 auto;padding:24px 28px 60px}}
h1{{font-size:26px;margin:0 0 4px}} h2{{font-size:19px;margin:34px 0 6px}} .muted{{color:{INK2}}}
.card{{background:{SURFACE};border:1px solid rgba(11,11,11,0.10);border-radius:8px;padding:14px 18px;margin:12px 0}}
table{{border-collapse:collapse;font-variant-numeric:tabular-nums}} td,th{{padding:3px 14px 3px 0;text-align:left}}
th{{color:{INK2};font-weight:500}} code{{font-size:13px}} a{{color:#1757ac}}
.kv td:first-child{{color:{INK2}}}
"""


def _table(rows, head=None, cls=""):
    h = "".join(f"<th>{html.escape(str(c))}</th>" for c in head) if head else ""
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}">' + (f"<tr>{h}</tr>" if h else "") + body + "</table>"


def build(checkpoint, out, threads=4, benchmark_json=None, runs=5, log=print) -> Path:
    import plotly.io as pio
    t0 = time.perf_counter()
    codec = Tokenizer.from_checkpoint(checkpoint, threads=threads)
    t_load = time.perf_counter() - t0
    import torch
    env = dict(cpu=cpu_name(), torch=torch.__version__, threads=torch.get_num_threads(), precision=codec.precision)
    sections, first = [], True
    for spec in DEMO_FIELDS:
        log(f"[demo] {spec['key']}")
        res = measure_field(codec, spec, runs=runs)
        fig = field_figure(spec, res)
        div = pio.to_html(fig, include_plotlyjs=first, full_html=False, config=dict(displaylogo=False))
        first = False
        e, enc = res["err"], res["enc"]
        raw = res["x"].size * 4
        b64 = base64.b64encode(res["data"]).decode()
        stats = _table([
            ["tokens", f"{enc.n_tokens:,} (4×4 patches); {np.unique(enc.morph).size} distinct morphology ids; "
                       f"amplitude levels {enc.amp.min()}–{enc.amp.max()}"],
            ["token payload", f"{enc.header['tokens']['payload_bytes']:,} B = {raw / enc.header['tokens']['payload_bytes']:.2f}× "
                              f"smaller than {raw:,} B of float32"],
            [".acpu file on disk", f"{len(res['data']):,} B incl. {len(res['data']) - enc.header['tokens']['payload_bytes']} B "
                                   f"header = {raw / len(res['data']):.2f}× &nbsp; "
                                   f"<a download=\"{spec['key']}.acpu\" href=\"data:application/octet-stream;base64,{b64}\">"
                                   f"download the token file</a>"],
            ["error vs true field", f"rel-L1 {100 * e['rel_l1']:.2f} %, rel-L2 {100 * e['rel_l2']:.2f} %, MAE {e['mae']:.2e}, "
                                   f"max |e| {e['max_abs']:.2e} (units: {html.escape(spec['units'])})"],
            ["latency on this CPU", f"encode {res['encode_s']:.3f} s, decode {res['decode_s']:.3f} s, pack + unpack "
                                    f"{1e3 * res['packio_s']:.2f} ms (median of {runs} run{'s' if runs != 1 else ''} after {res['warmup']} warm-up)"],
        ], cls="kv")
        sections.append(f"<h2>{html.escape(spec['title'])}</h2><p class='muted'>{html.escape(spec['about'])}</p>"
                        f"<div class='card'>{div}</div><div class='card'>{stats}</div>")
    bench_html = ""
    bj = Path(benchmark_json) if benchmark_json else None
    if bj and bj.is_file():
        bench = json.loads(bj.read_text(encoding="utf-8"))
        div = pio.to_html(latency_figure(bench), include_plotlyjs=False, full_html=False, config=dict(displaylogo=False))
        rows = []
        for t, d in bench["thread_sweep"].items():
            u = d.get("upstream_reconstruct")
            rows.append([t, f"{d['encode']['median']:.3f}", f"{d['decode']['median']:.3f}",
                         f"{d['ours_encode_plus_decode_median']:.3f}", f"{u['median']:.3f}" if u else "n/a"])
        be = bench["environment"]
        bench_html = (
            "<h2>CPU thread scaling (measured)</h2>"
            f"<p class='muted'>From <code>ariadne-cpu benchmark</code> run {html.escape(bench['created'])} on "
            f"{html.escape(str(be.get('cpu')))}, torch {html.escape(be['torch'])}, FP32: median of "
            f"{bench['protocol']['runs']} interleaved runs after {bench['protocol']['warmup']} warm-ups. Both pipelines run "
            "the same weights on the same CPU; upstream = its own eval path (window, collate, reconstruct).</p>"
            f"<div class='card'>{div}</div><div class='card'>"
            + _table(rows, ["threads", "encode (s)", "decode (s)", "encode + decode (s)", "upstream reconstruct (s)"])
            + "</div>")
    page = f"""<!DOCTYPE html><html lang="en" data-theme="light"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Ariadne-CPU demo</title><style>{CSS}</style>
</head><body><main>
<h1>Ariadne-CPU: scientific fields as 23-bit tokens, on a laptop CPU</h1>
<p class="muted">Each 128×128 field below was encoded into 1,024 tokens (one per 4×4 patch: a 13-bit morphology id and a
10-bit amplitude level) by the published <b>Ariadne</b> tokenizer, written to a packed <code>.acpu</code> file, read back
and decoded from the tokens alone, on this machine's CPU in this run.</p>
<div class="card">{_table([
        ["model", f"Ariadne final checkpoint (Lingsch, Mousavi, De Lorenzis, Mishra; "
                  f"<a href='https://arxiv.org/abs/2612.19893'>arXiv:2612.19893</a>), SHA256 <code>{codec.checkpoint_sha256[:16]}…</code>, "
                  f"code <a href='https://github.com/LeviLingsch/Ariadne'>LeviLingsch/Ariadne</a> @ <code>{UPSTREAM_COMMIT[:7]}</code>"],
        ["hardware / runtime", f"{html.escape(env['cpu'])}; torch {env['torch']}, {env['threads']} threads, "
                               f"{env['precision'].upper()}; no GPU"],
        ["model load", f"{t_load:.2f} s (hash check + weights-only load)"],
        ["software", f"ariadne-cpu {__version__}; generated {time.strftime('%Y-%m-%d %H:%M')}"],
    ], cls="kv")}</div>
<p class="muted">Panels: original and reconstruction share one colour range (diverging around 0 for signed fields).
The morphology map colours each id by a stable hash into 8 hues, so equal colours do not imply equal ids; hover a cell
for its id. Amplitude levels are 0–1023. Axes: first array axis horizontal.</p>
{''.join(sections)}
{bench_html}
<h2>About</h2>
<p class="muted">Ariadne-CPU is an independent project, not affiliated with or endorsed by the Ariadne authors. Upstream
already runs on CPU; this project adds a standalone package, the packed token file and its independent decoder,
parity tests against upstream, CPU benchmarks and this page. Code: MIT. The Ariadne weights are CC BY-NC 4.0 (non-commercial,
attribution), and so are outputs produced with them, including this page's reconstructions.</p>
</main></body></html>"""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    log(f"[demo] wrote {out} ({out.stat().st_size / 2 ** 20:.1f} MiB)")
    return out
