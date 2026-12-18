"""Rate-distortion comparison of Ariadne against conventional compressors on identical fields (Phase II-C).

Per field and compressor:
  sweep     N_SWEEP knob values across the knob range -> (bytes, errors) points: the rate-distortion curve.
  matched_error  smallest file whose rel-L1 <= Ariadne's rel-L1 on that field (RMSE when rel-L1 is NA);
  matched_size   lowest rel-L1 among files no larger than Ariadne's file.
Matching starts from the sweep's best feasible point and BISECTS only inside a bracket whose endpoints are ordered
consistently with the knob's declared direction; every midpoint is checked, and a non-monotone midpoint stops the
bisection and triggers a dense parameter sweep (DENSE points) inside the bracket instead (flagged `monotone=False`).
Knob values a library rejects are recorded as error points and skipped (never fail the whole field). Achieved values are
reported next to the targets: matches are never assumed exact.

Errors are computed in physical units with the same near-zero rule as evaluation.py (relative metrics NA when the
reference norm is below 1e-6 x the dataset's normalisation scale).
"""
from __future__ import annotations

import math
import time

import numpy as np

from ariadne_cpu.compressors import Compressor
from ariadne_cpu.evaluation import NEAR_ZERO

N_SWEEP = 25
BISECT_STEPS = 14
DENSE = 24              # points of the fallback sweep inside a non-monotone bracket
RAW_BYTES = 128 * 128 * 4


def quality(rec, x, scale: float) -> dict:
    x = np.asarray(x, np.float64)
    r = np.asarray(rec, np.float64)
    e = r - x
    floor = NEAR_ZERO * scale
    rms_x, std_x = float(np.sqrt((x * x).mean())), float(x.std())
    l1 = float(np.abs(x).sum())
    rmse = float(np.sqrt((e * e).mean()))
    rng = float(x.max() - x.min())
    return dict(rel_l1=(float(np.abs(e).sum()) / l1 if rms_x >= floor else None),
                rel_l2=(float(np.sqrt((e * e).sum() / (x * x).sum())) if rms_x >= floor else None),
                rel_l2_anomaly=(float(np.sqrt((e * e).sum() / ((x - x.mean()) ** 2).sum()))
                                if std_x >= floor else None),
                rmse=rmse, max_abs=float(np.abs(e).max()),
                psnr=(20 * math.log10(rng / rmse) if rng > 0 and rmse > 0 else None))


def point(c: Compressor, x, k, scale) -> dict:
    """One operating point; a knob value the library rejects gives {'knob', 'error'} instead of failing the field."""
    try:
        b = c.compress(x, k)
    except Exception as ex:                                              # noqa: BLE001 -- recorded per point
        return dict(knob=None if k is None else float(k), error=f"{type(ex).__name__}: {ex}")
    rec = c.decompress(b)
    q = quality(rec, x, scale)
    return dict(knob=None if k is None else float(k), bytes=len(b), bits_per_value=8 * len(b) / x.size) | q


def knob_values(c: Compressor, n=N_SWEEP):
    kb = c.knob
    v = np.geomspace(kb.lo, kb.hi, n) if kb.log else np.linspace(kb.lo, kb.hi, n)
    if kb.integer:
        v = np.unique(np.round(v).astype(int))
    return [float(t) for t in v]


def _mid(c, a, b):
    if c.knob.integer:
        m = int(round((a + b) / 2))
        return None if m in (int(round(a)), int(round(b))) else float(m)
    return math.sqrt(a * b) if c.knob.log else (a + b) / 2


def _dense(c, a, b, n=None):
    n = n or DENSE
    lo, hi = sorted((a, b))
    if c.knob.integer:
        return [float(v) for v in range(int(round(lo)) + 1, int(round(hi)))][:4 * n]
    v = np.geomspace(lo, hi, n + 2)[1:-1] if c.knob.log else np.linspace(lo, hi, n + 2)[1:-1]
    return [float(t) for t in v]


def _feasible(p, target, metric, kind):
    if "bytes" not in p:
        return False
    if kind == "error":
        v = p[metric]
        return v is not None and v <= target
    return p["bytes"] <= target


def _better(p, q, metric, kind):
    """Is p a better feasible point than q? error-match: fewer bytes; size-match: lower error."""
    if q is None:
        return True
    if kind == "error":
        return p["bytes"] < q["bytes"]
    return (p[metric] if p[metric] is not None else math.inf) < (q[metric] if q[metric] is not None else math.inf)


def match(c, x, scale, sweep, target, metric, kind) -> dict:
    """kind 'error': target = max error (metric); kind 'size': target = max bytes. Returns the best feasible point
    found with bisection diagnostics, or an 'unmatched' record."""
    pts = sorted((p for p in sweep if "bytes" in p), key=lambda p: p["knob"])
    best = None
    for p in pts:
        if _feasible(p, target, metric, kind) and _better(p, best, metric, kind):
            best = p
    out = dict(kind=kind, target=target, metric=metric if kind == "error" else "bytes", monotone=True, bisect_steps=0)
    if best is None:
        return out | dict(matched=False, point=None,
                          note="no sweep point satisfies the target (best is reported in the sweep)")
    # bracket: neighbour of `best` on the side where the knob moves toward the target boundary
    i = pts.index(best)
    # error-match: the infeasible neighbour has LESS rate; size-match: MORE rate. Map that to a knob direction.
    step = -1 if (kind == "error") == c.knob.increasing_rate else 1
    j = i + step
    if 0 <= j < len(pts) and not _feasible(pts[j], target, metric, kind):
        a, b = best, pts[j]                                             # a feasible, b infeasible
        for _ in range(BISECT_STEPS):
            m = _mid(c, a["knob"], b["knob"])
            if m is None:
                break
            pm = point(c, x, m, scale)
            out["bisect_steps"] += 1
            if "bytes" not in pm:                                       # library rejected this knob value
                b = pm | dict(bytes=b["bytes"], **{metric: b[metric]})
                continue
            lo_b, hi_b = sorted((a["bytes"], b["bytes"]))
            ea, eb, em = a[metric], b[metric], pm[metric]
            err_ok = None in (ea, eb, em) or min(ea, eb) <= em <= max(ea, eb)
            if not (lo_b <= pm["bytes"] <= hi_b and err_ok):          # monotonicity violated in this bracket
                out["monotone"] = False
                if _feasible(pm, target, metric, kind) and _better(pm, best, metric, kind):
                    best = pm
                # fall back to a dense parameter sweep inside the bracket (no monotonicity assumed)
                for k in _dense(c, a["knob"], b["knob"]):
                    pk = point(c, x, k, scale)
                    out["dense_points"] = out.get("dense_points", 0) + 1
                    if _feasible(pk, target, metric, kind) and _better(pk, best, metric, kind):
                        best = pk
                break
            if _feasible(pm, target, metric, kind):
                a = pm
                if _better(pm, best, metric, kind):
                    best = pm
            else:
                b = pm
            if kind == "error" and best[metric] is not None and target > 0 and best[metric] >= 0.99 * target:
                break
            if kind == "size" and best["bytes"] >= 0.99 * target:
                break
    gap = (best[metric] / target if kind == "error" and target else best["bytes"] / target)
    return out | dict(matched=True, point=best, achieved_over_target=gap)


def time_point(c, x, k, runs=5) -> dict:
    enc, dec = [], []
    for _ in range(runs):
        t0 = time.perf_counter()
        b = c.compress(x, k)
        t1 = time.perf_counter()
        c.decompress(b)
        t2 = time.perf_counter()
        enc.append(t1 - t0)
        dec.append(t2 - t1)
    return dict(encode_s=float(np.median(enc)), decode_s=float(np.median(dec)), runs=runs)


def compare_field(compressors, x, scale, ariadne: dict) -> dict:
    """ariadne: dict(bytes, quality dict) of Ariadne's actual file and reconstruction for this field."""
    metric = "rel_l1" if ariadne["quality"]["rel_l1"] is not None else "rmse"
    e_target = ariadne["quality"][metric]
    out = {}
    for c in compressors:
        try:
            if c.knob is None:
                p = point(c, x, None, scale)
                out[c.name] = dict(sweep=[p], fixed=p, timing=time_point(c, x, None))
                continue
            sweep = [point(c, x, k, scale) for k in knob_values(c)]
            me = match(c, x, scale, sweep, e_target, metric, "error")
            ms = match(c, x, scale, sweep, ariadne["bytes"], "rel_l1", "size")
            for m in (me, ms):
                if m["matched"]:
                    m["timing"] = time_point(c, x, m["point"]["knob"])
            out[c.name] = dict(sweep=sweep, matched_error=me, matched_size=ms)
        except Exception as ex:                                          # noqa: BLE001 -- reported, never dropped
            out[c.name] = dict(error=f"{type(ex).__name__}: {ex}")
    return dict(match_metric=metric, ariadne=ariadne, compressors=out)
