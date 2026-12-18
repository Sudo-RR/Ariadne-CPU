"""Corpus evaluation: normalisation protocol, per-field metrics and summaries (Phase II-B3).

Normalisation protocol: one Affine per dataset, fitted on that dataset's CALIBRATION split only, then applied
unchanged to its pilot / evaluation fields (never refitted per field).

Relative metrics near zero: a relative metric is reported as None (NA) when its reference norm is numerically zero,
i.e. below NEAR_ZERO x the dataset's normalisation scale (RMS of the field for rel-L1 / rel-L2, its standard deviation
for rel-L2-anomaly). Absolute errors (MAE, RMSE, max abs) are always reported. This rule was introduced after the first
full evaluation exposed a Gray-Scott field with values ~1e-21 (rel-L1 ~1e18); it is a property of the metric, not
tuned to results, and is applied uniformly.

The cached part (encode -> bytes -> decode) lives in evalcache.py; this module is not part of the cache key, so
metrics can change without recomputing reconstructions.
"""
from __future__ import annotations

import time

import numpy as np

from ariadne_cpu import metrics
from ariadne_cpu.datasets.base import Field
from ariadne_cpu.evalcache import ResultCache, compute, implementation_version  # noqa: F401  (re-exported)
from ariadne_cpu.normalise import Y_WARN, Affine

NEAR_ZERO = 1e-6


def fit_normalisations(calibration: list[Field]) -> dict:
    by = {}
    for f in calibration:
        if f.meta.split != "calibration":
            raise ValueError(f"{f.key} is not a calibration field")
        by.setdefault(f.meta.dataset, []).append(f.values)
    return {ds: Affine.fit(arrs) for ds, arrs in by.items()}


def field_row(field: Field, rec, morph, amp, norm, info, cached) -> dict:
    x = field.values.astype(np.float64)
    r = np.asarray(rec, np.float64)
    scale = float(getattr(norm, "scale", 1.0))
    floor = NEAR_ZERO * scale
    e = metrics.errors(r, x)
    err = r - x
    rms_x, std_x = float(np.sqrt((x * x).mean())), float(x.std())
    rel_ok, anom_ok = rms_x >= floor, std_x >= floor
    anom = x - x.mean()
    y = norm.forward(field.values)
    m = field.meta
    return dict(key=field.key, dataset=m.dataset, field_id=m.field_id, split=m.split, category=m.category,
                distribution=m.distribution, system=m.system,
                rel_l1=e["rel_l1"] if rel_ok else None, rel_l2=e["rel_l2"] if rel_ok else None,
                rel_l2_anomaly=(float(np.sqrt((err ** 2).sum() / (anom ** 2).sum())) if anom_ok else None),
                relative_na=(None if rel_ok and anom_ok else
                             ("rel-L1, rel-L2 and rel-L2-anomaly NA" if not rel_ok else "rel-L2-anomaly NA")
                             + f": below {NEAR_ZERO:g} x dataset scale {scale:.3g} (rms {rms_x:.3g}, std {std_x:.3g})"),
                mae=e["mae"], max_abs=e["max_abs"], rmse=float(np.sqrt((err ** 2).mean())),
                field_std=std_x, field_range=float(x.max() - x.min()), field_rms=rms_x,
                y_abs_max=float(np.abs(y).max()), y_warn=bool(np.abs(y).max() > Y_WARN),
                unique_morph=int(np.unique(morph).size), amp_min=int(amp.min()), amp_max=int(amp.max()),
                amp_saturated_frac=float(np.mean((amp == 0) | (amp == 1023))),
                file_bytes=info["file_bytes"], encode_s=info["encode_s"], decode_s=info["decode_s"],
                impl=info.get("impl"), cached=cached)


def evaluate(codec, fields: list[Field], norms: dict, cache: ResultCache | None = None, log=print,
             impl: str | None = None, require_cached: bool = False) -> list[dict]:
    """impl: implementation version whose cached results to use (default: the current code's).
    require_cached: re-score only -- never run the model; a missing entry is an error."""
    impl = impl or implementation_version()
    rows, t_start = [], time.perf_counter()
    for i, f in enumerate(fields):
        norm = norms[f.meta.dataset]
        morph, amp, rec, info, cached = compute(codec, f, norm, cache, impl, require_cached)
        rows.append(field_row(f, rec, morph, amp, norm, info, cached))
        if log and ((i + 1) % 25 == 0 or i + 1 == len(fields)):
            log(f"[eval] {i + 1}/{len(fields)} fields, {time.perf_counter() - t_start:.0f} s")
    return rows


# ──────────────────────────────────────────────────────────────────────────────
# summaries
# ──────────────────────────────────────────────────────────────────────────────
Q = (5, 25, 50, 75, 95)


def _q(vals):
    v = np.asarray([x for x in vals if x is not None], np.float64)
    if v.size == 0:
        return None
    return {f"p{q}": float(np.percentile(v, q)) for q in Q} | dict(max=float(v.max()), n=int(v.size))


def summarise(rows: list[dict], fields: list[Field]) -> dict:
    by = {}
    for r in rows:
        by.setdefault(r["dataset"], []).append(r)
    l1 = {f.key: float(np.abs(f.values.astype(np.float64)).sum()) for f in fields}

    def group(rs):
        ok = [r for r in rs if r["rel_l1"] is not None]
        num = sum(r["rel_l1"] * l1[r["key"]] for r in ok)
        den = sum(l1[r["key"]] for r in ok)
        return dict(n=len(rs), n_relative_na=sum(r["relative_na"] is not None for r in rs),
                    pooled_rel_l1=(num / den if den > 0 else None), rel_l1=_q(r["rel_l1"] for r in rs),
                    rel_l2=_q(r["rel_l2"] for r in rs), rel_l2_anomaly=_q(r["rel_l2_anomaly"] for r in rs),
                    rmse=_q(r["rmse"] for r in rs), max_abs=_q(r["max_abs"] for r in rs),
                    y_warn=sum(r["y_warn"] for r in rs),
                    amp_saturated_fields=sum(r["amp_saturated_frac"] > 0 for r in rs),
                    encode_s=_q(r["encode_s"] for r in rs), decode_s=_q(r["decode_s"] for r in rs),
                    file_bytes=_q(r["file_bytes"] for r in rs))
    out = dict(overall=group(rows), datasets={k: group(v) | dict(category=v[0]["category"],
                                                                    distribution=v[0]["distribution"],
                                                                    system=v[0]["system"])
                                              for k, v in by.items()})
    by_dist = {}
    for r in rows:
        by_dist.setdefault(r["distribution"], []).append(r)
    out["distribution_classes"] = {k: group(v) for k, v in by_dist.items()}
    ranked = sorted((r for r in rows if r["rel_l2_anomaly"] is not None), key=lambda r: -r["rel_l2_anomaly"])
    out["worst_by_rel_l2_anomaly"] = [dict(key=r["key"], rel_l2_anomaly=r["rel_l2_anomaly"], rel_l1=r["rel_l1"],
                                           max_abs=r["max_abs"], field_std=r["field_std"]) for r in ranked[:15]]
    out["relative_na_fields"] = [dict(key=r["key"], reason=r["relative_na"], rmse=r["rmse"], max_abs=r["max_abs"])
                                 for r in rows if r["relative_na"]]
    return out
