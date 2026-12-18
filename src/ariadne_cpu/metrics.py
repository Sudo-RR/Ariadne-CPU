"""Reconstruction error metrics (float64).

rel_l1 (pooled) = sum |pred - true| / sum |true|  -- the paper's metric (ariadne/joint/metrics.py), pooled over points
                                                    (and over samples with pooled_rel_l1).
rel_l2          = ||pred - true||_2 / ||true||_2
mae, max_abs    absolute errors in the same units as the inputs.
A zero denominator gives None (reported as NA) and the absolute errors still stand. For corpus evaluation, where a
reference can be numerically (not exactly) zero, evaluation.field_row applies a dataset-relative near-zero floor.
"""
from __future__ import annotations

import numpy as np


def errors(pred, true) -> dict:
    p = np.asarray(pred, np.float64)
    t = np.asarray(true, np.float64)
    if p.shape != t.shape:
        raise ValueError(f"shape mismatch {p.shape} vs {t.shape}")
    e = p - t
    l1, l2 = float(np.abs(t).sum()), float(np.sqrt((t * t).sum()))
    return dict(n=int(t.size), mae=float(np.abs(e).mean()), max_abs=float(np.abs(e).max()),
                rel_l1=(float(np.abs(e).sum()) / l1 if l1 > 0 else None),
                rel_l2=(float(np.sqrt((e * e).sum())) / l2 if l2 > 0 else None),
                abs_l1=float(np.abs(e).sum()), true_l1=l1)


def pooled_rel_l1(pairs) -> float | None:
    num = den = 0.0
    for p, t in pairs:
        p = np.asarray(p, np.float64)
        t = np.asarray(t, np.float64)
        num += float(np.abs(p - t).sum())
        den += float(np.abs(t).sum())
    return num / den if den > 0 else None
