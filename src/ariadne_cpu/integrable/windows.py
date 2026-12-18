"""Time-ordered 128 x 128 x-t windows of a 1+1-dimensional trajectory, and stitching back (assumptions R1, R3, R4).

windows(u, stride)   u (128, n_rows): window k = rows [k stride, k stride + 128); only complete windows
stitch(ws, stride)   back to (128, rows covered): stride 128 concatenates; smaller strides blend each row with the Hann
                     weight sin^2(pi (r + 1/2) / 128) of its position r inside each window that covers it, normalised by
                     the sum of weights (exact partition of unity for stride 64; normalised otherwise)
"""
from __future__ import annotations

import math

import numpy as np

W = 128


def windows(u, stride):
    u = np.asarray(u)
    n = u.shape[1]
    starts = list(range(0, n - W + 1, int(stride)))
    return [u[:, s:s + W] for s in starts], starts


def hann():
    return np.sin(math.pi * (np.arange(W) + 0.5) / W) ** 2


def stitch(ws, starts, n_rows=None):
    n_rows = n_rows or (starts[-1] + W)
    num = np.zeros((ws[0].shape[0], n_rows))
    den = np.zeros(n_rows)
    stride = starts[1] - starts[0] if len(starts) > 1 else W
    w = np.ones(W) if stride >= W else hann()
    for wk, s in zip(ws, starts, strict=True):
        num[:, s:s + W] += np.asarray(wk, np.float64) * w[None, :]
        den[s:s + W] += w
    if (den <= 0).any():
        raise ValueError("rows not covered by any window")
    return num / den[None, :]
