"""Analytical 128x128 test fields (float32, C order).

Grid convention used throughout Ariadne-CPU: array axis 0 = first coordinate (x), axis 1 = second coordinate
(y, or t for a space-time array). Values are returned in physical units; choose a normalisation separately.
"""
from __future__ import annotations

import numpy as np

N = 128


def _axes(n=N, lo0=0.0, hi0=1.0, lo1=0.0, hi1=1.0):
    """Cell-centre coordinates on [lo, hi) per axis, as Ariadne's grid frame does ((i + 0.5) / n)."""
    a = lo0 + (hi0 - lo0) * (np.arange(n) + 0.5) / n
    b = lo1 + (hi1 - lo1) * (np.arange(n) + 0.5) / n
    return np.meshgrid(a, b, indexing="ij")


def constant(value=0.7, n=N):
    return np.full((n, n), value, np.float32)


def near_constant(value=0.7, eps=1e-4, seed=0, n=N):
    rng = np.random.default_rng(seed)
    return (value + eps * rng.standard_normal((n, n))).astype(np.float32)


def sinusoid(kx=2, ky=3, n=N):
    x, y = _axes(n)
    return (np.sin(2 * np.pi * kx * x) * np.cos(2 * np.pi * ky * y)).astype(np.float32)


def asymmetric_gaussian(x0=0.3, y0=0.65, sx=0.08, sy=0.18, n=N):
    """Off-centre, anisotropic: transposing or flipping the array changes it."""
    x, y = _axes(n)
    return np.exp(-0.5 * (((x - x0) / sx) ** 2 + ((y - y0) / sy) ** 2)).astype(np.float32)


# KdV in the convention u_t + 6 u u_x + u_xxx = 0 (dimensionless).
KDV_WINDOW = dict(x=(-20.0, 20.0), t=(0.0, 5.0))


def kdv_soliton(kappa=0.8, x0=-8.0, n=N, window=KDV_WINDOW):
    """u(x, t) = 2 kappa^2 sech^2(kappa (x - 4 kappa^2 t - x0)); axis 0 = x, axis 1 = t."""
    x, t = _axes(n, *window["x"], *window["t"])
    return (2 * kappa ** 2 / np.cosh(kappa * (x - 4 * kappa ** 2 * t - x0)) ** 2).astype(np.float32)


def kdv_two_soliton(k1=1.0, k2=0.6, x1=-12.0, x2=-2.0, n=N, window=KDV_WINDOW):
    """Hirota two-soliton u = 2 (log F)_xx, F = 1 + e1 + e2 + A e1 e2, e_i = exp(2 k_i (x - 4 k_i^2 t - x_i)),
    A = ((k1 - k2) / (k1 + k2))^2. Faster soliton k1 overtakes k2 inside the window. Axis 0 = x, axis 1 = t."""
    x, t = _axes(n, *window["x"], *window["t"])
    x = x.astype(np.float64)
    t = t.astype(np.float64)
    th1 = 2 * k1 * (x - 4 * k1 ** 2 * t - x1)
    th2 = 2 * k2 * (x - 4 * k2 ** 2 * t - x2)
    A = ((k1 - k2) / (k1 + k2)) ** 2
    # log F computed stably; second x-derivative analytically via F, F_x, F_xx
    e1, e2 = np.exp(th1), np.exp(th2)
    F = 1 + e1 + e2 + A * e1 * e2
    Fx = 2 * k1 * e1 + 2 * k2 * e2 + A * 2 * (k1 + k2) * e1 * e2
    Fxx = 4 * k1 ** 2 * e1 + 4 * k2 ** 2 * e2 + A * 4 * (k1 + k2) ** 2 * e1 * e2
    u = 2 * (Fxx / F - (Fx / F) ** 2)
    return u.astype(np.float32)


FIXTURES = {
    "constant": constant,
    "near_constant": near_constant,
    "sinusoid": sinusoid,
    "asym_gaussian": asymmetric_gaussian,
    "kdv_soliton": kdv_soliton,
    "kdv_two_soliton": kdv_two_soliton,
}


def variant(name: str, seed: int = 0) -> np.ndarray:
    """Fixture `name`; seed 0 = the default parameters above, seed >= 1 = parameters drawn from a fixed range."""
    if seed == 0:
        return FIXTURES[name]()
    r = np.random.default_rng(1000 + seed)
    if name == "constant":
        return constant(float(r.uniform(-2, 2)))
    if name == "near_constant":
        return near_constant(float(r.uniform(-2, 2)), eps=1e-4, seed=seed)
    if name == "sinusoid":
        return sinusoid(int(r.integers(1, 6)), int(r.integers(1, 6)))
    if name == "asym_gaussian":
        return asymmetric_gaussian(*r.uniform([0.2, 0.2, 0.05, 0.1], [0.8, 0.8, 0.12, 0.25]))
    if name == "kdv_soliton":
        return kdv_soliton(kappa=float(r.uniform(0.5, 1.0)), x0=float(r.uniform(-12, -4)))
    if name == "kdv_two_soliton":
        k1 = float(r.uniform(0.8, 1.1))
        return kdv_two_soliton(k1=k1, k2=float(r.uniform(0.4, 0.7)), x1=float(r.uniform(-14, -10)),
                               x2=float(r.uniform(-4, 0)))
    raise KeyError(name)


def corpus(seeds=(0, 1)) -> list[tuple[str, np.ndarray]]:
    """The fixed benchmark corpus: every fixture at every seed (default: 6 x 2 = 12 fields)."""
    return [(f"{n}/s{s}", variant(n, s)) for s in seeds for n in FIXTURES]
