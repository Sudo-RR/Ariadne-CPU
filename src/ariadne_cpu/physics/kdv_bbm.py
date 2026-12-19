"""KdV-BBM family, independent of Ariadne (no tokenizer imports): integrable KdV and non-integrable controls.

    E_eps:   u_t + 6 u u_x + (1 - eps) u_xxx - eps u_xxt = 0,      periodic box [-L/2, L/2),  0 <= eps < 1.

eps = 0 is KdV (integrable: infinitely many conserved densities, Lax pair). For eps > 0 the dispersion is partly
BBM-type (Benjamin-Bona-Mahony regularisation); the equation is Hamiltonian but not integrable, with the three
conserved functionals

    M = int u,    P = int (u^2 + eps u_x^2),    H = int (u^3 - (1 - eps)/2 u_x^2),

(Hamiltonian form u_t = J dH/du, J = -(1 - eps d^2)^{-1} d), and solitary-wave collisions are inelastic (they shed
radiation and change amplitudes slightly).

Solitary waves of E_eps (exact):  u = (c/2) sech^2(beta (x - c t - x0)),  beta = (1/2) sqrt(c / D),
D = 1 + eps (c - 1). Parametrised by the KdV-equivalent kappa (c = 4 kappa^2, amplitude 2 kappa^2): amplitude and
speed are the same for every eps, only the width 1/beta = sqrt(D) / kappa changes (equal to KdV's at c = 1).

Fourier form: (1 + eps k^2) u^_t = i (1 - eps) k^3 u^ - 3 i k (u^2)^ ; integrated with the same ETDRK4 scheme
(complex contour coefficients, 2/3 dealiasing) as `kdv.solve`, which it reproduces exactly at eps = 0.
"""
from __future__ import annotations

import math

import numpy as np

from ariadne_cpu.physics.kdv import PeriodicGrid, _etdrk4_coeffs, derivative

EQUATION = "u_t + 6 u u_x + (1 - eps) u_xxx - eps u_xxt = 0"


def speed(kappa):
    return 4.0 * np.asarray(kappa, np.float64) ** 2


def beta(kappa, eps):
    """Inverse width of the eps-solitary wave with KdV-equivalent parameter kappa."""
    c = speed(kappa)
    return 0.5 * np.sqrt(c / (1.0 + eps * (c - 1.0)))


def solitary(x, kappa, eps, x0, L=None, t=0.0, images=3):
    """Exact solitary wave of E_eps at time t (on the line, or periodic image sum on a box of length L)."""
    x = np.asarray(x, np.float64)
    c, b = float(speed(kappa)), float(beta(kappa, eps))
    xi = x - x0 - c * t
    if L is None:
        return 0.5 * c / np.cosh(b * xi) ** 2
    xi = (xi + L / 2) % L - L / 2
    return sum(0.5 * c / np.cosh(b * (xi + m * L)) ** 2 for m in range(-images, images + 1))


def solve(u0, L, t_out, eps, dt=5e-3):
    """Integrate E_eps from u0 (N cell-centred samples) to the increasing times t_out -> (len(t_out), N)."""
    if not 0.0 <= eps < 1.0:
        raise ValueError("eps must lie in [0, 1)")
    u0 = np.asarray(u0, np.float64)
    N = u0.size
    k = PeriodicGrid(L, N).k
    m = 1.0 + eps * k ** 2
    Lop = 1j * (1.0 - eps) * k ** 3 / m
    g_nl = -3j * k / m
    dealias = np.abs(np.fft.fftfreq(N, 1.0 / N)) < N / 3
    t_out = np.asarray(t_out, np.float64)
    out = np.empty((len(t_out), N))
    v = np.fft.fft(u0)
    t = 0.0
    cache = {}

    def Nl(w):                                                        # 2/3 rule on the input AND the product
        return g_nl * dealias * np.fft.fft(np.fft.ifft(w * dealias).real ** 2)

    for i, tt in enumerate(t_out):
        span = tt - t
        if span < -1e-12:
            raise ValueError("t_out must be increasing")
        n = max(0, int(math.ceil(span / dt - 1e-9)))
        if n:
            h = span / n
            key = round(h, 15)
            if key not in cache:
                cache[key] = _etdrk4_coeffs(Lop, h)
            E, E2, Q, f1, f2, f3 = cache[key]
            for _ in range(n):
                Nv = Nl(v)
                a = E2 * v + Q * Nv
                Na = Nl(a)
                b = E2 * v + Q * Na
                Nb = Nl(b)
                c = E2 * a + Q * (2 * Nb - Nv)
                Nc = Nl(c)
                v = E * v + Nv * f1 + 2 * (Na + Nb) * f2 + Nc * f3
        t = tt
        out[i] = np.fft.ifft(v).real
    return out


def invariants(u, L, eps):
    """(M, P, H) per row of u (..., N): the three conserved functionals of E_eps (spectral u_x)."""
    u = np.asarray(u, np.float64)
    dx = L / u.shape[-1]
    ux = derivative(u, L, 1)
    return np.stack([u.sum(-1) * dx, (u * u + eps * ux * ux).sum(-1) * dx,
                     (u ** 3 - 0.5 * (1.0 - eps) * ux * ux).sum(-1) * dx], -1)


def fit_solitary_waves(u, L, eps, n, x=None):
    """Fit n eps-solitary waves to a profile u by Gauss-Newton on (kappa_i, x_i), started from the n highest peaks.
    Returns (kappas, positions, residual) with residual = u - sum of fitted waves (periodic image sums)."""
    from ariadne_cpu.physics.kdv import find_solitons
    from scipy.optimize import least_squares
    u = np.asarray(u, np.float64)
    if x is None:
        x = PeriodicGrid(L, u.size).x
    peaks = find_solitons(u, L, min_height=0.05)[:n]
    if len(peaks) < n:
        raise ValueError(f"found {len(peaks)} peaks, need {n}")
    p0 = np.array([v for pos, h in peaks for v in (math.sqrt(max(h, 1e-6) / 2), pos)])

    def model(p):
        return sum(solitary(x, p[2 * i], eps, p[2 * i + 1], L) for i in range(n))

    r = least_squares(lambda p: model(p) - u, p0, method="lm", xtol=1e-12, ftol=1e-12)
    p = r.x
    kap = np.abs(p[0::2])
    pos = (p[1::2] + L / 2) % L - L / 2
    return kap, pos, u - model(p)
