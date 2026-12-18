"""Korteweg-de Vries physics, independent of Ariadne (no tokenizer imports).

Convention:  u_t + 6 u u_x + u_xxx = 0  on the line (exact solutions) or a periodic box [-L/2, L/2) (solver).

  n_soliton        exact Hirota N-soliton on the line (u = 2 (log tau)_xx), soliton i: amplitude 2 k_i^2, speed 4 k_i^2
  PeriodicGrid     cell-centred grid x_j = -L/2 + L (j + 1/2) / N, spectral wavenumbers
  sample_to_grid   exact point samples at another grid's cell centres (Fourier series evaluation); `resample` is
                   instead a projection onto fewer modes (differs from point samples for non-band-limited data)
  solve            ETDRK4 pseudo-spectral integrator (Kassam & Trefethen 2005), 2/3 dealiasing, outputs at given times
  charges          I1 = int u, I2 = int u^2, I3 = int (u^3 - u_x^2 / 2) (spectral u_x; rectangle rule = exact for
                   band-limited periodic data)
  lax_eigenvalues  eigenvalues of the Schroedinger operator L = -d^2/dx^2 - u (spectral, periodic): each soliton of
                   amplitude 2 k^2 is a bound state at -k^2; the spectrum is invariant under KdV evolution
  find_solitons    local maxima above a threshold, sub-grid position by parabolic fit (periodic)
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

EQUATION = "u_t + 6 u u_x + u_xxx = 0"


# ──────────────────────────────────────────────────────────────────────────────
# exact solutions on the line
# ──────────────────────────────────────────────────────────────────────────────
def n_soliton(x, t, kappas, x0s):
    """Hirota N-soliton: tau = sum_S c_S exp(sum_{i in S} eta_i), eta_i = 2 k_i (x - 4 k_i^2 t - x_i),
    c_S = prod_{i<j in S} ((k_i - k_j)/(k_i + k_j))^2, u = 2 (log tau)_xx. tau_x, tau_xx are exact sums
    (d/dx exp(sum eta) = K_S exp, K_S = sum 2 k_i); exponents are max-shifted for stability."""
    k = np.asarray(kappas, np.float64)
    xs = np.asarray(x0s, np.float64)
    n = len(k)
    terms = []
    for r in range(n + 1):
        for S in itertools.combinations(range(n), r):
            logc = sum(2 * math.log(abs(k[i] - k[j]) / (k[i] + k[j])) for i, j in itertools.combinations(S, 2))
            E = sum(2 * k[i] * (x - 4 * k[i] ** 2 * t - xs[i]) for i in S) if S else np.zeros_like(x)
            terms.append((E + logc, float(sum(2 * k[i] for i in S))))
    M = np.max([e for e, _ in terms], axis=0)
    tau = sum(np.exp(e - M) for e, _ in terms)
    tx = sum(K * np.exp(e - M) for e, K in terms)
    txx = sum(K * K * np.exp(e - M) for e, K in terms)
    return 2 * (txx / tau - (tx / tau) ** 2)


# ──────────────────────────────────────────────────────────────────────────────
# periodic grid, derivatives, solver
# ──────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class PeriodicGrid:
    L: float
    N: int

    @property
    def dx(self):
        return self.L / self.N

    @property
    def x(self):
        return -self.L / 2 + self.L * (np.arange(self.N) + 0.5) / self.N

    @property
    def k(self):
        return 2 * math.pi / self.L * np.fft.fftfreq(self.N, 1.0 / self.N)


def derivative(u, L, order=1):
    """Spectral derivative of periodic samples along the last axis (Nyquist mode zeroed for odd orders)."""
    u = np.asarray(u, np.float64)
    N = u.shape[-1]
    k = 2 * math.pi / L * np.fft.fftfreq(N, 1.0 / N)
    if order % 2 == 1 and N % 2 == 0:
        k = k.copy()
        k[N // 2] = 0.0
    return np.fft.ifft((1j * k) ** order * np.fft.fft(u, axis=-1), axis=-1).real


def resample(u, N_out, axis=-1):
    """Exact Fourier resampling of periodic cell-centred samples to N_out points (same domain, cell centres)."""
    u = np.asarray(u, np.float64)
    N = u.shape[axis]
    if N_out == N:
        return u.copy()
    U = np.fft.fft(u, axis=axis)
    # cell-centred grids x_j = x0 + j L / N, x0 = -L/2 + L / (2N): coefficient c_m = FFT[m] exp(-i k_m x0) / N;
    # the common -L/2 part gives (-1)^m on both grids and cancels, the half-cell parts are applied here
    k = np.fft.fftfreq(N, 1.0 / N)
    shape = [1] * u.ndim
    shape[axis] = N
    U = U * np.exp(-1j * math.pi * k / N).reshape(shape)             # physical coefficients: x0 = -L/2 + L/(2N)
    m = min(N, N_out) // 2
    out_shape = list(u.shape)
    out_shape[axis] = N_out
    V = np.zeros(out_shape, np.complex128)
    sl = [slice(None)] * u.ndim
    sl[axis] = slice(0, m)
    V[tuple(sl)] = np.take(U, range(0, m), axis=axis)
    sl[axis] = slice(N_out - m + 1, N_out)
    V[tuple(sl)] = np.take(U, range(N - m + 1, N), axis=axis)
    ko = np.fft.fftfreq(N_out, 1.0 / N_out)
    shape[axis] = N_out
    V = V * np.exp(1j * math.pi * ko / N_out).reshape(shape)          # evaluate at the output cell centres
    return np.fft.ifft(V, axis=axis).real * (N_out / N)


def fourier_eval(u, L, x_new):
    """Evaluate the full Fourier series of periodic cell-centred samples u (..., N) at arbitrary points x_new:
    exact interpolation of the band-limited representation (point samples, not a projection onto fewer modes)."""
    u = np.asarray(u, np.float64)
    N = u.shape[-1]
    g = PeriodicGrid(L, N)
    c = np.fft.fft(u, axis=-1) * np.exp(-1j * g.k * g.x[0]) / N       # c_m with u(x) = sum_m c_m exp(i k_m x)
    if N % 2 == 0:
        c[..., N // 2] *= 0.5                                         # split the Nyquist mode symmetrically
        extra = c[..., N // 2:N // 2 + 1]
        k = np.concatenate([g.k, [-g.k[N // 2]]])
        c = np.concatenate([c, extra], axis=-1)
    else:
        k = g.k
    phase = np.exp(1j * np.outer(np.asarray(x_new, np.float64), k))   # (M, N')
    return (c @ phase.T).real


def sample_to_grid(u, L, N_out):
    """Point samples of the band-limited periodic function at the N_out cell centres of the same box."""
    return fourier_eval(u, L, PeriodicGrid(L, N_out).x)


def _etdrk4_coeffs(Lop, h, M=64):
    """Kassam-Trefethen contour-integral evaluation of the ETDRK4 phi-functions (stable for small h * Lop).
    The contour is the FULL circle (M points) around each h*Lop and the means stay COMPLEX: KdV's linear operator
    i k^3 is imaginary (the published real(...) shortcut is valid only for real operators)."""
    E, E2 = np.exp(h * Lop), np.exp(h * Lop / 2)
    r = np.exp(2j * math.pi * (np.arange(1, M + 1) - 0.5) / M)
    LR = h * Lop[:, None] + r[None, :]
    Q = h * np.mean((np.exp(LR / 2) - 1) / LR, axis=1)
    f1 = h * np.mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR ** 2)) / LR ** 3, axis=1)
    f2 = h * np.mean((2 + LR + np.exp(LR) * (-2 + LR)) / LR ** 3, axis=1)
    f3 = h * np.mean((-4 - 3 * LR - LR ** 2 + np.exp(LR) * (4 - LR)) / LR ** 3, axis=1)
    return E, E2, Q, f1, f2, f3


def solve(u0, L, t_out, dt=1e-3):
    """Integrate u_t = -u_xxx - 3 (u^2)_x on [-L/2, L/2) from u0 (N samples at the cell centres) and return u at
    the times t_out (increasing, >= 0), shape (len(t_out), N). Fixed step dt (reduced so every output is hit)."""
    u0 = np.asarray(u0, np.float64)
    N = u0.size
    g = PeriodicGrid(L, N)
    k = g.k
    Lop = 1j * k ** 3                                                 # -d^3/dx^3 -> -(ik)^3 = i k^3
    g_nl = -3j * k                                                    # -3 d/dx in Fourier
    dealias = np.abs(np.fft.fftfreq(N, 1.0 / N)) < N / 3
    t_out = np.asarray(t_out, np.float64)
    out = np.empty((len(t_out), N))
    v = np.fft.fft(u0)
    t = 0.0
    cache = {}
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

            def Nl(w):                                        # 2/3 rule on the input AND the product
                return g_nl * dealias * np.fft.fft(np.fft.ifft(w * dealias).real ** 2)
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


# ──────────────────────────────────────────────────────────────────────────────
# diagnostics
# ──────────────────────────────────────────────────────────────────────────────
def charges(u, L):
    """(I1, I2, I3) per row of u (..., N) on the periodic box of length L."""
    u = np.asarray(u, np.float64)
    dx = L / u.shape[-1]
    ux = derivative(u, L, 1)
    return np.stack([u.sum(-1) * dx, (u * u).sum(-1) * dx, (u ** 3 - 0.5 * ux * ux).sum(-1) * dx], -1)


def lax_eigenvalues(u, L):
    """Sorted eigenvalues of -d^2/dx^2 - u on the periodic box (spectral second-derivative matrix)."""
    u = np.asarray(u, np.float64)
    N = u.size
    k = 2 * math.pi / L * np.fft.fftfreq(N, 1.0 / N)
    F = np.fft.fft(np.eye(N), axis=0)
    D2 = np.fft.ifft((-(k ** 2))[:, None] * F, axis=0).real          # spectral d^2/dx^2 as a matrix
    H = -D2 - np.diag(u)
    return np.linalg.eigvalsh(0.5 * (H + H.T))


def bound_state_kappas(u, L, threshold=1e-3):
    """kappa_n = sqrt(-lambda_n) for the negative Lax eigenvalues below -threshold, descending."""
    lam = lax_eigenvalues(u, L)
    return np.sort(np.sqrt(-lam[lam < -threshold]))[::-1]


def find_solitons(u, L, min_height):
    """Local maxima of a periodic profile above min_height -> [(position, height)], parabolic sub-grid refinement."""
    u = np.asarray(u, np.float64)
    N = u.size
    g = PeriodicGrid(L, N)
    left, right = np.roll(u, 1), np.roll(u, -1)
    idx = np.flatnonzero((u > left) & (u >= right) & (u >= min_height))
    out = []
    for i in idx:
        a, b, c = u[i - 1], u[i], u[(i + 1) % N]
        den = a - 2 * b + c
        off = 0.5 * (a - c) / den if den != 0 else 0.0
        pos = (g.x[i] + off * g.dx + L / 2) % L - L / 2
        out.append((float(pos), float(b - 0.25 * (a - c) * off)))
    return sorted(out, key=lambda p: -p[1])
