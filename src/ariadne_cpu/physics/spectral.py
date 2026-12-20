"""Spectral curve of the KdV Lax operator on a periodic box. Independent of Ariadne (no tokenizer imports).

Conventions (as `kdv`): u_t + 6 u u_x + u_xxx = 0 on [-L/2, L/2), cell-centred samples, Lax operator
L = -d^2/dx^2 - u. The eigenvalue problem L psi = lam psi as a first-order system Y' = A Y,

    A(x, lam) = [[0, 1], [-(u(x) + lam), 0]],        Y = (psi, psi'),

has monodromy M(lam) = P exp int A dx over one period, discriminant Delta(lam) = tr M(lam) = 2 cos(p(lam) L) and
spectral curve mu^2 = Delta^2 - 4, whose branch points are the band edges (Delta = +2: periodic eigenvalues,
Delta = -2: antiperiodic). M factorises over any partition of the period into intervals, M = T_n ... T_1 with
T_j the transfer matrix across interval j; `patch_transfers` returns those factors for Ariadne's 4-sample patches.

Numerics
- Transfer matrices: 4th-order Magnus with two Gauss points per cell. For A_i = [[0, 1], [-w_i, 0]],
  w_i = u(x_i) + lam, the Magnus exponent is Omega = [[a, h], [-h (w_1 + w_2)/2, -a]], a = sqrt(3)/12 h^2 (u_2 - u_1)
  (lam cancels in the commutator), and exp(Omega) = C(s^2) I + S(s^2) Omega with s^2 = a^2 - h^2 (w_1 + w_2)/2,
  C = cosh sqrt, S = sinh sqrt / sqrt (cos / sinc for s^2 < 0). u between samples: exact Fourier interpolation of
  the band-limited samples (`kdv.fourier_eval`).
- Band edges: eigenvalues of the Hill matrices H_mn = (k_m + theta)^2 delta_mn - c_{m-n} in the Fourier basis,
  theta = 0 (periodic) and pi / L (antiperiodic), modes |m| <= N/4 so every c_{m-n} needed is resolved by N samples.
- In a gap |Delta| grows like exp(kappa L); the quasi-momentum q = arccosh(Delta / 2) / L (`quasi_momentum`) is the
  well-conditioned coordinate. Inside a band of width ~exp(-kappa L) (a soliton) Delta is not resolvable in float64;
  such bands are reported by their Hill eigenvalues only.
"""
from __future__ import annotations

import math

import numpy as np

from ariadne_cpu.physics.kdv import PeriodicGrid, fourier_eval

_G = (0.5 - math.sqrt(3) / 6, 0.5 + math.sqrt(3) / 6)
_A = math.sqrt(3) / 12


def _cs(s2):
    """C(s2) = cosh(sqrt s2), S(s2) = sinh(sqrt s2) / sqrt s2, real for real s2 of either sign."""
    pos = s2 >= 0
    r = np.sqrt(np.abs(s2))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        C = np.where(pos, np.cosh(r), np.cos(r))
        S = np.where(r > 1e-8, np.where(pos, np.sinh(r), np.sin(r)) / np.where(r > 1e-8, r, 1.0), 1.0 + s2 / 6)
    return C, S


def cell_exponential(h, u1, u2, lam):
    """exp(Omega) for one cell; u1, u2 (...,) Gauss-point values, lam (n_lam,) -> (..., n_lam, 2, 2)."""
    u1 = np.asarray(u1, np.float64)[..., None]
    u2 = np.asarray(u2, np.float64)[..., None]
    lam = np.asarray(lam, np.float64)
    wbar = 0.5 * (u1 + u2) + lam
    a = _A * h * h * (u2 - u1) * np.ones_like(wbar)
    b = h * np.ones_like(wbar)
    c = -h * wbar
    C, S = _cs(a * a + b * c)
    return np.stack([np.stack([C + S * a, S * b], -1), np.stack([S * c, C - S * a], -1)], -2)


def _gauss_values(u, L, n_cells, x_start):
    h = L / n_cells
    x0 = x_start + h * np.arange(n_cells)
    xs = np.stack([x0 + _G[0] * h, x0 + _G[1] * h], -1).reshape(-1)
    v = fourier_eval(u, L, xs)                                           # (..., 2 n_cells)
    return h, v[..., 0::2], v[..., 1::2]


def patch_transfers(u, L, lam, n_patches=32, cells_per_patch=32, x_start=None):
    """Transfer matrices T_p(lam) across n_patches equal intervals starting at x_start (default -L/2):
    u (..., N) -> (..., n_patches, n_lam, 2, 2), with M = T_{n-1} ... T_0."""
    u = np.asarray(u, np.float64)
    x_start = -L / 2 if x_start is None else x_start
    h, g1, g2 = _gauss_values(u, L, n_patches * cells_per_patch, x_start)
    lam = np.atleast_1d(np.asarray(lam, np.float64))
    shp = u.shape[:-1] + (n_patches, cells_per_patch)
    g1, g2 = g1.reshape(shp), g2.reshape(shp)
    T = np.broadcast_to(np.eye(2), shp[:-1] + (lam.size, 2, 2)).copy()
    for j in range(cells_per_patch):
        T = cell_exponential(h, g1[..., j], g2[..., j], lam) @ T
    return T


def ordered_product(T):
    """M = T_{n-1} ... T_0 for factors stacked on axis -4: (..., n, n_lam, 2, 2) -> (..., n_lam, 2, 2)."""
    M = T[..., 0, :, :, :]
    for p in range(1, T.shape[-4]):
        M = T[..., p, :, :, :] @ M
    return M


def monodromy(u, L, lam, n_cells=1024):
    """Monodromy over one period starting at -L/2: (..., N) -> (..., n_lam, 2, 2)."""
    return ordered_product(patch_transfers(u, L, lam, n_patches=32, cells_per_patch=max(1, n_cells // 32)))


def discriminant(u, L, lam, n_cells=1024):
    M = monodromy(u, L, lam, n_cells)
    return M[..., 0, 0] + M[..., 1, 1]


def quasi_momentum(delta, L):
    """q = arccosh(Delta / 2) / L on the principal branch: real >= 0 in gaps with Delta > 2, pure imaginary in
    [0, i pi / L] in bands, Re >= 0 + i pi / L in gaps with Delta < -2. Returns complex."""
    d = np.asarray(delta, np.float64) / 2
    return np.arccosh(d.astype(np.complex128)) / L


def lyapunov(delta, L):
    """Lyapunov exponent gamma = Re q >= 0 (zero inside bands)."""
    return quasi_momentum(delta, L).real


def _coefficients(u, L):
    u = np.asarray(u, np.float64)
    N = u.shape[-1]
    g = PeriodicGrid(L, N)
    c = np.fft.fft(u, axis=-1) * np.exp(-1j * g.k * g.x[0]) / N        # u(x) = sum_m c_m exp(i k_m x)
    return c, N


def hill_edges(u, L, n_modes=None):
    """Band edges (periodic and antiperiodic eigenvalues of L), sorted ascending, and a flag array that is +1 for
    periodic, -1 for antiperiodic. u (N,) or (..., N); n_modes = M uses Fourier modes |m| <= M (default N // 4)."""
    c, N = _coefficients(u, L)
    M = N // 4 if n_modes is None else int(n_modes)
    if 2 * M > N // 2:
        raise ValueError("n_modes too large for the sample count")
    m = np.arange(-M, M + 1)
    d = m[:, None] - m[None, :]
    cd = c[..., d % N]                                                  # c_{m-n}, (..., 2M+1, 2M+1)
    if N % 2 == 0:
        ny = np.abs(d) == N // 2
        if ny.any():                                                    # split the Nyquist mode symmetrically
            cd = np.where(ny, 0.5 * c[..., N // 2][..., None, None], cd)
    out, flags = [], []
    for theta, flag in ((0.0, 1), (math.pi / L, -1)):
        k = 2 * math.pi / L * m + theta
        H = np.diag(k * k) - cd
        out.append(np.linalg.eigvalsh(0.5 * (H + np.conj(np.swapaxes(H, -1, -2)))))
        flags.append(np.full(2 * M + 1, flag))
    e = np.concatenate(out, -1)
    f = np.concatenate(flags)
    order = np.argsort(e, axis=-1)
    return np.take_along_axis(e, order, -1), f[order]


def curve_coordinates(edges, delta_b=0.01, n_gaps=8):
    """From sorted band edges l_0 <= l_1 <= ...: bands [l_{2j}, l_{2j+1}], gaps (l_{2j-1}, l_{2j}).
    Returns dict(kappas: sqrt(-centre) of bands with centre < -delta_b, descending; gaps: widths of the first
    n_gaps gaps whose lower edge is >= -delta_b; gap_centres)."""
    e = np.asarray(edges, np.float64)
    bands = np.stack([e[0::2][: len(e) // 2], e[1::2][: len(e) // 2]], -1)
    centres = bands.mean(-1)
    kappas = np.sort(np.sqrt(-centres[centres < -delta_b]))[::-1]
    lo, hi = e[1:-1:2], e[2::2]
    n = min(len(lo), len(hi))
    lo, hi = lo[:n], hi[:n]
    keep = lo >= -delta_b
    return dict(kappas=kappas, gaps=(hi - lo)[keep][:n_gaps], gap_centres=(0.5 * (hi + lo))[keep][:n_gaps])
