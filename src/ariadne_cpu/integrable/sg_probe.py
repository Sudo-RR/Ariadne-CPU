"""Window-level sine-Gordon spectral quantities for SC4 of the spectral-curve study (docs/curve_hypothesis.md).

The tokenised observable is chi = -cos(phi / 2) (sine-Gordon) or chi = phi (phi^4) (`kg_data`), so the Lax
operator must be evaluated on the field LIFTED from chi:

    cos(phi~ / 2) = -chi,  sin(phi~ / 2) = s = sqrt(1 - chi^2) >= 0      (phi~ in [0, 2 pi], chi clipped to [-1, 1])
    cos phi~ = 2 chi^2 - 1,  sin phi~ = -2 chi s,  a~ = phi~_t + phi~_x = 2 (chi_t + chi_x) s / (s^2 + ETA^2).

For a sine-Gordon field phi~ = sigma phi with sigma = sign(sin(phi / 2)), i.e. phi up to the local gauge
psi -> s3 psi wherever sigma = -1; the lift is exact (U conjugated by s3 globally, same spectrum) when sigma is
constant on a row, and differs only where phi passes through a vacuum 2 pi n with phi_t != 0 (breathers,
radiation, the instant of a kink-antikink collision). The sign is not recoverable from chi; this is a property of
the observable, measured by the `unlifted` sine-Gordon reference. ETA guards 0/0 in the vacuum and is negligible
for exact fields (|bias| <= |a| ETA^2 / s^2). For phi^4 fields the same map defines "the sine-Gordon curve of
the field" (the pre-registered control).

chi, chi_x (spectral) and chi_t (exact for the truth; 4th-order central differences along rows for decoded windows)
are band-limited and are Fourier-interpolated to the Magnus Gauss points BEFORE the pointwise lift.

Rows: as `spectral_probe` (the 4 rows of each of 8 time blocks, 32 per window). Spectral grid Z = Z_B + Z_C:
Z_B 24 points on the imaginary axis (kinks: z = (i/2) sqrt((1-v)/(1+v))) and 8 on the arc |z| = 1/2 (breathers at
rest); Z_C 32 points on the real axis, geometric about z = 1/2 (k = (z - 1/(4z))/2 = 0), the continuum.
"""
from __future__ import annotations

import math

import numpy as np

from ariadne_cpu.physics import sg_spectral as sgs
from ariadne_cpu.physics.kdv import PeriodicGrid, derivative, fourier_eval

L, N_PATCH, W, DT_ROW = 40.0, 32, 128, 0.05
H_PATCH = L / N_PATCH
ETA = 1e-3
IM_MIN, K_MAX, N_GAPS = 0.05, 8, 8
EIG_EVERY = 4                                     # eigenvalues on the first row of each probed block
Z_B = np.concatenate([1j * np.linspace(0.15, 1.6, 24), 0.5 * np.exp(1j * np.linspace(0.15, math.pi / 2 - 0.1, 8))])
Z_C = np.geomspace(0.05, 5.0, 32).astype(np.complex128)
Z = np.concatenate([Z_B, Z_C])
NB = len(Z_B)
BLOCKS = np.arange(1, 32, 4)
ROWS = (BLOCKS[:, None] * 4 + np.arange(4)[None, :]).reshape(-1)
N_CELLS = 1024
_G = sgs._G


def q_canonical(delta):
    """Branch-invariant quasi-momentum (|Re w| + i |Im w|) / L, w = arccosh(Delta / 2): w and -w (and, on the real
    axis, where Delta is real up to rounding, w and conj w) describe the same Delta, and the principal branch flips
    between them when Delta crosses the real line, which would read as a spurious drift of up to 2 pi / L."""
    w = sgs.quasi_momentum(delta, L)
    return np.abs(w.real) + 1j * np.abs(w.imag)


def lift(chi, chi_x, chi_t):
    """Pointwise lift -> (cos phi~, sin phi~, a~)."""
    c = np.clip(np.asarray(chi, np.float64), -1.0, 1.0)
    s = np.sqrt(np.maximum(0.0, 1.0 - c * c))
    return 2 * c * c - 1, -2 * c * s, 2 * (np.asarray(chi_t) + np.asarray(chi_x)) * s / (s * s + ETA * ETA)


def row_fields(chi_rows, chit_rows):
    """Grid samples of (cos, sin, a) of the lifted field, for the eigenvalue solver: (n, N) each."""
    chi_rows = np.asarray(chi_rows, np.float64)
    return lift(chi_rows, derivative(chi_rows, L, 1), chit_rows)


def gauss_fields(chi_rows, chit_rows, n_cells):
    """(cos, sin, a) of the lifted field at the two Gauss points of each of n_cells cells: 2 x 3 arrays (n, n_cells)."""
    chi_rows = np.asarray(chi_rows, np.float64)
    h = L / n_cells
    x0 = -L / 2 + h * np.arange(n_cells)
    xs = np.stack([x0 + _G[0] * h, x0 + _G[1] * h], -1).reshape(-1)
    v = [fourier_eval(f, L, xs) for f in (chi_rows, derivative(chi_rows, L, 1), np.asarray(chit_rows, np.float64))]
    f1 = lift(*(w[..., 0::2] for w in v))
    f2 = lift(*(w[..., 1::2] for w in v))
    return h, f1, f2


def patch_transfers(chi_rows, chit_rows, z=Z, n_patches=N_PATCH, cells_per_patch=N_CELLS // N_PATCH):
    """(n, N) -> (n, n_patches, n_z, 2, 2)."""
    h, f1, f2 = gauss_fields(chi_rows, chit_rows, n_patches * cells_per_patch)
    z = np.atleast_1d(np.asarray(z, np.complex128))
    n = f1[0].shape[0]
    shp = (n, n_patches, cells_per_patch)
    f1 = [w.reshape(shp) for w in f1]
    f2 = [w.reshape(shp) for w in f2]
    T = np.broadcast_to(np.eye(2, dtype=np.complex128), (n, n_patches, z.size, 2, 2)).copy()
    for j in range(cells_per_patch):
        U1 = sgs.U_matrix(z, f1[0][..., j], f1[1][..., j], f1[2][..., j])
        U2 = sgs.U_matrix(z, f2[0][..., j], f2[1][..., j], f2[2][..., j])
        Om = 0.5 * h * (U1 + U2) + sgs._A * h * h * (U2 @ U1 - U1 @ U2)
        T = sgs._expm_traceless(Om) @ T
    return T


def row_spectrum(cphi, sphi, a):
    """One row's periodic/antiperiodic eigenvalues -> (bound, n_bound, gaps):
    bound  the eigenvalues with Im z > IM_MIN, with multiplicity (each line eigenvalue appears twice on the box),
           sorted by (-Im z, Re z), nan-padded to 2 K_MAX;
    gaps   radiation gaps of the continuum: eigenvalues with |Im z| < IM_MIN and Re z >= 1/2 (k >= 0), sorted by
           Re z and paired consecutively (a free continuum is doubly degenerate); widths |z_2j+1 - z_2j| of the
           first N_GAPS pairs (zero for reflectionless kinks)."""
    z, _ = sgs.eigenvalues_from_coefficients(cphi, sphi, a, L)
    z = z[np.isfinite(z)]
    b = z[z.imag > IM_MIN]
    b = b[np.lexsort((b.real, -b.imag))]
    bound = np.full(2 * K_MAX, np.nan + 0j)
    bound[:min(len(b), 2 * K_MAX)] = b[:2 * K_MAX]
    c = z[(np.abs(z.imag) < IM_MIN) & (z.real >= 0.5)]
    c = np.sort_complex(c)[: 2 * N_GAPS]
    gaps = np.full(N_GAPS, np.nan)
    m = len(c) // 2
    gaps[:m] = np.abs(c[1:2 * m:2] - c[0:2 * m:2])
    return bound, len(b), gaps


def row_curves(chi_rows, chit_rows, z=Z, n_cells=N_CELLS, eig_every=EIG_EVERY):
    """-> dict(q (n, n_z) complex for every row; eigs (n / eig_every, 2 K_MAX) complex nan-padded, n_eig, gaps for
    every eig_every-th row (the first row of each probed time block: the eigenvalue solve dominates the cost))."""
    T = patch_transfers(chi_rows, chit_rows, z, N_PATCH, n_cells // N_PATCH)
    M = sgs.ordered_product(T)
    q = q_canonical(M[..., 0, 0] + M[..., 1, 1])
    c, s, a = row_fields(np.asarray(chi_rows)[::eig_every], np.asarray(chit_rows)[::eig_every])
    n = c.shape[0]
    eigs = np.full((n, 2 * K_MAX), np.nan + 0j)
    ne = np.zeros(n, np.int64)
    gaps = np.full((n, N_GAPS), np.nan)
    for i in range(n):
        eigs[i], ne[i], gaps[i] = row_spectrum(c[i], s[i], a[i])
    return dict(q=q, eigs=eigs, n_eig=ne, gaps=gaps)


def free_transfer(z, h=H_PATCH):
    z = np.asarray(z, np.complex128)
    k = 0.5 * (z - 1.0 / (4.0 * z))                     # U_vac = diag(-i k, i k)
    F = np.zeros(z.shape + (2, 2), np.complex128)
    F[..., 0, 0] = np.exp(-1j * k * h)
    F[..., 1, 1] = np.exp(1j * k * h)
    return F


def free_inverse(z, h=H_PATCH):
    return free_transfer(z, -h)


def patch_residuals(chi_rows, chit_rows, z=Z):
    """(n, N) -> R (n, 32, n_z, 2, 2) complex with T_p = F (I + R_p)."""
    return free_inverse(z) @ patch_transfers(chi_rows, chit_rows, z) - np.eye(2)


def compose(R, z=Z):
    """R (..., 32, n_z, 2, 2) complex -> q (..., n_z): T_p = F (I + R_p), projected to det 1, ordered product."""
    T = free_transfer(z) @ (np.eye(2) + R)
    det = T[..., 0, 0] * T[..., 1, 1] - T[..., 0, 1] * T[..., 1, 0]
    T = T / np.sqrt(det)[..., None, None]
    M = sgs.ordered_product(T)
    return q_canonical(M[..., 0, 0] + M[..., 1, 1])


def time_derivative_rows(window, rows=ROWS, dt=DT_ROW):
    """4th-order central difference along axis 1 (time) of a (N, 128) window at the given rows -> (n_rows, N)."""
    w = np.asarray(window, np.float64)
    r = np.asarray(rows)
    return ((-w[:, r + 2] + 8 * w[:, r + 1] - 8 * w[:, r - 1] + w[:, r - 2]) / (12 * dt)).T


def fine_rows(family, eps, split, index, rows_abs):
    """Truth on the 256-point solver grid at absolute rows: chi, exact chi_t, and the unlifted sine-Gordon
    coefficients (cos phi, sin phi, a) (meaningful for sine-Gordon only)."""
    from ariadne_cpu.integrable import kg_data as kd
    F = kd.solve_fields(family, eps, split, index, keep_fine=True)
    th = kd.THEORY_OF[float(eps)]
    P, Pt = F["phi_fine"][rows_abs], F["phit_fine"][rows_abs]
    if th == "sg":
        chi, chit = -np.cos(P / 2), 0.5 * np.sin(P / 2) * Pt
    else:
        chi, chit = P, Pt
    a = Pt + derivative(P, L, 1)
    return dict(chi=chi, chit=chit, unlifted=(np.cos(P), np.sin(P), a), phi=P)


def window_rows_abs(n_windows):
    return (np.arange(n_windows)[:, None] * W + ROWS[None, :]).reshape(-1)


def grid(n):
    return PeriodicGrid(L, n)
