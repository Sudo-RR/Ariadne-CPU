"""Window-level spectral-curve quantities for the pre-registered study (docs/curve_hypothesis.md).

Every 128 x 128 KdV window (axis 0 = x, one full period; axis 1 = t) is probed on 32 rows: the 4 rows of each of
the 8 time blocks bj in BLOCKS (so patch-level targets exist for whole patches). Per row:
  q(lam) = arccosh(Delta / 2) / L on LAM = LAM_B (bound region) + LAM_C (continuum), from the Magnus monodromy;
  band edges (Hill matrices) -> bound-state kappas (centre < -DELTA_B, at most K_MAX) and the first N_GAPS gap
  widths with lower edge >= -DELTA_B.
Pilot-fixed choices (docs/curve_hypothesis.md, Section 5): DELTA_B, N_GAPS, LAM_B, LAM_C.

Patch level (L2): the interaction-picture residual R_p = F(lam)^-1 T_p(lam) - I of each patch's transfer matrix,
F the free (u = 0) transfer across one patch; T_p = F (I + R_p) and M = T_31 ... T_0 is exact.
"""
from __future__ import annotations

import numpy as np

from ariadne_cpu.physics import kdv
from ariadne_cpu.physics import spectral as sp

L, N_PATCH, W = 40.0, 32, 128
H_PATCH = L / N_PATCH
DELTA_B, N_GAPS, K_MAX = 0.01, 8, 4
LAM_B = np.linspace(-1.6, -0.02, 32)
LAM_C = np.linspace(0.01, 4.0, 32)
LAM = np.concatenate([LAM_B, LAM_C])
BLOCKS = np.arange(1, 32, 4)
ROWS = (BLOCKS[:, None] * 4 + np.arange(4)[None, :]).reshape(-1)        # 32 rows per window
N_CELLS = 1024


def row_curves(u_rows, lam=LAM, n_cells=N_CELLS):
    """u_rows (n, N) physical samples on the cell-centred grid -> dict(q (n, n_lam) complex, kappas (n, K_MAX)
    descending, nan-padded; n_bound (n,); gaps (n, N_GAPS) nan-padded)."""
    u_rows = np.asarray(u_rows, np.float64)
    n = u_rows.shape[0]
    D = sp.discriminant(u_rows, L, lam, n_cells=n_cells)
    q = sp.quasi_momentum(D, L)
    kap = np.full((n, K_MAX), np.nan)
    gaps = np.full((n, N_GAPS), np.nan)
    nb = np.zeros(n, np.int64)
    for i in range(n):
        e, _ = sp.hill_edges(u_rows[i], L)
        c = sp.curve_coordinates(e, DELTA_B, N_GAPS)
        k = c["kappas"][:K_MAX]
        kap[i, :len(k)] = k
        nb[i] = len(c["kappas"])
        gaps[i, :len(c["gaps"])] = c["gaps"]
    return dict(q=q, kappas=kap, n_bound=nb, gaps=gaps)


def free_transfer(lam, h=H_PATCH):
    lam = np.asarray(lam, np.float64)
    C, S = sp._cs(-lam * h * h)                                          # s^2 = -lam h^2 for u = 0
    return np.stack([np.stack([C, S * h], -1), np.stack([-lam * S * h, C], -1)], -2)


def free_inverse(lam, h=H_PATCH):
    F = free_transfer(lam, h)
    return np.stack([np.stack([F[..., 1, 1], -F[..., 0, 1]], -1), np.stack([-F[..., 1, 0], F[..., 0, 0]], -1)], -2)


def patch_residuals(u_rows, lam=LAM, cells_per_patch=N_CELLS // N_PATCH):
    """(n, N) -> R (n, 32, n_lam, 2, 2) with T_p = F (I + R_p)."""
    T = sp.patch_transfers(u_rows, L, lam, n_patches=N_PATCH, cells_per_patch=cells_per_patch)
    return free_inverse(lam) @ T - np.eye(2)


def compose(R, lam=LAM):
    """R (..., 32, n_lam, 2, 2) -> q (..., n_lam): T_p = F (I + R_p), projected to det 1, ordered product."""
    T = free_transfer(lam) @ (np.eye(2) + R)
    det = T[..., 0, 0] * T[..., 1, 1] - T[..., 0, 1] * T[..., 1, 0]
    T = T / np.sqrt(np.abs(det))[..., None, None]
    M = sp.ordered_product(T)
    return sp.quasi_momentum(M[..., 0, 0] + M[..., 1, 1], L)


def fine_rows(family, eps, split, index, rows_abs, dt=None):
    """True field on the 256-point solver grid at absolute row indices (re-solved, deterministic)."""
    from ariadne_cpu.integrable import probe_data as pd
    from ariadne_cpu.physics import kdv_bbm as kb
    params = pd.draw(family, split, index)
    n_rows = pd.FAMILIES[family] * pd.W
    fine = kdv.PeriodicGrid(pd.L, pd.N_FINE)
    t = (np.arange(n_rows) + 0.5) * pd.DT_ROW
    dt = pd.solver_dt(split) if dt is None else dt
    uf = kb.solve(pd.initial_condition(params, eps, fine.x), pd.L, t, eps, dt=dt)
    return uf[np.asarray(rows_abs)], uf


def window_rows_abs(n_windows):
    return (np.arange(n_windows)[:, None] * W + ROWS[None, :]).reshape(-1)
