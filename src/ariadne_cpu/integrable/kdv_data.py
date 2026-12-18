"""KdV trajectories on the 128-point window grid (assumptions P2-P5 in docs/physics_assumptions.md).

A trajectory is u[x, t] on the periodic box [-L/2, L/2) at the 128 cell centres, sampled at rows t_m = (m + 1/2) dt
(the same cell-centred convention as Ariadne's grid axis), from the ETDRK4 solution on 512 points.
Initial conditions (seeded):
  soliton  N in {1, 2, 3} sech^2 solitons (kappa in [0.45, 1.05], centres spread over the box), each summed over its
           periodic images so the profile is smooth and periodic (well-separated solitons: ~ the N-soliton state)
  bumps    1-3 positive Gaussian bumps (amplitude 0.3-1.2, width 0.8-2.5): break up into solitons + radiation
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from ariadne_cpu.physics import kdv

L, N_GRID, N_FINE, DT_ROW, DT_SOLVER = 40.0, 128, 512, 0.05, 5e-3   # solver dt: see docs P4


@dataclass
class Trajectory:
    u: np.ndarray                 # (128, n_rows) float64: axis 0 = x, axis 1 = t
    t: np.ndarray                 # (n_rows,) row times
    kind: str
    params: dict = field(default_factory=dict)
    seed: tuple = ()

    @property
    def L(self):
        return L


def _rng(*key):
    h = int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:8], "little")
    return np.random.default_rng(h)


def initial_condition(kind, rng, x):
    if kind == "soliton":
        n = int(rng.integers(1, 4))
        ks = np.sort(rng.uniform(0.45, 1.05, n))[::-1]
        while n > 1 and np.min(np.abs(np.diff(ks))) < 0.1:
            ks = np.sort(rng.uniform(0.45, 1.05, n))[::-1]
        centres = -L / 2 + L * (np.arange(n) + rng.uniform(0.25, 0.75, n)) / n
        u = np.zeros_like(x)
        for k, c in zip(ks, centres, strict=True):                    # periodic: sum over images (smooth on the box)
            for m in (-2, -1, 0, 1, 2):
                u += 2 * k * k / np.cosh(k * (x - c + m * L)) ** 2
        return u, dict(kappas=ks.tolist(), centres=centres.tolist())
    if kind == "bumps":
        n = int(rng.integers(1, 4))
        a, w = rng.uniform(0.3, 1.2, n), rng.uniform(0.8, 2.5, n)
        c = rng.uniform(-L / 2, L / 2, n)
        u = np.zeros_like(x)
        for ai, wi, ci in zip(a, w, c, strict=True):
            d = (x - ci + L / 2) % L - L / 2                          # periodic distance
            u += ai * np.exp(-0.5 * (d / wi) ** 2)
        return u, dict(amplitudes=a.tolist(), widths=w.tolist(), centres=c.tolist())
    raise ValueError(kind)


def trajectory(kind, split, index, n_rows=512) -> Trajectory:
    rng = _rng("kdv", kind, split, index)
    fine = kdv.PeriodicGrid(L, N_FINE)
    u0, params = initial_condition(kind, rng, fine.x)
    t = (np.arange(n_rows) + 0.5) * DT_ROW
    uf = kdv.solve(u0, L, t, dt=DT_SOLVER)                            # (n_rows, 512)
    u = kdv.sample_to_grid(uf, L, N_GRID).T                           # (128, n_rows)
    return Trajectory(u=u, t=t, kind=kind, params=params, seed=("kdv", kind, split, index))
