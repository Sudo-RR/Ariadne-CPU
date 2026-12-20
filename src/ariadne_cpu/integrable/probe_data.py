"""Trajectories for probing integrable structure: KdV (eps = 0) and the KdV-BBM controls (eps > 0), PAIRED across eps.

Every (family, split, index) has one seeded initial-condition draw shared by all eps (solitary waves use the profile
of the eps in question, with the same kappa and position), so eps-comparisons are paired. Fields live on the
128-point window grid of the box [-L/2, L/2), rows t_m = (m + 1/2) dt (as `kdv_data`), solved on 256 points.

Families
  single  one solitary wave, kappa ~ U[0.5, 1.2]                                               3 windows (H1)
  pair    overtaking pair, kappa1 ~ U[0.95, 1.2], kappa2 ~ U[0.5, 0.7], relative speed in [1.6, 2.6]; the slow wave
          starts 30 ahead (periodic), so window 0 is separated and the first collision falls in windows 1-2;
          2-3 collisions per trajectory                                                          8 windows (H2, H3)
  mixed   half: 2-3 solitary waves (kappa ~ U[0.5, 1.2], spacing >= 0.1 in kappa), half: 1-3 Gaussian bumps that
          break up into solitary waves + radiation                                               6 windows (H3)

Solver step: DT_SOLVER, except splits named "spectral*" (the spectral-curve study, docs/curve_hypothesis.md,
Deviation 1), which are solved at DT_SOLVER_SPECTRAL so that KdV band edges are conserved to ~1e-7 relative. The split
name fixes the step, so cached fields can never mix the two.

Counterfactual (pair family): in each window, two eps-solitary waves are fitted to the centre row and translated
freely over the window: the ideal-elastic, radiation-free twin of that window. A window is "separated" if the two
waves stay >= D_SEP apart (periodic distance) over the whole window; only separated windows get a counterfactual.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from ariadne_cpu.physics import kdv
from ariadne_cpu.physics import kdv_bbm as kb

L, N_GRID, N_FINE, DT_ROW, DT_SOLVER, W = 40.0, 128, 256, 0.05, 5e-3, 128
EPS = (0.0, 0.05, 0.2, 0.5, 0.9)
FAMILIES = {"single": 3, "pair": 8, "mixed": 6}
DT_SOLVER_SPECTRAL = 1e-3
D_SEP = 8.0
PAIR_D0 = 30.0


@dataclass
class ProbeTrajectory:
    u: np.ndarray                 # (128, n_rows) float64, axis 0 = x, axis 1 = t
    t: np.ndarray                 # (n_rows,)
    family: str
    eps: float
    split: str
    index: int
    params: dict = field(default_factory=dict)

    @property
    def n_windows(self):
        return self.u.shape[1] // W


def _rng(*key):
    h = int.from_bytes(hashlib.sha256(repr(("probe",) + key).encode()).digest()[:8], "little")
    return np.random.default_rng(h)


def solver_dt(split) -> float:
    return DT_SOLVER_SPECTRAL if split.startswith("spectral") else DT_SOLVER


def draw(family, split, index) -> dict:
    """The eps-independent initial-condition parameters."""
    rng = _rng(family, split, index)
    if family == "single":
        return dict(kind="solitary", kappas=[float(rng.uniform(0.5, 1.2))], x0s=[float(rng.uniform(-L / 2, L / 2))])
    if family == "pair":
        while True:
            k1, k2 = float(rng.uniform(0.95, 1.2)), float(rng.uniform(0.5, 0.7))
            dc = 4 * (k1 * k1 - k2 * k2)
            if 1.6 <= dc <= 2.6:
                break
        x1 = float(rng.uniform(-L / 2, L / 2))
        x2 = (x1 + PAIR_D0 + L / 2) % L - L / 2
        return dict(kind="solitary", kappas=[k1, k2], x0s=[x1, x2])
    if family == "mixed":
        if rng.uniform() < 0.5:
            n = int(rng.integers(2, 4))
            while True:
                ks = np.sort(rng.uniform(0.5, 1.2, n))[::-1]
                if np.min(np.abs(np.diff(ks))) >= 0.1:
                    break
            xs = -L / 2 + L * (np.arange(n) + rng.uniform(0.3, 0.7, n)) / n
            return dict(kind="solitary", kappas=ks.tolist(), x0s=xs.tolist())
        n = int(rng.integers(1, 4))
        return dict(kind="bumps", amplitudes=rng.uniform(0.3, 1.2, n).tolist(),
                    widths=rng.uniform(0.8, 2.5, n).tolist(), centres=rng.uniform(-L / 2, L / 2, n).tolist())
    raise ValueError(family)


def initial_condition(params, eps, x):
    if params["kind"] == "solitary":
        return sum(kb.solitary(x, k, eps, x0, L) for k, x0 in zip(params["kappas"], params["x0s"], strict=True))
    u = np.zeros_like(x)
    for a, w, c in zip(params["amplitudes"], params["widths"], params["centres"], strict=True):
        d = (x - c + L / 2) % L - L / 2
        u += a * np.exp(-0.5 * (d / w) ** 2)
    return u


def trajectory(family, eps, split, index) -> ProbeTrajectory:
    params = draw(family, split, index)
    n_rows = FAMILIES[family] * W
    fine = kdv.PeriodicGrid(L, N_FINE)
    t = (np.arange(n_rows) + 0.5) * DT_ROW
    uf = kb.solve(initial_condition(params, eps, fine.x), L, t, eps, dt=solver_dt(split))
    u = kdv.sample_to_grid(uf, L, N_GRID).T
    return ProbeTrajectory(u=u, t=t, family=family, eps=float(eps), split=split, index=index, params=params)


def windows(tr: ProbeTrajectory):
    return [tr.u[:, k * W:(k + 1) * W] for k in range(tr.n_windows)]


def _pdist(a, b):
    return np.abs((np.asarray(a) - np.asarray(b) + L / 2) % L - L / 2)


def counterfactual(tr: ProbeTrajectory, k: int):
    """Ideal-elastic twin of window k of a pair trajectory, or None if the window is not separated or the fit fails.
    Returns (V (128, 128), info) with the fitted kappas / positions at the centre row and the minimum separation."""
    x = kdv.PeriodicGrid(L, N_GRID).x
    rows = slice(k * W, (k + 1) * W)
    tw = tr.t[rows]
    tc = tw[W // 2]
    try:
        kap, pos, _ = kb.fit_solitary_waves(tr.u[:, k * W + W // 2], L, tr.eps, 2, x=x)
    except (ValueError, RuntimeError):
        return None, dict(reason="fit")
    if not ((0.4 < kap) & (kap < 1.4)).all():
        return None, dict(reason="kappa")
    c = kb.speed(kap)
    p = [(pos[i] + c[i] * (tw - tc) + L / 2) % L - L / 2 for i in range(2)]
    dmin = float(_pdist(p[0], p[1]).min())
    info = dict(kappas=kap.tolist(), positions=pos.tolist(), t_centre=float(tc), d_min=dmin)
    if dmin < D_SEP:
        return None, dict(info, reason="overlap")
    V = sum(kb.solitary(x[:, None], kap[i], tr.eps, pos[i], L, t=tw[None, :] - tc) for i in range(2))
    return V, info


def soliton_paths(params, eps, t):
    """Free-motion positions x_i(t) (periodic) of the solitary waves of a 'solitary' IC (exact for one wave; for
    several waves only between collisions, up to phase shifts)."""
    return [(x0 + float(kb.speed(k)) * np.asarray(t) + L / 2) % L - L / 2
            for k, x0 in zip(params["kappas"], params["x0s"], strict=True)]


def widths(params, eps):
    return [1.0 / float(kb.beta(k, eps)) for k in params["kappas"]]


def window_centre_x():
    """x of each of the 32 patch rows (patch bi covers grid cells 4 bi .. 4 bi + 3)."""
    x = kdv.PeriodicGrid(L, N_GRID).x
    return x.reshape(32, 4).mean(1)


def patch_times(t_window):
    return np.asarray(t_window).reshape(32, 4).mean(1)


def lax_kappas(row, threshold=1e-3):
    return kdv.bound_state_kappas(row, L, threshold)


def kdv_densities(u):
    """KdV conserved densities T1..T4 per row of u (..., N) integrated over x (convention u_t + 6uu_x + u_xxx = 0)."""
    u = np.asarray(u, np.float64)
    dx = L / u.shape[-1]
    ux, uxx = kdv.derivative(u, L, 1), kdv.derivative(u, L, 2)
    return np.stack([u.sum(-1), (u * u).sum(-1), (u ** 3 - 0.5 * ux * ux).sum(-1),
                     (u ** 4 - 2 * u * ux * ux + 0.2 * uxx * uxx).sum(-1)], -1) * dx
