"""Trajectories for probing integrable structure in relativistic kink theories: sine-Gordon (integrable) vs phi^4.

The tokenised observable is chi = -cos(phi / 2) for sine-Gordon and chi = phi for phi^4. Under this map the
sine-Gordon kink 4 arctan exp(gamma xi) becomes exactly tanh(gamma xi), the phi^4 kink: both theories present
identical kinks (vacua -1 and +1) to the tokenizer, and only their dynamics differ. chi is also blind to the 2 pi
winding of sine-Gordon (phi and phi + 4 pi give the same chi; a pass-through leaves the inner vacuum at chi = +1).

Theories are indexed like eps in the KdV study: eps = 0.0 -> sine-Gordon, eps = 1.0 -> phi^4; initial-condition
parameters are shared (paired design), each theory using its own exact kink profiles.

Families (box L = 40, rows dt = 0.05, 128 x 128 windows as `probe_data`):
  single  kink + antikink 20 apart moving with the SAME velocity v ~ U[-0.7, 0.7] (never collide)   3 windows (H1)
  pair    kink-antikink collision, speeds +-v, v ~ U[0.2, 0.8], half-separation 7-8: SG passes through
          elastically; phi^4 bounces inelastically (radiation, shape mode) or captures into a bion
          (v below ~0.26)                                                                            8 windows (H2, H3)
  mixed   2 kink-antikink pairs with random velocities U[-0.6, 0.6]; half of them with a Gaussian bump on phi
          (amplitude 0.5-1.5, width 1.5) that sheds breathers / oscillons and radiation              6 windows (H3)
"""
from __future__ import annotations

import hashlib

import numpy as np

from ariadne_cpu.physics import klein_gordon as kg
from ariadne_cpu.physics.kdv import PeriodicGrid

L, N_GRID, N_FINE, DT_ROW, DT_SOLVER, W = 40.0, 128, 256, 0.05, 5e-3, 128
EPS = (0.0, 1.0)
THEORY_OF = {0.0: "sg", 1.0: "phi4"}
LABELS = {0.0: "sine-Gordon", 1.0: "phi^4"}
FAMILIES = {"single": 3, "pair": 8, "mixed": 6}
D_SEP = 6.0


def _rng(*key):
    h = int.from_bytes(hashlib.sha256(repr(("kg",) + key).encode()).digest()[:8], "little")
    return np.random.default_rng(h)


def draw(family, split, index) -> dict:
    rng = _rng(family, split, index)
    xc = float(rng.uniform(-L / 2, L / 2))
    if family == "single":
        v = float(rng.uniform(-0.7, 0.7))
        return dict(positions=[xc - 10.0, xc + 10.0], velocities=[v, v], bump=None)
    if family == "pair":
        v, d = float(rng.uniform(0.2, 0.8)), float(rng.uniform(7.0, 8.0))
        return dict(positions=[xc - d, xc + d], velocities=[v, -v], bump=None)
    if family == "mixed":
        gaps = rng.uniform(6.0, 12.0, 4)
        gaps *= L / gaps.sum()
        pos = (xc + np.cumsum(np.r_[0.0, gaps[:-1]]) + L / 2) % L - L / 2
        vel = rng.uniform(-0.6, 0.6, 4)
        bump = None
        if rng.uniform() < 0.5:
            bump = dict(amplitude=float(rng.uniform(0.5, 1.5)), width=1.5,
                        centre=float(pos[int(rng.integers(0, 4))] + gaps[0] / 2))
        return dict(positions=pos.tolist(), velocities=vel.tolist(), bump=bump)
    raise ValueError(family)


def observable(theory_name, phi):
    return -np.cos(np.asarray(phi) / 2.0) if theory_name == "sg" else np.asarray(phi)


def initial_state(params, theory, x):
    phi, phit = kg.kink_train(theory, x, L, params["positions"], params["velocities"])
    b = params.get("bump")
    if b:
        d = (x - b["centre"] + L / 2) % L - L / 2
        phi = phi + b["amplitude"] * np.exp(-0.5 * (d / b["width"]) ** 2)
    return phi, phit


def solve_fields(family, eps, split, index, keep_fine=False):
    """-> dict(chi, phi, phit) each (128, rows) on the window grid, params (and the 256-point solver fields
    phi_fine / phit_fine (rows, 256) if keep_fine)."""
    from ariadne_cpu.physics.kdv import sample_to_grid
    params = draw(family, split, index)
    th = kg.THEORIES[THEORY_OF[float(eps)]]
    fine = PeriodicGrid(L, N_FINE)
    n_rows = FAMILIES[family] * W
    t = (np.arange(n_rows) + 0.5) * DT_ROW
    P, Pt = kg.solve(th, *initial_state(params, th, fine.x), L, t, dt=DT_SOLVER)
    phi = sample_to_grid(P, L, N_GRID).T
    phit = sample_to_grid(Pt, L, N_GRID).T
    out = dict(chi=observable(th.name, phi), phi=phi, phit=phit, params=params, t=t)
    if keep_fine:
        out.update(phi_fine=P, phit_fine=Pt)
    return out


def fine_diagnostics(family, eps, split, index):
    """Per window: the 12 oracle densities and the charges (E, P, Q3+, Q3-), averaged over the window's rows and
    evaluated on the 256-point SOLVER grid (the 128-point tokenizer grid under-resolves contracted kinks and
    radiation for the derivative densities)."""
    F = solve_fields(family, eps, split, index, keep_fine=True)
    th = kg.THEORIES[THEORY_OF[float(eps)]]
    P, Pt = F["phi_fine"], F["phit_fine"]
    n = P.shape[0] // W
    D = np.stack([kg.densities(th, P[k * W:(k + 1) * W], Pt[k * W:(k + 1) * W], L).mean(0) for k in range(n)])
    C = np.stack([kg.charges(th, P[k * W:(k + 1) * W], Pt[k * W:(k + 1) * W], L).mean(0) for k in range(n)])
    return dict(oracle=D, charges=C)


def crossings(row):
    """Zero crossings of chi in one row: [(x, +1 up / -1 down)] (kinks are where chi crosses 0)."""
    x = PeriodicGrid(L, N_GRID).x
    dx = L / N_GRID
    out = []
    for i in range(N_GRID):
        j = (i + 1) % N_GRID
        if (row[i] < 0) != (row[j] < 0):
            s = row[i] / (row[i] - row[j])
            out.append((((x[i] + s * dx) + L / 2) % L - L / 2, 1.0 if row[j] > row[i] else -1.0))
    return out


def _pd(a, b):
    return np.abs((np.asarray(a) - np.asarray(b) + L / 2) % L - L / 2)


def free_kinks(x, t, xs, vs, orient):
    """chi of free tanh kinks (exact single-kink solutions of both theories in chi) at times t: (len(x), len(t)).
    Per time, the box is cut in the middle of the largest gap between kinks; the vacuum there is -1 if the first
    kink after the cut steps up, +1 otherwise."""
    x = np.asarray(x, np.float64)
    out = np.empty((len(x), len(t)))
    for c, tt in enumerate(np.asarray(t, np.float64)):
        p = (np.asarray(xs, np.float64) + np.asarray(vs, np.float64) * tt + L / 2) % L - L / 2
        order = np.argsort(p)
        p, v, o = p[order], np.asarray(vs, np.float64)[order], np.asarray(orient, np.float64)[order]
        gaps = np.diff(np.r_[p, p[0] + L])
        j = int(np.argmax(gaps))
        cut = p[j] + gaps[j] / 2
        xs_ = (x - cut) % L + cut
        pu = (p - cut) % L + cut
        seq = np.argsort(pu)
        col = np.full(len(x), -1.0 if o[seq[0]] > 0 else 1.0)
        for i in seq:
            g = kg.gamma(min(abs(v[i]), 0.99))
            col += o[i] * (1.0 + np.tanh(g * (xs_ - pu[i])))
        out[:, c] = col
    return out


def counterfactual(chi, k):
    """Ideal-elastic twin of window k: the two kinks tracked through the window (exactly 2 crossings in every row),
    fitted with straight worldlines, replaced by free tanh kinks. None if not separated (>= D_SEP) or not trackable."""
    rows = range(k * W, (k + 1) * W)
    tr = [crossings(chi[:, r]) for r in rows]
    if any(len(c) != 2 for c in tr):
        return None, dict(reason="count")
    t = (np.arange(k * W, (k + 1) * W) + 0.5) * DT_ROW
    tc = t[W // 2]
    up = np.unwrap(np.array([[p for p, o in c if o > 0][0] for c in tr]) * 2 * np.pi / L) * L / (2 * np.pi)
    dn = np.unwrap(np.array([[p for p, o in c if o < 0][0] for c in tr]) * 2 * np.pi / L) * L / (2 * np.pi)
    dmin = float(_pd(up, dn).min())
    if dmin < D_SEP:
        return None, dict(reason="overlap", d_min=dmin)
    fu, fd = np.polyfit(t - tc, up, 1), np.polyfit(t - tc, dn, 1)
    if max(abs(fu[0]), abs(fd[0])) >= 0.99:
        return None, dict(reason="speed")
    x = PeriodicGrid(L, N_GRID).x
    V = free_kinks(x, t - tc, [fu[1], fd[1]], [fu[0], fd[0]], [1.0, -1.0])
    return V, dict(velocities=[float(fu[0]), float(fd[0])], positions=[float(fu[1]), float(fd[1])], d_min=dmin,
                   t_centre=float(tc))


def n_collisions_before(chi, row):
    """Number of close encounters (fewer than 2 crossings, or crossings < 2 apart) in rows [0, row)."""
    n, close = 0, False
    for r in range(row):
        c = crossings(chi[:, r])
        ps = [p for p, _ in c]
        now = len(c) < 2 or (len(c) == 2 and _pd(ps[0], ps[1]) < 2.0) or len(c) > 4
        if len(c) == 4:
            ps_s = sorted(ps)
            now = min(np.diff(ps_s + [ps_s[0] + L])) < 2.0
        if now and not close:
            n += 1
        close = now
    return n
