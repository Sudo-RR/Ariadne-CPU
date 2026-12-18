"""Parameterised, deterministic 128x128 synthetic corpus (Phase II-B1).

Every family draws its parameters from a fixed range with a seeded generator; the corpus has disjoint splits
(pilot / calibration / evaluation) whose seeds never overlap. Fields are float32 in physical (here dimensionless)
units on cell-centred grids: coordinate i of an axis with extent [lo, hi) is lo + (hi - lo) (i + 0.5) / 128.

Categories (FieldMeta.category):
  analytical  exact closed-form solutions of a PDE, sampled at cell centres
  numerical   numerical PDE solutions (pseudo-spectral; resolution and time step documented in params)
  stress      synthetic stress tests with no governing equation (multiscale, random, discontinuous, ...)

Distribution class (FieldMeta.distribution) is assigned by PROVENANCE: KdV, Burgers and heat space-time arrays are
physical systems absent from the checkpoint's training mixture ("ood_physical_system"); the wave equation exists in the
training mixture as 2D spatial snapshots (Poseidon-style wave data), so its x-t arrays are "unseen_dataset"; stress
tests are "unseen_dataset". These labels say what the data is, not how well the model generalises.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from ariadne_cpu.datasets.base import Field, FieldMeta

N = 128
SPLITS = {"pilot": (0, 5), "calibration": (1, 8), "evaluation": (2, 60)}       # split -> (code, default count)
KDV_EQ = "KdV: u_t + 6 u u_x + u_xxx = 0"
BURGERS_EQ = "viscous Burgers: u_t + u u_x = nu u_xx"
HEAT_EQ = "heat: u_t = D Laplacian(u)"


def centres(lo, hi, n=N):
    return lo + (hi - lo) * (np.arange(n) + 0.5) / n


def mesh(extent):
    (a0, b0), (a1, b1) = extent
    return np.meshgrid(centres(a0, b0), centres(a1, b1), indexing="ij")


# ──────────────────────────────────────────────────────────────────────────────
# exact solutions (float64)
# ──────────────────────────────────────────────────────────────────────────────
def kdv_n_soliton(x, t, kappas, x0s):
    """Hirota N-soliton of u_t + 6uu_x + u_xxx = 0: tau = sum_S c_S exp(sum_{i in S} eta_i),
    eta_i = 2 k_i (x - 4 k_i^2 t - x_i), c_S = prod_{i<j in S} ((k_i - k_j)/(k_i + k_j))^2, u = 2 (log tau)_xx.
    tau_x, tau_xx are exact sums (d/dx of exp(sum eta) = K_S exp, K_S = sum 2 k_i); exponents are max-shifted."""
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


def burgers_cole_hopf(x, t, ks, positions, nu):
    """Exact viscous Burgers solution from phi = sum_i a_i exp(-k_i x/(2 nu) + k_i^2 t/(4 nu)) (a heat solution):
    u = -2 nu phi_x / phi = softmax-weighted mean of the plateau values k_i (sorted descending: compressive shocks).
    positions[i] = x of the shock between k_i and k_{i+1} at t = 0 (sets a_i)."""
    k = np.sort(np.asarray(ks, np.float64))[::-1]
    loga = np.zeros(len(k))
    for i, p in enumerate(positions):
        loga[i + 1] = loga[i] - (k[i] - k[i + 1]) * p / (2 * nu)
    th = np.stack([-ki * x / (2 * nu) + ki ** 2 * t / (4 * nu) + la for ki, la in zip(k, loga, strict=True)])
    th -= th.max(axis=0)
    w = np.exp(th)
    return (w * k[:, None, None]).sum(0) / w.sum(0)


def burgers_spectral(u0_fn, nu, T, L=2 * math.pi, n_fine=256, substeps=16):
    """Periodic viscous Burgers by integrating-factor RK4 (2/3 dealiasing) on n_fine points; output at the 128
    cell-centred times t_m = T (m + 0.5)/128 and 128 cell-centred x by exact Fourier interpolation of the modes
    |k| < 64. Returns (u (128 x, 128 t), info)."""
    xf = L * np.arange(n_fine) / n_fine
    k = 2 * math.pi / L * np.fft.rfftfreq(n_fine, 1.0 / n_fine)
    dealias = (np.abs(k) <= (2 / 3) * k.max()).astype(float)
    uh = np.fft.rfft(u0_fn(xf))
    dt = T / N / substeps
    E, E2 = np.exp(-nu * k ** 2 * dt), np.exp(-nu * k ** 2 * dt / 2)

    def nl(vh):
        v = np.fft.irfft(vh * dealias, n_fine)
        return -0.5j * k * np.fft.rfft(v * v)

    kk = np.fft.rfftfreq(n_fine, 1.0 / n_fine)                       # integer wavenumbers
    keep = kk < N // 2                                               # modes representable on 128 points
    ph = np.exp(1j * np.outer(centres(0.0, L), kk) * 2 * math.pi / L)  # exact Fourier interpolation to centres
    w = np.where(kk == 0, 1.0, 2.0)
    out = np.empty((N, N))
    t = 0.0
    m_targets = T * (np.arange(N) + 0.5) / N
    step = 0
    # advance to each output time: the first one is half an interval (substeps/2 steps)
    for m, tm in enumerate(m_targets):
        nsteps = int(round((tm - t) / dt))
        for _ in range(nsteps):
            a = nl(uh)
            b = nl(E2 * (uh + dt / 2 * a))
            c = nl(E2 * uh + dt / 2 * b)
            d = nl(E * uh + dt * E2 * c)
            uh = E * uh + dt / 6 * (E * a + 2 * E2 * (b + c) + d)
            step += 1
        t = step * dt
        modes = np.where(keep, uh, 0) / n_fine
        out[:, m] = (ph * (w * modes)[None, :]).real.sum(1)
    return out, dict(n_fine=n_fine, dt=dt, steps=step, scheme="integrating-factor RK4, 2/3 dealiasing")


def periodic_random_field(rng, spectrum, n=N):
    """Real periodic field on the n x n lattice from complex white noise filtered by sqrt(spectrum(|k|)); unit std."""
    kx = np.fft.fftfreq(n, 1.0 / n)
    ky = np.fft.rfftfreq(n, 1.0 / n)
    K = np.sqrt(kx[:, None] ** 2 + ky[None, :] ** 2)
    noise = rng.standard_normal(K.shape) + 1j * rng.standard_normal(K.shape)
    S = np.where(K > 0, spectrum(np.maximum(K, 1e-12)), 0.0)
    f = np.fft.irfft2(noise * np.sqrt(S), s=(n, n))
    return f / f.std()


# ──────────────────────────────────────────────────────────────────────────────
# families: name -> (category, distribution, system, make(rng) -> (values float64, params, axes, extent, periodic))
# ──────────────────────────────────────────────────────────────────────────────
KDV_EXT = ((-20.0, 20.0), (0.0, 5.0))


def _kdv(n_sol):
    def make(rng):
        ks = np.sort(rng.uniform(0.45, 1.05, n_sol))[::-1]
        while n_sol > 1 and np.min(np.diff(ks[::-1])) < 0.12:          # distinct speeds: visible interactions
            ks = np.sort(rng.uniform(0.45, 1.05, n_sol))[::-1]
        # fastest soliton starts furthest left so solitons collide inside the window; all stay inside it
        xs = []
        for i, kk in enumerate(ks):
            hi = min(-2.0 - 3.0 * (n_sol - 1 - i), 15.0 - 20.0 * kk ** 2)
            xs.append(rng.uniform(max(-16.0, hi - 6.0), hi) if n_sol == 1 else hi - rng.uniform(0, 2))
        X, T = mesh(KDV_EXT)
        params = dict(kappas=ks.tolist(), x0=list(map(float, xs)))
        return kdv_n_soliton(X, T, ks, xs), params, ("x", "t"), KDV_EXT, (False, False)
    return make


def _burgers_ch(rng):
    nu = float(10 ** rng.uniform(-1.5, -0.3))
    n = int(rng.integers(2, 4))
    ks = np.sort(rng.uniform(-1.5, 1.5, n))[::-1]
    pos = np.sort(rng.uniform(-6, 2, n - 1))
    ext = ((-10.0, 10.0), (0.0, 5.0))
    X, T = mesh(ext)
    params = dict(nu=nu, plateaus=ks.tolist(), shock_x0=pos.tolist())
    return burgers_cole_hopf(X, T, ks, pos, nu), params, ("x", "t"), ext, (False, False)


def _burgers_num(rng):
    nu = float(10 ** rng.uniform(-1.7, -1.0))
    a1, a2, ph = float(rng.uniform(0.6, 1.2)), float(rng.uniform(0.0, 0.5)), float(rng.uniform(0, 2 * math.pi))
    T = 2.5
    u, info = burgers_spectral(lambda x: a1 * np.sin(x) + a2 * np.sin(2 * x + ph), nu, T)
    ext = ((0.0, 2 * math.pi), (0.0, T))
    return u, dict(nu=nu, ic=f"{a1:.4g} sin x + {a2:.4g} sin(2x + {ph:.4g})", **info), ("x", "t"), ext, (True, False)


def _heat_xt(rng):
    D = float(rng.uniform(0.02, 0.2))
    K = int(rng.integers(3, 12))
    a = rng.standard_normal(K) / np.arange(1, K + 1)
    ph = rng.uniform(0, 2 * math.pi, K)
    ext = ((0.0, 2 * math.pi), (0.0, 3.0))
    X, T = mesh(ext)
    u = sum(a[j] * np.exp(-D * (j + 1) ** 2 * T) * np.cos((j + 1) * X + ph[j]) for j in range(K))
    return u, dict(D=D, amplitudes=a.tolist(), phases=ph.tolist()), ("x", "t"), ext, (True, False)


def _heat_2d(rng):
    D, ts = float(rng.uniform(0.005, 0.05)), float(rng.uniform(0.0, 2.0))
    ext = ((0.0, 2 * math.pi), (0.0, 2 * math.pi))
    X, Y = mesh(ext)
    u = np.zeros_like(X)
    modes = []
    for _ in range(int(rng.integers(4, 12))):
        kx, ky = (int(v) for v in rng.integers(-10, 11, 2))
        if kx == ky == 0:
            continue
        a, p = float(rng.standard_normal()), float(rng.uniform(0, 2 * math.pi))
        u += a * math.exp(-D * (kx * kx + ky * ky) * ts) * np.cos(kx * X + ky * Y + p)
        modes.append([kx, ky, a, p])
    return u, dict(D=D, t=ts, modes=modes), ("x", "y"), ext, (True, True)


def _waves_xt(rng):
    k, c = int(rng.integers(1, 8)), float(rng.uniform(0.5, 2.0))
    A, ph = float(rng.uniform(0.5, 2.0)), float(rng.uniform(0, 2 * math.pi))
    kind = "standing" if rng.random() < 0.5 else "travelling"
    ext = ((0.0, 2 * math.pi), (0.0, 2 * math.pi / c))
    X, T = mesh(ext)
    u = A * np.sin(k * X + ph) * np.cos(k * c * T) if kind == "standing" else A * np.sin(k * (X - c * T) + ph)
    return u, dict(kind=kind, k=k, c=c, A=A, phase=ph), ("x", "t"), ext, (True, False)


def _wave_packet(rng):
    ext = ((0.0, 1.0), (0.0, 1.0))
    X, Y = mesh(ext)
    x0, y0 = rng.uniform(0.25, 0.75, 2)
    s = float(rng.uniform(0.05, 0.2))
    kv = rng.uniform(-60, 60, 2)
    ph = float(rng.uniform(0, 2 * math.pi))
    u = np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (2 * s * s)) * np.cos(kv[0] * X + kv[1] * Y + ph)
    return u, dict(center=[float(x0), float(y0)], sigma=s, k=kv.tolist(), phase=ph), ("x", "y"), ext, (False, False)


def _multiscale(rng):
    beta, kmax = float(rng.uniform(1.5, 4.0)), float(rng.uniform(8, 60))
    u = periodic_random_field(rng, lambda K: K ** (-beta) * (K <= kmax))
    return u, dict(beta=beta, kmax=kmax), ("x", "y"), ((0.0, 1.0), (0.0, 1.0)), (True, True)


def _grf(rng):
    ell = float(10 ** rng.uniform(-1.5, -0.6))                   # correlation length in domain units
    u = periodic_random_field(rng, lambda K: np.exp(-(2 * math.pi * K * ell) ** 2 / 2))
    mean = float(rng.uniform(-1, 1))
    return mean + u, dict(ell=ell, mean=mean), ("x", "y"), ((0.0, 1.0), (0.0, 1.0)), (True, True)


def _discontinuous(rng):
    ext = ((0.0, 1.0), (0.0, 1.0))
    X, Y = mesh(ext)
    u = np.full(X.shape, float(rng.uniform(-1, 1)))
    parts = []
    for _ in range(int(rng.integers(1, 5))):
        jump = float(rng.uniform(-2, 2))
        if rng.random() < 0.6:
            th, off = float(rng.uniform(0, math.pi)), float(rng.uniform(0.2, 0.8))
            u += jump * ((np.cos(th) * (X - 0.5) + np.sin(th) * (Y - 0.5)) > off - 0.5)
            parts.append(dict(kind="half-plane", angle=th, offset=off, jump=jump))
        else:
            cx, cy, r = (float(v) for v in rng.uniform([0.2, 0.2, 0.05], [0.8, 0.8, 0.3]))
            u += jump * (((X - cx) ** 2 + (Y - cy) ** 2) < r * r)
            parts.append(dict(kind="disc", center=[cx, cy], r=r, jump=jump))
    return u, dict(parts=parts), ("x", "y"), ext, (False, False)


def _near_constant(rng):
    c = float(rng.uniform(-3, 3))
    eps = float(10 ** rng.uniform(-6, -2)) * max(1.0, abs(c))
    ell = float(rng.uniform(0.05, 0.2))
    g = periodic_random_field(rng, lambda K: np.exp(-(2 * math.pi * K * ell) ** 2 / 2))
    return c + eps * g, dict(c=c, eps=eps, ell=ell), ("x", "y"), ((0.0, 1.0), (0.0, 1.0)), (True, True)


def _hdr(rng):
    sigma, ell = float(rng.uniform(1.0, 4.0)), float(rng.uniform(0.05, 0.2))
    g = periodic_random_field(rng, lambda K: np.exp(-(2 * math.pi * K * ell) ** 2 / 2))
    return np.exp(sigma * g), dict(sigma=sigma, ell=ell, note="log-normal; dynamic range exp(2 sigma max|g|)"), \
        ("x", "y"), ((0.0, 1.0), (0.0, 1.0)), (True, True)


FAMILIES = {
    "kdv_1_soliton": ("analytical", "ood_physical_system", KDV_EQ, _kdv(1)),
    "kdv_2_soliton": ("analytical", "ood_physical_system", KDV_EQ, _kdv(2)),
    "kdv_3_soliton": ("analytical", "ood_physical_system", KDV_EQ, _kdv(3)),
    "burgers_cole_hopf": ("analytical", "ood_physical_system", BURGERS_EQ, _burgers_ch),
    "burgers_spectral": ("numerical", "ood_physical_system", BURGERS_EQ, _burgers_num),
    "heat_xt": ("analytical", "ood_physical_system", HEAT_EQ, _heat_xt),
    "heat_2d": ("analytical", "ood_physical_system", HEAT_EQ, _heat_2d),
    "waves_xt": ("analytical", "unseen_dataset", "wave: u_tt = c^2 u_xx", _waves_xt),
    "wave_packet": ("stress", "unseen_dataset", "none (Gaussian wave packet)", _wave_packet),
    "multiscale_fourier": ("stress", "unseen_dataset", "none (power-law spectrum)", _multiscale),
    "smooth_random": ("stress", "unseen_dataset", "none (Gaussian random field)", _grf),
    "discontinuous": ("stress", "unseen_dataset", "none (piecewise constant)", _discontinuous),
    "near_constant": ("stress", "unseen_dataset", "none (offset + tiny smooth noise)", _near_constant),
    "high_dynamic_range": ("stress", "unseen_dataset", "none (log-normal)", _hdr),
}


def generate(family: str, split: str, index: int) -> Field:
    cat, dist, system, make = FAMILIES[family]
    code = SPLITS[split][0]
    fi = list(FAMILIES).index(family)
    rng = np.random.default_rng([2026, fi, code, int(index)])     # disjoint streams per family / split / index
    u, params, axes, extent, periodic = make(rng)
    meta = FieldMeta(dataset=f"synthetic/{family}", field_id=f"{split}-{index:04d}", split=split, category=cat,
                     distribution=dist, system=system, axes=axes, extent=extent, periodic=periodic,
                     params=params, provenance="ariadne_cpu.datasets.synthetic (generated)", license="MIT (generated)")
    return Field(meta, np.asarray(u, np.float64).astype(np.float32))


def corpus(split: str, n: int | None = None, families=None) -> list[Field]:
    n = SPLITS[split][1] if n is None else int(n)
    return [generate(f, split, i) for f in (families or FAMILIES) for i in range(n)]
