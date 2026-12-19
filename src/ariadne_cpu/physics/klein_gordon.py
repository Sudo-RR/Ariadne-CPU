"""Relativistic scalar field theories phi_tt - phi_xx + V'(phi) = 0, independent of Ariadne (no tokenizer imports).

  sine-Gordon (integrable)    V = 1 - cos(phi)          vacua 2 pi n; kink 4 arctan exp(gamma (x - vt))
  phi^4 (not integrable)      V = (phi^2 - 1)^2 / 2      vacua +-1;    kink tanh(gamma (x - vt))
Both kinks have unit width at rest and contract by gamma = (1 - v^2)^{-1/2}. Lagrangian L = phi_t^2/2 - phi_x^2/2 - V.

Charges (densities integrated over the periodic box), a = phi_t + phi_x, b = phi_t - phi_x:
  E  = int (phi_t^2/2 + phi_x^2/2 + V)                      energy      (Noether: time translation)
  P  = -int phi_t phi_x                                       momentum    (Noether: space translation)
  Q3+ = int (2 a_x^2 - 2 a_x V' + V'^2/2 - a^4/8 + a^2 V''/2)
  Q3- = int (2 b_x^2 + 2 b_x V' + V'^2/2 - b^4/8 + b^2 V''/2)
The Q3 are the spin-3 light-cone charges of sine-Gordon (with xi = (x+t)/2, eta = (t-x)/2 the equation reads
phi_{xi eta} = -sin phi and  d_eta(phi_xixi^2/2 - phi_xi^4/8) + d_xi(phi_xi^2 cos(phi)/2) = 0, rewritten with
phi_xixi = 2 a_x - sin phi on shell); they are conserved for sine-Gordon only, not for phi^4. The same formulas, with
each theory's V, are evaluated for both theories.

Solver: Fourier pseudo-spectral Laplacian (2/3-dealiased force), 4th-order symplectic Yoshida composition of
velocity Verlet: near-exact long-time energy behaviour, as needed for conservation diagnostics.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ariadne_cpu.physics.kdv import PeriodicGrid, derivative

EQUATION = "phi_tt - phi_xx + V'(phi) = 0"


@dataclass(frozen=True)
class Theory:
    name: str

    def V(self, p):
        return 1.0 - np.cos(p) if self.name == "sg" else 0.5 * (p * p - 1.0) ** 2

    def dV(self, p):
        return np.sin(p) if self.name == "sg" else 2.0 * p * (p * p - 1.0)

    def d2V(self, p):
        return np.cos(p) if self.name == "sg" else 6.0 * p * p - 2.0

    @property
    def vacua(self):
        return (0.0, 2 * math.pi) if self.name == "sg" else (-1.0, 1.0)

    def kink(self, xi, gamma):
        """Kink (vacuum vacua[0] at -inf to vacua[1] at +inf) in the moving coordinate xi = x - x0 - v t."""
        if self.name == "sg":
            return 4.0 * np.arctan(np.exp(gamma * xi))
        return np.tanh(gamma * xi)

    def kink_t(self, xi, gamma, v):
        """d/dt of the moving kink (xi depends on t through -v t)."""
        if self.name == "sg":
            e = np.exp(gamma * xi)
            return -v * gamma * 4.0 * e / (1.0 + e * e)
        return -v * gamma / np.cosh(gamma * xi) ** 2


SG, PHI4 = Theory("sg"), Theory("phi4")
THEORIES = {"sg": SG, "phi4": PHI4}


def gamma(v):
    return 1.0 / math.sqrt(1.0 - v * v)


# ──────────────────────────────────────────────────────────────────────────────
# exact sine-Gordon solutions on the line (tests)
# ──────────────────────────────────────────────────────────────────────────────
def sg_kink_antikink(x, t, v):
    """Perring-Skyrme kink-antikink collision (centre 0, closest approach at t = 0): elastic, pass through."""
    g = gamma(v)
    return 4.0 * np.arctan(np.sinh(g * v * t) / (v * np.cosh(g * x)))


def sg_breather(x, t, omega):
    s = math.sqrt(1.0 - omega * omega)
    return 4.0 * np.arctan(s / omega * np.sin(omega * t) / np.cosh(s * x))


# ──────────────────────────────────────────────────────────────────────────────
# configurations of kinks on the periodic box
# ──────────────────────────────────────────────────────────────────────────────
def kink_train(theory: Theory, x, L, positions, velocities, t=0.0):
    """Alternating kink / antikink train (kink first in the unwrapped frame) at time t under free motion:
    returns (phi, phi_t). Topological charge zero needs an even number of objects. The box is cut in the middle of the
    largest vacuum gap so that profiles are evaluated without wrapping; vacuum is vacua[0] outside."""
    pos = np.asarray(positions, np.float64) + np.asarray(velocities, np.float64) * t
    vel = np.asarray(velocities, np.float64)
    n = len(pos)
    if n % 2:
        raise ValueError("an even number of kinks is required on a periodic box")
    p = (pos + L / 2) % L - L / 2
    order = np.argsort(p)
    p, vel = p[order], vel[order]
    gaps = np.diff(np.r_[p, p[0] + L])
    j = int(np.argmax(gaps))
    cut = p[j] + gaps[j] / 2                                   # middle of the largest gap
    xs = (np.asarray(x) - cut) % L + cut                       # unwrapped frame [cut, cut + L)
    pu = (p - cut) % L + cut
    lo, _ = theory.vacua
    phi = np.full_like(xs, lo, dtype=np.float64)
    phit = np.zeros_like(phi)
    base = 0.0 if theory.name == "sg" else -1.0                 # kink profile at -infinity
    for i, (xi0, vi) in enumerate(sorted(zip(pu, vel, strict=True))):
        g = gamma(vi)
        sgn = 1.0 if i % 2 == 0 else -1.0                      # kink (step up), antikink (step down), ...
        xi = xs - xi0
        phi += sgn * (theory.kink(xi, g) - base)
        phit += sgn * theory.kink_t(xi, g, vi)
    return phi, phit


# ──────────────────────────────────────────────────────────────────────────────
# solver
# ──────────────────────────────────────────────────────────────────────────────
_Y1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
_Y0 = -(2.0 ** (1.0 / 3.0)) * _Y1


def solve(theory: Theory, phi0, phit0, L, t_out, dt=5e-3):
    """Integrate from (phi0, phit0) (N cell-centred samples) to the increasing times t_out:
    returns (phi, phi_t), each (len(t_out), N). Fixed step dt (reduced so every output time is hit)."""
    phi = np.asarray(phi0, np.float64).copy()
    pi = np.asarray(phit0, np.float64).copy()
    N = phi.size
    k = PeriodicGrid(L, N).k
    dealias = np.abs(np.fft.fftfreq(N, 1.0 / N)) < N / 3

    def force(f):
        return np.fft.ifft(-(k ** 2) * np.fft.fft(f) - dealias * np.fft.fft(theory.dV(f))).real

    def verlet(f, p, h):
        p = p + 0.5 * h * force(f)
        f = f + h * p
        p = p + 0.5 * h * force(f)
        return f, p

    t_out = np.asarray(t_out, np.float64)
    P = np.empty((len(t_out), N))
    Pt = np.empty((len(t_out), N))
    t = 0.0
    for i, tt in enumerate(t_out):
        span = tt - t
        if span < -1e-12:
            raise ValueError("t_out must be increasing")
        n = max(0, int(math.ceil(span / dt - 1e-9)))
        if n:
            h = span / n
            for _ in range(n):
                phi, pi = verlet(phi, pi, _Y1 * h)
                phi, pi = verlet(phi, pi, _Y0 * h)
                phi, pi = verlet(phi, pi, _Y1 * h)
        t = tt
        P[i], Pt[i] = phi, pi
    return P, Pt


# ──────────────────────────────────────────────────────────────────────────────
# diagnostics
# ──────────────────────────────────────────────────────────────────────────────
def densities(theory: Theory, phi, phit, L):
    """The 12 oracle densities (x-integrals) per row, in the order
    a^2, b^2, V, a^4, b^4, a_x^2, b_x^2, a^2 V'', b^2 V'', V' a_x, V' b_x, V'^2."""
    phi = np.asarray(phi, np.float64)
    phit = np.asarray(phit, np.float64)
    dx = L / phi.shape[-1]
    phix = derivative(phi, L, 1)
    a, b = phit + phix, phit - phix
    ax, bx = derivative(a, L, 1), derivative(b, L, 1)
    V, dV, d2V = theory.V(phi), theory.dV(phi), theory.d2V(phi)
    d = [a * a, b * b, V, a ** 4, b ** 4, ax * ax, bx * bx, a * a * d2V, b * b * d2V, dV * ax, dV * bx, dV * dV]
    return np.stack([q.sum(-1) * dx for q in d], -1)


def charges(theory: Theory, phi, phit, L):
    """(E, P, Q3+, Q3-) per row (exact combinations of `densities`)."""
    D = densities(theory, phi, phit, L)
    E = 0.25 * (D[..., 0] + D[..., 1]) + D[..., 2]
    P = -0.25 * (D[..., 0] - D[..., 1])
    Qp = 2 * D[..., 5] - 2 * D[..., 9] + 0.5 * D[..., 11] - D[..., 3] / 8 + 0.5 * D[..., 7]
    Qm = 2 * D[..., 6] + 2 * D[..., 10] + 0.5 * D[..., 11] - D[..., 4] / 8 + 0.5 * D[..., 8]
    return np.stack([E, P, Qp, Qm], -1)


def kink_positions(theory: Theory, phi, L):
    """Level crossings of the kink midpoint in one row (phi = pi mod 2 pi for sine-Gordon, phi = 0 for phi^4):
    [(position, orientation)], orientation +1 where phi increases (kink), -1 where it decreases (antikink)."""
    phi = np.asarray(phi, np.float64)
    f = -np.cos(phi / 2.0) if theory.name == "sg" else phi
    N = f.size
    g = PeriodicGrid(L, N)
    out = []
    for i in range(N):
        j = (i + 1) % N
        if (f[i] < 0) != (f[j] < 0):
            s = f[i] / (f[i] - f[j])
            x = g.x[i] + s * g.dx
            out.append(((x + L / 2) % L - L / 2, 1.0 if phi[j] > phi[i] else -1.0))
    return out
