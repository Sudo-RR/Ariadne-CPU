"""Gate SC4-0: the sine-Gordon spectral reference (physics/sg_spectral.py) against exact results."""
from __future__ import annotations

import math

import numpy as np
import pytest

from ariadne_cpu.physics import klein_gordon as kg
from ariadne_cpu.physics import sg_spectral as sgs
from ariadne_cpu.physics.kdv import PeriodicGrid

L = 40.0
G = PeriodicGrid(L, 256)


def test_zero_curvature_symbolic():
    sp = pytest.importorskip("sympy")
    xi, eta, z = sp.symbols("xi eta zeta")
    f = sp.Function("phi")(xi, eta)
    A = sp.Matrix([[-sp.I * z, -sp.diff(f, xi) / 2], [sp.diff(f, xi) / 2, sp.I * z]])
    B = -sp.I / (4 * z) * sp.Matrix([[sp.cos(f), sp.sin(f)], [sp.sin(f), -sp.cos(f)]])
    Zc = (sp.diff(A, eta) - sp.diff(B, xi) + A * B - B * A).subs(sp.Derivative(f, xi, eta), -sp.sin(f))
    assert sp.simplify(Zc) == sp.zeros(2, 2)                 # phi_{xi eta} = -sin phi  <=>  phi_tt - phi_xx + sin = 0


def _state(theory, positions, velocities):
    phi, pt = kg.kink_train(theory, G.x, L, positions, velocities)
    return phi, sgs.light_cone_a(phi, pt, L)


@pytest.mark.parametrize("v1,v2", [(0.0, 0.0), (0.5, 0.5), (0.3, -0.6)])
def test_kink_eigenvalues(v1, v2):
    b = sgs.bound_states(*_state(kg.SG, [-10, 10], [v1, v2]), L)
    pred = sorted({round(sgs.kink_eigenvalue(v).imag, 9) for v in (v1, v2)}, reverse=True)
    assert len(b) == len(pred)
    assert np.allclose(b.imag, pred, rtol=0, atol=1e-6) and np.allclose(b.real, 0, atol=1e-6)


def test_breather_eigenvalues():
    w, h = 0.6, 1e-6
    phi = kg.sg_breather(G.x, 0.0, w)
    pt = (kg.sg_breather(G.x, h, w) - kg.sg_breather(G.x, -h, w)) / (2 * h)
    b = sgs.bound_states(phi, sgs.light_cone_a(phi, pt, L), L)
    pred = sgs.breather_eigenvalues(w)
    assert len(b) == 2
    assert max(min(abs(p - q) for q in b) for p in pred) < 1e-6


def test_monodromy_agrees_with_eigenvalues():
    """Delta(z) = +-2 at the periodic/antiperiodic eigenvalues near the real axis (two independent methods)."""
    phi, a = _state(kg.SG, [-7, 7], [0.5, -0.5])
    phi = phi + 0.3 * np.exp(-0.5 * (G.x / 1.5) ** 2)          # radiation: open gaps on the real axis
    z, f = sgs.eigenvalues(phi, a, L)
    sel = (np.abs(z.imag) < 0.05) & (z.real > 0.3) & (z.real < 2.0)
    zz, ff = z[sel], f[sel]
    D = sgs.discriminant(phi, a, L, zz, n_cells=2048)
    assert np.max(np.abs(D - 2 * ff)) < 1e-5


@pytest.mark.slow
def test_isospectral_sine_gordon_not_phi4():
    zz = np.array([0.3, 1.0, 0.25 + 0.2j, 0.05 + 0.1j, 0.4j])
    drift = {}
    for th in (kg.SG, kg.PHI4):
        p0, q0 = kg.kink_train(th, G.x, L, [-7, 7], [0.5, -0.5])
        P, Pt = kg.solve(th, p0, q0, L, [0.0, 20.0], dt=1e-3)
        D = [sgs.discriminant(P[i], sgs.light_cone_a(P[i], Pt[i], L), L, zz) for i in range(2)]
        drift[th.name] = np.max(np.abs(D[1] - D[0]) / np.abs(D[0]))
    assert drift["sg"] < 1e-6
    assert drift["phi4"] > 1e-2


def test_free_space():
    z = np.array([0.2, 0.5, 1.3])
    phi, a = np.zeros(256), np.zeros(256)
    D = sgs.discriminant(phi, a, L, z)
    k = 0.5 * (z - 1 / (4 * z))
    assert np.allclose(D, 2 * np.cos(k * L), atol=1e-10)
    assert math.isclose(sgs.kink_eigenvalue(0.0).imag, 0.5)
