"""sine-Gordon / phi^4: exact solutions, charges (4 vs 2), the shared observable, elastic vs inelastic collisions."""
import numpy as np
import pytest

from ariadne_cpu.integrable import kg_data as kd
from ariadne_cpu.integrable import probe_store
from ariadne_cpu.physics import klein_gordon as kg
from ariadne_cpu.physics.kdv import PeriodicGrid

L = 40.0
X = PeriodicGrid(L, 256).x
H = 1e-5


def _exact_start(f, t0, *args):
    return f(X, t0, *args), (f(X, t0 + H, *args) - f(X, t0 - H, *args)) / (2 * H)


def test_sine_gordon_kink_antikink_matches_perring_skyrme():
    phi0, phit0 = _exact_start(kg.sg_kink_antikink, -6.0, 0.5)
    P, _ = kg.solve(kg.SG, phi0, phit0, L, [12.0])
    assert np.abs(P[0] - kg.sg_kink_antikink(X, 6.0, 0.5)).max() < 1e-6       # measured 2.6e-8


def test_sine_gordon_breather():
    phi0, phit0 = _exact_start(kg.sg_breather, 0.0, 0.6)
    P, _ = kg.solve(kg.SG, phi0, phit0, L, [20.0])
    assert np.abs(P[0] - kg.sg_breather(X, 20.0, 0.6)).max() < 1e-5            # measured 7.6e-7


@pytest.mark.parametrize("name,conserved", [("sg", (0, 2, 3)), ("phi4", (0,))])
def test_charges_four_versus_two(name, conserved):
    th = kg.THEORIES[name]
    f0, ft0 = kg.kink_train(th, X, L, [-8.0, 8.0], [0.6, -0.6])
    P, Pt = kg.solve(th, f0, ft0, L, np.linspace(0, 30, 31))
    C = kg.charges(th, P, Pt, L)
    drift = np.abs(C - C[0]).max(0) / np.maximum(np.abs(C[0]), 1.0)     # P = 0 for a symmetric pair
    for j in conserved:
        assert drift[j] < 1e-6
    if name == "phi4":
        assert drift[2] > 0.1 and drift[3] > 0.1                # spin-3 charges broken through the collision


def test_observable_makes_both_kinks_tanh():
    xi = np.linspace(-5, 5, 101)
    for th in (kg.SG, kg.PHI4):
        np.testing.assert_allclose(kd.observable(th.name, th.kink(xi, 1.3)), np.tanh(1.3 * xi), atol=1e-12)


def test_collisions_elastic_for_sine_gordon_only():
    res = {}
    for eps in kd.EPS:
        F = kd.solve_fields("pair", eps, "test", 0)
        post = [kd.counterfactual(F["chi"], k) for k in range(5, 8)]
        post = [(k, V) for k, (V, _) in zip(range(5, 8), post, strict=True) if V is not None]
        assert post, "no separated post-collision window"
        k, V = post[0]
        U = F["chi"][:, k * kd.W:(k + 1) * kd.W]
        res[eps] = np.linalg.norm(U - V) / np.linalg.norm(V)
    assert res[0.0] < 1e-3 < 1e-2 < res[1.0]


def test_kdv_cache_key_unchanged():
    # the KdV results on disk / in the report were produced under this key: refactors must not change it
    assert probe_store.physics_key() == "1d76d63f1b8e"
    assert probe_store.physics_key("kg").startswith("kg")
