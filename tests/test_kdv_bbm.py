"""KdV-BBM family E_eps: reduction to KdV, exact solitary waves, conserved functionals, solitary-wave fits."""
import numpy as np
import pytest

from ariadne_cpu.physics import kdv
from ariadne_cpu.physics import kdv_bbm as kb

L = 40.0
X = kdv.PeriodicGrid(L, 256).x


def test_eps0_is_kdv_solver():
    u0 = kb.solitary(X, 1.0, 0.0, -10, L) + kb.solitary(X, 0.6, 0.0, 8, L)
    np.testing.assert_array_equal(kb.solve(u0, L, [2.0], 0.0), kdv.solve(u0, L, [2.0], dt=5e-3))


def test_eps0_solitary_wave_is_kdv_soliton():
    np.testing.assert_allclose(kb.solitary(X, 0.8, 0.0, 1.5), kdv.n_soliton(X, 0.0, [0.8], [1.5]), atol=1e-12)


@pytest.mark.parametrize("eps", [0.05, 0.5, 0.9])
def test_solitary_wave_translates_exactly(eps):
    # exact travelling wave of E_eps: after t = 6.4 the solver matches the translated profile; the tolerance is the
    # measured time-discretisation error at dt = 5e-3 (3e-6) with margin, far below the tokenizer's error (~1e-1)
    u0 = kb.solitary(X, 1.0, eps, 0.0, L)
    u = kb.solve(u0, L, [6.4], eps)[0]
    assert np.abs(u - kb.solitary(X, 1.0, eps, 0.0, L, t=6.4)).max() < 2e-5


@pytest.mark.parametrize("eps", [0.0, 0.2, 0.9])
def test_invariants_conserved_through_collision(eps):
    u0 = kb.solitary(X, 1.1, eps, -12, L) + kb.solitary(X, 0.6, eps, 10, L)
    U = kb.solve(u0, L, [0.0, 6.4, 12.8], eps)
    inv = kb.invariants(U, L, eps)
    drift = np.abs(inv - inv[0]).max(0) / np.abs(inv[0])
    assert drift[0] < 1e-12                          # M: exact (mean mode untouched by the scheme)
    assert (drift[1:] < 1e-4).all()                  # P, H: time-discretisation error only


def test_kdv_fourth_charge_not_conserved_for_eps_positive():
    # KdV's next conserved density (u^4 - 2 u u_x^2 + u_xx^2 / 5 in this convention, up to normalisation) is
    # conserved at eps = 0 and broken by the BBM term: the integrability signature the probes look for
    def i4(u):
        ux, uxx = kdv.derivative(u, L, 1), kdv.derivative(u, L, 2)
        return ((u ** 4 - 2 * u * ux ** 2 + 0.2 * uxx ** 2).sum(-1)) * L / u.shape[-1]
    # dt = 1e-3: at eps = 0 the measured variation is time-discretisation error (1.3e-4 at dt = 5e-3, 4e-8 at 1e-3);
    # at eps = 0.05 it is 7.5e-3 at both steps
    out = {}
    for eps in (0.0, 0.05):
        u0 = kb.solitary(X, 1.1, eps, -12, L) + kb.solitary(X, 0.6, eps, 10, L)
        U = kb.solve(u0, L, np.linspace(0, 12.8, 33), eps, dt=1e-3)
        v = i4(U)
        out[eps] = (v.max() - v.min()) / abs(v.mean())
    assert out[0.0] < 1e-6 and out[0.05] > 1e-3


def test_fit_recovers_separated_waves():
    u = kb.solitary(X, 1.05, 0.5, -9.0, L) + kb.solitary(X, 0.62, 0.5, 9.5, L)
    kap, pos, r = kb.fit_solitary_waves(u, L, 0.5, 2)
    order = np.argsort(-kap)
    np.testing.assert_allclose(kap[order], [1.05, 0.62], atol=1e-6)
    np.testing.assert_allclose(pos[order], [-9.0, 9.5], atol=1e-5)
    assert np.abs(r).max() < 1e-6


def test_collision_inelastic_only_for_eps_positive():
    # overtaking collision, measured after separation: KdV returns two solitary waves (residual ~ discretisation),
    # E_eps sheds radiation; the threshold sits between the measured values (pilot: 1e-5 vs >= 2e-4)
    res = {}
    for eps in (0.0, 0.2):
        dc = 4 * (1.0 - 0.36)
        u0 = kb.solitary(X, 1.0, eps, -12.0, L) + kb.solitary(X, 0.6, eps, -12.0 + 9.6 * dc, L)
        u = kb.solve(u0, L, [16.0], eps)[0]
        _, _, r = kb.fit_solitary_waves(u, L, eps, 2)
        res[eps] = np.linalg.norm(r) / np.linalg.norm(u)
    assert res[0.0] < 1e-4 < 1e-3 < res[0.2]
