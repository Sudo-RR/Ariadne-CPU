"""Probe statistics on synthetic data with known answers."""
import numpy as np
import pytest

from ariadne_cpu.integrable import probing

pytest.importorskip("sklearn")


def test_lookup_regression_recovers_table():
    rng = np.random.default_rng(0)
    keys = rng.integers(0, 20, 2000)
    g = rng.normal(size=20)
    pred, seen = probing.lookup_regression(keys[:1500], g[keys[:1500]], keys[1500:])
    assert seen == 1.0
    np.testing.assert_allclose(pred, g[keys[1500:]])
    pred, seen = probing.lookup_regression(keys[:10], g[keys[:10]], np.array([99]))
    assert seen == 0.0 and pred[0] == pytest.approx(g[keys[:10]].mean())


def test_lookup_regression_joint_keys():
    keys = np.array([[0, 1], [0, 2], [0, 1]])
    pred, _ = probing.lookup_regression(keys, [1.0, 5.0, 3.0], np.array([[0, 1], [0, 2]]))
    np.testing.assert_allclose(pred, [2.0, 5.0])


def test_auc_and_r2_and_jaccard():
    assert probing.auc([0, 1, 2], [3, 4]) == 1.0
    assert probing.auc([3, 4], [0, 1]) == 0.0
    assert probing.auc([1, 1], [1, 1]) == 0.5
    assert probing.r2([1, 2, 3], [1, 2, 3]) == 1.0
    assert probing.r2([1, 2, 3], [2, 2, 2]) == 0.0
    assert probing.jaccard([1, 2, 3], [2, 3, 4]) == 0.5


def test_pooled_is_additive_quadratic_density():
    V = np.array([[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_allclose(probing.pooled(V), [2, 3, 5, 7, 10])     # means of v1, v2, v1^2, v1 v2, v2^2


def test_ridge_fit_linear_target():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 5))
    y = X @ np.array([1.0, -2, 0, 0.5, 3]) + 0.01 * rng.normal(size=400)
    predict, _ = probing.ridge_fit(X, y, groups=np.arange(400) // 4)
    assert probing.r2(y, predict(X)) > 0.999


def test_conservation_spectrum_finds_planted_invariants():
    # 3 features: f0 constant within each trajectory (conserved), f1 = f0 + noise varying in time, f2 pure noise;
    # one exactly conserved direction (f0), held out on new trajectories
    def make(n_traj, seed):
        r = np.random.default_rng(seed)
        q = np.repeat(r.normal(size=n_traj), 6)
        noise = r.normal(size=(n_traj * 6, 2))
        return np.c_[q, q + noise[:, 0], noise[:, 1]], np.repeat(np.arange(n_traj), 6)
    F, g = make(200, 3)
    Ft, gt = make(100, 4)
    out = probing.conservation_spectrum(F, g, Ft, gt)
    assert out["lam_train"][0] < 1e-6 and out["lam_test"][0] < 1e-6
    assert out["lam_test"][1] > 0.5
    v = out["directions"][:, 0]
    assert abs(v[1]) < 1e-6 * abs(v[0]) and abs(v[2]) < 1e-6 * abs(v[0])
