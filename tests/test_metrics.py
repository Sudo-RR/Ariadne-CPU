import numpy as np
import pytest

from ariadne_cpu import metrics
from ariadne_cpu.fields import FIXTURES, corpus, variant


def test_errors_basic():
    t = np.array([1.0, -2.0, 3.0, 0.0])
    p = t + np.array([0.1, -0.1, 0.0, 0.2])
    e = metrics.errors(p, t)
    assert e["mae"] == pytest.approx(0.1)
    assert e["max_abs"] == pytest.approx(0.2)
    assert e["rel_l1"] == pytest.approx(0.4 / 6.0)
    assert e["rel_l2"] == pytest.approx(np.sqrt(0.06) / np.sqrt(14.0))


def test_zero_denominator_is_na():
    e = metrics.errors(np.full(4, 0.5), np.zeros(4))
    assert e["rel_l1"] is None and e["rel_l2"] is None and e["mae"] == 0.5
    assert metrics.pooled_rel_l1([(np.ones(3), np.zeros(3))]) is None


def test_pooled_is_sum_ratio_not_mean_of_ratios():
    pairs = [(np.array([1.1]), np.array([1.0])), (np.array([110.0]), np.array([100.0]))]
    assert metrics.pooled_rel_l1(pairs) == pytest.approx(10.1 / 101.0)


def test_shape_mismatch():
    with pytest.raises(ValueError):
        metrics.errors(np.zeros(3), np.zeros(4))


def test_corpus_deterministic_and_valid():
    a, b = corpus((0, 1)), corpus((0, 1))
    assert [n for n, _ in a] == [n for n, _ in b] and len(a) == 12
    for (_, x), (_, y) in zip(a, b, strict=True):
        assert x.shape == (128, 128) and x.dtype == np.float32 and np.isfinite(x).all()
        assert np.array_equal(x, y)
    assert np.array_equal(variant("sinusoid", 0), FIXTURES["sinusoid"]())


def test_kdv_soliton_solves_kdv():
    """u_t + 6 u u_x + u_xxx = 0 by finite differences on a fine grid (the closed forms, not the 128x128 samples)."""
    def resid(u_fn, x, t, h=1e-3):
        ux = (u_fn(x + h, t) - u_fn(x - h, t)) / (2 * h)
        uxxx = (u_fn(x + 2 * h, t) - 2 * u_fn(x + h, t) + 2 * u_fn(x - h, t) - u_fn(x - 2 * h, t)) / (2 * h ** 3)
        ut = (u_fn(x, t + h) - u_fn(x, t - h)) / (2 * h)
        return ut + 6 * u_fn(x, t) * ux + uxxx

    def one(x, t, k=0.8, x0=-8.0):
        return 2 * k ** 2 / np.cosh(k * (x - 4 * k ** 2 * t - x0)) ** 2

    def two(x, t):
        return _two(x, t, 1.0, 0.6, -12.0, -2.0)

    def _two(x, t, k1, k2, x1, x2):          # the Hirota closed form of fields.kdv_two_soliton, in float64
        th1, th2 = 2 * k1 * (x - 4 * k1 ** 2 * t - x1), 2 * k2 * (x - 4 * k2 ** 2 * t - x2)
        A = ((k1 - k2) / (k1 + k2)) ** 2
        e1, e2 = np.exp(th1), np.exp(th2)
        F = 1 + e1 + e2 + A * e1 * e2
        Fx = 2 * k1 * e1 + 2 * k2 * e2 + A * 2 * (k1 + k2) * e1 * e2
        Fxx = 4 * k1 ** 2 * e1 + 4 * k2 ** 2 * e2 + A * 4 * (k1 + k2) ** 2 * e1 * e2
        return 2 * (Fxx / F - (Fx / F) ** 2)

    x = np.linspace(-15, 15, 301)[:, None]
    t = np.linspace(0.5, 4.5, 9)[None, :]
    assert np.abs(resid(one, x, t)).max() < 1e-4
    assert np.abs(resid(two, x, t)).max() < 1e-4
    # and the fixtures are those closed forms sampled at cell centres
    from ariadne_cpu.fields import KDV_WINDOW, kdv_soliton, kdv_two_soliton
    xs = -20 + 40 * (np.arange(128) + 0.5) / 128
    ts = 5 * (np.arange(128) + 0.5) / 128
    X, T = np.meshgrid(xs, ts, indexing="ij")
    assert KDV_WINDOW == dict(x=(-20.0, 20.0), t=(0.0, 5.0))
    assert np.allclose(kdv_soliton(), one(X, T), atol=1e-6)
    assert np.allclose(kdv_two_soliton(), _two(X, T, 1.0, 0.6, -12.0, -2.0), atol=1e-5)
