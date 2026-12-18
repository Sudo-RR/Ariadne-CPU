"""The synthetic corpus: determinism, disjoint splits, and that each 'analytical' family really solves its PDE."""
from __future__ import annotations

import math

import numpy as np
import pytest

from ariadne_cpu import fields
from ariadne_cpu.datasets import synthetic as S


def test_deterministic_and_disjoint():
    a = S.corpus("pilot", 2)
    b = S.corpus("pilot", 2)
    assert [f.key for f in a] == [f.key for f in b]
    assert all(np.array_equal(x.values, y.values) for x, y in zip(a, b, strict=True))
    for fam in S.FAMILIES:
        p, c, e = (S.generate(fam, s, 0).values for s in ("pilot", "calibration", "evaluation"))
        assert not np.array_equal(p, e) and not np.array_equal(c, e), fam


def test_all_families_valid():
    for f in S.corpus("pilot", 3):
        assert f.values.shape == (128, 128) and f.values.dtype == np.float32 and np.isfinite(f.values).all()
        assert f.meta.split == "pilot" and f.meta.category in ("analytical", "numerical", "stress")


def test_kdv_n_soliton_matches_closed_forms():
    X, T = S.mesh(S.KDV_EXT)
    one = S.kdv_n_soliton(X, T, [0.8], [-8.0])
    assert np.allclose(one, fields.kdv_soliton().astype(np.float64), atol=1e-6)
    two = S.kdv_n_soliton(X, T, [1.0, 0.6], [-12.0, -2.0])
    assert np.allclose(two, fields.kdv_two_soliton().astype(np.float64), atol=1e-5)


# 4th-order central stencils: offsets -3..3
D1 = [0, 1 / 12, -2 / 3, 0, 2 / 3, -1 / 12, 0]
D2 = [0, -1 / 12, 4 / 3, -5 / 2, 4 / 3, -1 / 12, 0]
D3 = [1 / 8, -1, 13 / 8, 0, -13 / 8, 1, -1 / 8]


def fd_residual(u, x, t, h, pde):
    """pde(u, ux, uxx, uxxx, ut, utt) with 4th-order central differences of the closed form u(x, t)."""
    def dx(c, n):
        return sum(ci * u(x + (j - 3) * h, t) for j, ci in enumerate(c) if ci) / h ** n

    def dt(c, n):
        return sum(ci * u(x, t + (j - 3) * h) for j, ci in enumerate(c) if ci) / h ** n
    return pde(u(x, t), dx(D1, 1), dx(D2, 2), dx(D3, 3), dt(D1, 1), dt(D2, 2))


PTS = np.meshgrid(np.linspace(-15, 15, 61), np.linspace(0.5, 4.5, 9), indexing="ij")


@pytest.mark.parametrize("ks,xs", [([1.0, 0.75, 0.5], [-12.0, -7.0, -2.0]), ([0.9, 0.6], [-10.0, -3.0])])
def test_kdv_solves_pde(ks, xs):
    r = fd_residual(lambda x, t: S.kdv_n_soliton(x, t, ks, xs), *PTS, 1e-2,
                    lambda u, ux, uxx, uxxx, ut, utt: ut + 6 * u * ux + uxxx)
    assert np.abs(r).max() < 1e-4


def test_burgers_cole_hopf_solves_pde():
    nu = 0.2
    x, t = np.meshgrid(np.linspace(-9, 9, 73), np.linspace(0.5, 4.5, 9), indexing="ij")
    r = fd_residual(lambda x, t: S.burgers_cole_hopf(x, t, [1.2, 0.1, -0.9], [-4.0, 1.0], nu), x, t, 1e-3,
                    lambda u, ux, uxx, uxxx, ut, utt: ut + u * ux - nu * uxx)
    assert np.abs(r).max() < 1e-6


def test_heat_and_wave_solve_pde():
    D, c, k = 0.1, 1.3, 3
    r = fd_residual(lambda x, t: np.exp(-D * k * k * t) * np.cos(k * x + 0.3), *PTS, 1e-3,
                    lambda u, ux, uxx, uxxx, ut, utt: ut - D * uxx)
    assert np.abs(r).max() < 1e-6
    r = fd_residual(lambda x, t: np.sin(k * (x - c * t) + 0.2), *PTS, 1e-3,
                    lambda u, ux, uxx, uxxx, ut, utt: utt - c * c * uxx)
    assert np.abs(r).max() < 1e-5


def test_burgers_spectral_converges_and_conserves_mass():
    u0 = lambda x: np.sin(x) + 0.3 * np.sin(2 * x + 1.0)            # noqa: E731
    a, _ = S.burgers_spectral(u0, 0.05, 2.5, n_fine=256, substeps=16)
    b, _ = S.burgers_spectral(u0, 0.05, 2.5, n_fine=512, substeps=32)
    assert np.abs(a - b).max() < 1e-4                                  # resolution + time-step convergence
    assert np.abs(a.mean(axis=0)).max() < 1e-10                       # periodic Burgers conserves the mean (here 0)
    # and the first output equals the initial condition advanced by half an output interval (smooth start)
    x = S.centres(0.0, 2 * math.pi)
    assert np.abs(a[:, 0] - u0(x)).max() < 0.05
