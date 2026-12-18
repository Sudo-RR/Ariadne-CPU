"""KdV physics validated against exact solutions before any tokenizer is involved."""
from __future__ import annotations

import math

import numpy as np

from ariadne_cpu.physics import kdv


def periodic_n_soliton(g, t, kappas, x0s):
    """Exact line solution evaluated on the box, valid while every soliton stays > ~10/kappa from the box edges
    (sech^2 tails ~ exp(-2 kappa d) negligible there)."""
    return kdv.n_soliton(g.x, t, kappas, x0s)


def test_derivative_and_resample_exact_for_band_limited():
    g = kdv.PeriodicGrid(10.0, 64)
    u = np.sin(2 * math.pi * 3 * g.x / g.L) + 0.5 * np.cos(2 * math.pi * 5 * g.x / g.L)
    du = 2 * math.pi / g.L * (3 * np.cos(2 * math.pi * 3 * g.x / g.L) - 2.5 * np.sin(2 * math.pi * 5 * g.x / g.L))
    assert np.abs(kdv.derivative(u, g.L) - du).max() < 1e-12
    g2 = kdv.PeriodicGrid(10.0, 128)
    u2 = np.sin(2 * math.pi * 3 * g2.x / g.L) + 0.5 * np.cos(2 * math.pi * 5 * g2.x / g.L)
    assert np.abs(kdv.resample(u, 128) - u2).max() < 1e-12
    assert np.abs(kdv.resample(u2, 64) - u).max() < 1e-12


def test_single_soliton_matches_exact():
    g = kdv.PeriodicGrid(40.0, 256)
    k, x0 = 0.7, -8.0
    T = np.array([0.0, 1.0, 2.5])
    u = kdv.solve(periodic_n_soliton(g, 0.0, [k], [x0]), g.L, T, dt=2e-3)
    for i, t in enumerate(T):
        assert np.abs(u[i] - periodic_n_soliton(g, t, [k], [x0])).max() < 1e-6


def test_two_soliton_collision_matches_exact_and_converges():
    g = kdv.PeriodicGrid(60.0, 384)
    ks, xs = [1.0, 0.6], [-14.0, -4.0]
    T = np.array([0.5, 1.5, 3.0])                                    # the fast soliton overtakes the slow one
    exact = np.stack([periodic_n_soliton(g, t, ks, xs) for t in T])
    errs = []
    for dt in (4e-3, 2e-3):
        u = kdv.solve(periodic_n_soliton(g, 0.0, ks, xs), g.L, T, dt=dt)
        errs.append(np.abs(u - exact).max())
    assert errs[1] < 1e-6 and errs[1] <= errs[0]


def test_charges_conserved_and_match_closed_forms():
    g = kdv.PeriodicGrid(60.0, 384)
    ks, xs = [1.0, 0.75, 0.5], [-16.0, -8.0, 0.0]
    T = np.linspace(0, 3, 7)
    u0 = periodic_n_soliton(g, 0.0, ks, xs)
    drift = []
    for dt in (2e-3, 1e-3):
        Q = kdv.charges(kdv.solve(u0, g.L, T, dt=dt), g.L)
        drift.append(np.abs(Q - Q[0]).max(0) / np.abs(Q[0]))
    # measured: drift is time-discretisation error (independent of N), ~3.5e-8 at dt 2e-3 and ~1e-9 at 1e-3
    assert drift[1].max() < 1e-8
    assert (drift[1][1:] < drift[0][1:] / 16).all()                 # >= 4th-order convergence in dt (I2, I3)
    # closed forms for N solitons on the line: I1 = 4 sum k, I2 = 16/3 sum k^3, I3 = 32/5 sum k^5
    k = np.asarray(ks)
    np.testing.assert_allclose(Q[0], [4 * k.sum(), 16 / 3 * (k ** 3).sum(), 32 / 5 * (k ** 5).sum()], rtol=1e-6)


def test_lax_spectrum_gives_kappas_and_is_invariant():
    g = kdv.PeriodicGrid(60.0, 384)
    ks, xs = [1.0, 0.75, 0.5], [-16.0, -8.0, 0.0]
    T = np.array([0.0, 1.5, 3.0])
    u = kdv.solve(periodic_n_soliton(g, 0.0, ks, xs), g.L, T, dt=2e-3)
    for row in u:
        np.testing.assert_allclose(kdv.bound_state_kappas(row, g.L, threshold=0.05), ks, rtol=1e-6)


def test_find_solitons_positions():
    """Two well-separated independent solitons (in a Hirota 2-soliton the slower one's apparent position is shifted by
    -ln A / (2 k2), the collision phase shift, so its x2 parameter is not its position)."""
    g = kdv.PeriodicGrid(60.0, 384)
    u = periodic_n_soliton(g, 0.0, [1.0], [-12.0]) + periodic_n_soliton(g, 0.0, [0.6], [6.0])
    found = kdv.find_solitons(u, g.L, min_height=0.3)
    assert len(found) == 2
    (p1, h1), (p2, h2) = found
    assert abs(h1 - 2.0) < 0.02 and abs(h2 - 0.72) < 0.02
    assert abs(p1 + 12.0) < 0.02 and abs(p2 - 6.0) < 0.02


def test_wrong_equation_is_detected():
    """Control: the wrong nonlinear coefficient drifts from the exact solution (the tests above can fail)."""
    g = kdv.PeriodicGrid(40.0, 256)
    u0 = periodic_n_soliton(g, 0.0, [0.7], [-8.0])
    wrong = kdv.solve(0.5 * u0, g.L, [2.5], dt=2e-3)[0] * 2.0       # u/2 evolves like 3uu_x KdV, rescaled
    assert np.abs(wrong - periodic_n_soliton(g, 2.5, [0.7], [-8.0])).max() > 0.1


def test_data_pipeline_fine_solve_then_exact_resample_to_128():
    """Training data are solved on a fine grid (512 points) and point-sampled at the 128 Ariadne cell centres by
    evaluating the fine Fourier series; the samples match the exact solution there.
    (For information: solving DIRECTLY at 128
    points on L = 40 gives max error 2.3e-3 for kappa = 1.1, which is why data are not generated that way.)"""
    fine, coarse = kdv.PeriodicGrid(40.0, 512), kdv.PeriodicGrid(40.0, 128)
    u = kdv.solve(periodic_n_soliton(fine, 0.0, [1.1], [-8.0]), fine.L, [2.0], dt=1e-3)[0]
    assert np.abs(kdv.sample_to_grid(u, fine.L, 128) - periodic_n_soliton(coarse, 2.0, [1.1], [-8.0])).max() < 1e-6
    # resample() projects onto 128 modes (NOT point sampling): measurably different here
    assert np.abs(kdv.resample(u, 128) - periodic_n_soliton(coarse, 2.0, [1.1], [-8.0])).max() > 1e-6
