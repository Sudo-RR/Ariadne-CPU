from __future__ import annotations

import numpy as np
import pytest

from ariadne_cpu.integrable import kdv_data, windows
from ariadne_cpu.physics import kdv


@pytest.mark.parametrize("stride", [128, 64, 32])
def test_stitch_of_exact_windows_is_identity(stride):
    rng = np.random.default_rng(0)
    u = rng.standard_normal((128, 512))
    ws, starts = windows.windows(u, stride)
    assert starts[-1] + 128 == 512 and all(w.shape == (128, 128) for w in ws)
    assert np.allclose(windows.stitch(ws, starts), u, atol=1e-12)


def test_hann_partition_of_unity_at_half_stride():
    h = windows.hann()
    assert np.allclose(h[:64] + h[64:], 1.0)


@pytest.mark.parametrize("kind", ["soliton", "bumps"])
def test_trajectory_deterministic_and_conservative(kind):
    a = kdv_data.trajectory(kind, "pilot", 0, n_rows=64)
    b = kdv_data.trajectory(kind, "pilot", 0, n_rows=64)
    assert a.u.shape == (128, 64) and np.array_equal(a.u, b.u)
    # I1 (mass) on the 128-point samples equals the exact mass up to aliasing of modes beyond the 128-point Nyquist:
    # bound ~ exp(-pi k_N / (2 kappa_max)), k_N = pi 128 / L, kappa_max = 1.05  ->  ~3e-7 (relative)
    Q = kdv.charges(a.u.T, kdv_data.L)
    bound = np.exp(-np.pi * (np.pi * 128 / kdv_data.L) / (2 * 1.05))
    assert np.abs(Q[:, 0] - Q[0, 0]).max() < 10 * bound * max(1.0, abs(Q[0, 0]))
    assert np.isfinite(a.u).all() and a.u.max() > 0.1
