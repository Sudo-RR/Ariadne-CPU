"""Probe dataset: pairing across eps, counterfactual twins, control tokenizers (no checkpoint needed)."""
import numpy as np
import pytest

from ariadne_cpu import geometry
from ariadne_cpu.integrable import controls
from ariadne_cpu.integrable import probe_data as pd


def test_initial_conditions_are_paired_across_eps():
    for fam in pd.FAMILIES:
        assert pd.draw(fam, "test", 3) == pd.draw(fam, "test", 3)
    a = pd.trajectory("pair", 0.0, "test", 0)
    b = pd.trajectory("pair", 0.5, "test", 0)
    assert a.params == b.params and a.u.shape == b.u.shape == (128, 8 * 128)
    # same amplitudes and positions at t = 0 (only widths differ): the peak heights of the IC agree
    assert abs(a.u[:, 0].max() - b.u[:, 0].max()) < 0.05


def test_pair_window0_separated_and_kdv_counterfactual_exact():
    tr = pd.trajectory("pair", 0.0, "test", 1)
    V, info = pd.counterfactual(tr, 0)
    assert V is not None and info["d_min"] >= pd.D_SEP
    U = pd.windows(tr)[0]
    # KdV before the first collision: the twin (free translation of the fitted waves) matches to ~1e-4
    assert np.linalg.norm(U - V) / np.linalg.norm(V) < 1e-3


def test_raw_patches_follow_ariadne_leaf_order():
    y = np.arange(128 * 128, dtype=np.float64).reshape(128, 128)
    P = controls.raw_patches(y)
    # leaf b = bi * 32 + bj covers rows 4 bi..4 bi+3 (x) and columns 4 bj..4 bj+3 (t); slot ki * 4 + kj
    assert P[0 * 32 + 1, 1 * 4 + 2] == y[1, 4 + 2]
    assert P[5 * 32 + 7, 3 * 4 + 0] == y[5 * 4 + 3, 7 * 4]
    # exactly upstream's carve map (leaf, slot) -> C-order pixel used by Ariadne's encoder and decoder
    carve = np.asarray(geometry.builder().gl.carve)
    np.testing.assert_array_equal(P, y.reshape(-1)[carve])


def test_patchvq_roundtrip():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    fields = [rng.normal(size=(128, 128)) for _ in range(3)]
    vq = controls.PatchVQ.fit(fields, n_shape=32, max_patches=3000)
    s, a = vq.encode(fields[0])
    assert s.shape == a.shape == (1024,) and s.max() < 32 and 0 <= a.min() and a.max() < 1024
    D = vq.dequantise(s, a)
    assert D.shape == (1024, 16)
    np.testing.assert_array_equal(vq.encode(fields[0])[0], s)
