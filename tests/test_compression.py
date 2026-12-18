from __future__ import annotations

import numpy as np
import pytest

from ariadne_cpu import compressors as C
from ariadne_cpu.compression_bench import match, point, quality
from ariadne_cpu.fields import asymmetric_gaussian, kdv_soliton, sinusoid

X = kdv_soliton()


@pytest.mark.parametrize("c", C.baselines(), ids=lambda c: c.name)
def test_roundtrip_shape_and_selfcontained(c):
    k = None if c.knob is None else (16 if c.knob.integer else (8.0 if c.knob.increasing_rate else 1e-3))
    b = c.compress(X, k)
    y = type(c)().decompress(b)                                  # a fresh instance: nothing kept in memory
    assert y.shape == (128, 128) and y.dtype == np.float32 and np.isfinite(y).all()


@pytest.mark.parametrize("eb", [1e-2, 1e-4, 1e-6])
def test_error_bounds_hold(eb):
    for c in (C.SZ3Abs(), C.ZFPAccuracy()):
        for x in (X, sinusoid(), asymmetric_gaussian()):
            y = c.decompress(c.compress(x, eb))
            assert np.abs(y.astype(np.float64) - x).max() <= eb * (1 + 1e-6), c.name


def test_zstd_lossless_and_dct_full_is_exact():
    assert np.array_equal(C.Zstd().decompress(C.Zstd().compress(X)), X)
    d = C.DCTTruncate()
    assert np.abs(d.decompress(d.compress(X, 128)) - X).max() < 1e-5


def test_quality_near_zero_rule():
    q = quality(np.full((128, 128), 1e-4), np.full((128, 128), 1e-22), scale=1.0)
    assert q["rel_l1"] is None and q["rel_l2_anomaly"] is None and q["rmse"] == pytest.approx(1e-4)


class FakeMonotone(C.Compressor):
    """bytes = 100 k, error = 1 / k on a constant field (monotone)."""
    name = "fake_mono"
    knob = C.Knob("k", 1.0, 100.0, True, True)

    def compress(self, x, k=None):
        return b"x" * int(round(100 * k))

    def decompress(self, b):
        return (X + 1.0 / (len(b) / 100)).astype(np.float32)


class FakeNonMonotone(FakeMonotone):
    """Like FakeMonotone, but bytes jump up between k = 10 and 20 (as zfpy's fixed-rate mode does below 1 bit)."""
    name = "fake_nonmono"

    def compress(self, x, k=None):
        n = int(round(100 * k))
        return b"x" * (n if not 12 < k < 18 else 100000)


def test_match_error_bisects_to_target_on_monotone():
    c, scale = FakeMonotone(), 1.0
    from ariadne_cpu.compression_bench import knob_values
    sweep = [point(c, X, k, scale) for k in knob_values(c, 9)]
    target = point(c, X, 37.0, scale)["rmse"]                   # achievable target strictly inside the range
    m = match(c, X, scale, sweep, target, "rmse", "error")
    assert m["matched"] and m["monotone"] and m["point"]["rmse"] <= target
    assert m["achieved_over_target"] >= 0.99 and m["bisect_steps"] > 0


def test_match_flags_non_monotone_bracket():
    c, scale = FakeNonMonotone(), 1.0
    sweep = [point(c, X, k, scale) for k in (1.0, 10.0, 100.0)]
    target = point(c, X, 20.0, scale)["rmse"]                     # bracket 10..100 contains the jump
    m = match(c, X, scale, sweep, target, "rmse", "error")
    assert m["matched"] and m["point"]["rmse"] <= target            # never returns an infeasible point
    assert m["monotone"] is False and m["point"]["bytes"] < 100000   # jump detected, never selected


def test_unmatched_is_reported():
    c, scale = FakeMonotone(), 1.0
    sweep = [point(c, X, k, scale) for k in (1.0, 2.0)]
    m = match(c, X, scale, sweep, 1e-9, "rmse", "error")
    assert m["matched"] is False and m["point"] is None


class FakeRejectsSmallK(FakeMonotone):
    name = "fake_rejects"

    def compress(self, x, k=None):
        if k > 50:
            raise ValueError("knob out of range for this field")
        return super().compress(x, k)


def test_rejected_knob_values_are_recorded_not_fatal():
    from ariadne_cpu.compression_bench import compare_field, quality
    x = X
    ari = dict(bytes=3000, quality=quality(x + 0.05, x, 1.0))       # reachable at k >= 20 (< 50 rejected)
    res = compare_field([FakeRejectsSmallK()], x, 1.0, ari)["compressors"]["fake_rejects"]
    assert "error" not in res and any("error" in p for p in res["sweep"])
    assert res["matched_error"]["matched"] and res["matched_size"]["matched"]
