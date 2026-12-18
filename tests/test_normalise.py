import numpy as np
import pytest

from ariadne_cpu import normalise
from ariadne_cpu.fields import FIXTURES


def test_affine_roundtrip_float64():
    x = np.random.default_rng(0).normal(3.0, 7.0, (128, 128))
    n = normalise.Affine(3.0, 7.0)
    y = (x - 3.0) / 7.0                                           # float64 forward without the float32 cast
    assert np.allclose(n.inverse(y), x, rtol=1e-12, atol=0)
    assert n.forward(x).dtype == np.float32
    assert np.allclose(n.inverse(n.forward(x)), x, rtol=0, atol=7.0 * 2 ** -20 * np.abs(y).max())


def test_fit_and_constant_safe():
    a = normalise.Affine.fit([FIXTURES["sinusoid"]()])
    assert a.scale > 0
    c = normalise.Affine.fit([FIXTURES["constant"](0.7)])
    assert c.scale == 1.0 and abs(c.center - 0.7) < 1e-6
    with pytest.raises(ValueError):
        normalise.Affine.fit([np.array([1.0, np.nan])])
    with pytest.raises(ValueError):
        normalise.Affine.fit([])


@pytest.mark.parametrize("bad", [(0.0, 0.0), (0.0, -1.0), (np.nan, 1.0), (0.0, np.inf)])
def test_affine_rejects_bad(bad):
    with pytest.raises(ValueError):
        normalise.Affine(*bad)


def test_records():
    for n in (normalise.Identity(), normalise.Affine(-2.5, 0.125)):
        assert normalise.from_dict(n.to_dict()) == n
    for bad in ({}, {"kind": "asinh"}, {"kind": "affine", "center": 0}, {"kind": "affine", "center": "0", "scale": 1},
                {"kind": "identity", "x": 1}, {"kind": "affine", "center": 0, "scale": True}):
        with pytest.raises(ValueError):
            normalise.from_dict(bad)
    assert normalise.parse("affine:1.5,2") == normalise.Affine(1.5, 2.0)
    assert normalise.parse("identity") == normalise.Identity()
