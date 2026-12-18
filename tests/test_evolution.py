from __future__ import annotations

import numpy as np
import pytest
import torch

from ariadne_cpu.integrable.evolution import LatentEvolution, Quantizer, ids_to_latents, rollout


@pytest.mark.model
def test_snap_roundtrips_valid_tokens(codec):
    rng = np.random.default_rng(0)
    m, a = rng.integers(0, 8192, (3, 1024)), rng.integers(0, 1024, (3, 1024))
    z = torch.from_numpy(ids_to_latents(codec, m, a))
    assert z.shape == (3, 9, 32, 32)
    q = Quantizer(codec)
    m2, a2 = q.ids(z)
    assert np.array_equal(m2.numpy(), m) and np.array_equal(a2.numpy(), a)
    assert torch.allclose(q.snap(z), z, atol=1e-6)


@pytest.mark.model
def test_latent_layout_matches_leaf_order(codec):
    """leaf b = bi * 32 + bj -> z[:, bi, bj]: bi along x (array axis 0), bj along t."""
    m, a = np.zeros(1024, np.int64), np.full(1024, 512)
    a[5 * 32 + 7] = 900
    z = ids_to_latents(codec, m, a)
    assert np.argmax(z[8].ravel()) == 5 * 32 + 7 and z[8, 5, 7] > 0.7


def test_model_is_equivariant_to_periodic_x_shifts():
    torch.manual_seed(0)
    model = LatentEvolution(width=16, depth=2).eval()
    z = torch.randn(1, 9, 32, 32)
    with torch.no_grad():
        a = model(torch.roll(z, 5, dims=2))
        b = torch.roll(model(z), 5, dims=2)
    assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.model
def test_rollout_stays_on_valid_tokens(codec):
    torch.manual_seed(0)
    q = Quantizer(codec)
    z0 = q.snap(torch.randn(2, 9, 32, 32))
    zs = rollout(LatentEvolution(width=16, depth=2), q, z0, steps=3)
    for z in zs:
        assert torch.allclose(q.snap(z), z, atol=1e-6)
