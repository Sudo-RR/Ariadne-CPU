"""Our batches are bitwise the batches upstream eval builds for a whole 128x128 field."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from ariadne_cpu import geometry
from ariadne_cpu.fields import asymmetric_gaussian


@pytest.mark.upstream
def test_encode_batch_bitwise_equals_upstream(upstream):
    W = upstream["windows"]
    y = asymmetric_gaussian()
    bld = W.Grid2DBuilder((128, 128), W.GRID_BLOCK[2], W.OVERLAP, W.KNN)
    ref = W.collate_windows([bld.window(y, dict(ds="x", field="u"))])
    ours = geometry.encode_batch(y)
    assert set(ref) == set(ours)
    for k, v in ref.items():
        if torch.is_tensor(v):
            assert v.dtype == ours[k].dtype and v.shape == ours[k].shape, k
            assert torch.equal(v, ours[k]), k
    assert np.array_equal(bld.gl.carve, geometry.builder().gl.carve)


@pytest.mark.upstream
def test_decode_batch_is_value_free_subset(upstream):
    y = asymmetric_gaussian()
    full = geometry.encode_batch(y)
    dec = geometry.decode_batch()
    assert not set(geometry.ENCODER_ONLY) & set(dec)
    for k, v in dec.items():
        assert torch.equal(v, full[k]), k


def test_scatter_index_covers_grid_once():
    idx = geometry.scatter_index()
    assert idx.shape == (128 * 128,)
    assert np.array_equal(np.sort(idx), np.arange(128 * 128))
    g = geometry.builder()
    # leaf b = bi*32 + bj holds pixels (4bi+ki, 4bj+kj), slot ki*4+kj
    assert g.gl.carve[33, 5] == (4 * 1 + 1) * 128 + (4 * 1 + 1)


def test_graph_sizes():
    b = geometry.decode_batch()
    assert b["leaf_logh"].shape == (1024,)
    assert b["e_src"].numel() == 12864 and b["p_pt"].numel() == 36100
