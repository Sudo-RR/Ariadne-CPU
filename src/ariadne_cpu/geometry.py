"""Fixed 2D-grid geometry, built once per process with upstream's own (vendored) Grid2DBuilder.

encode_batch(y)  the batch upstream eval builds for a whole-field window: Grid2DBuilder.window -> collate_windows
                 (prepare() is a plain to_device for grids; tensors are created on the CPU already).
decode_batch()   the same geometry WITHOUT any value-derived or encoder-only entry: only the keys decode_ctx reads.
                 Any accidental use of leaf_val / leaf_pos / q_val at decode time raises KeyError.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ariadne_cpu._upstream.dataloader.region_patches import collate
from ariadne_cpu._upstream.joint.windows import GRID_BLOCK, KNN, OVERLAP, Grid2DBuilder, collate_windows

SHAPE = (128, 128)
PATCH = GRID_BLOCK[2]
DECODE_KEYS = ("leaf_logh", "leaf_logn", "e_src", "e_dst", "e_rel", "e_logr", "p_pt", "p_leaf", "p_u", "p_own")
ENCODER_ONLY = ("leaf_val", "leaf_pos", "leaf_mask", "q_val")


@lru_cache(maxsize=4)
def builder(shape=SHAPE) -> Grid2DBuilder:
    return Grid2DBuilder(tuple(shape), PATCH, OVERLAP, KNN)


def grid_info(shape=SHAPE) -> dict:
    return dict(shape=list(shape), patch=PATCH, overlap=float(OVERLAP), knn=int(KNN))


def scatter_index(shape=SHAPE) -> np.ndarray:
    """(Q,) C-order pixel index of each decoded value (upstream: builder.gl.carve[q_leaf, q_slot])."""
    g = builder(shape).geo
    idx = builder(shape).gl.carve[g["q_leaf"], g["q_slot"]]
    n = int(np.prod(shape))
    if len(idx) != n or len(np.unique(idx)) != n:
        raise RuntimeError("decoded points do not cover the grid exactly once")
    return idx


def encode_batch(y: np.ndarray, shape=SHAPE) -> dict:
    w = builder(shape).window(np.ascontiguousarray(y, np.float32), dict(ds="ariadne_cpu", field="u"))
    return collate_windows([w])


@lru_cache(maxsize=4)
def _decode_batch(shape) -> dict:
    g = builder(shape).geo
    w = {k: g[k] for k in DECODE_KEYS}
    w["leaf_dim3"] = np.zeros(len(g["leaf_logh"]), np.float32)        # 2D: dim3 = 0 (windows.finish)
    w["n_q"] = g["n_q"]
    b = collate([w])
    del b["q_win"]
    return b


def local_decoder_inputs(shape=SHAPE):
    """Phase-A (patch-local) decoding inputs, all geometry: canonical in-patch positions (L, 16, 3) and the
    (leaf, slot) of every output point, in the same order as decode_ctx's output."""
    import torch
    g = builder(shape).geo
    return (torch.from_numpy(np.ascontiguousarray(g["leaf_pos"])), torch.from_numpy(g["q_leaf"]),
            torch.from_numpy(g["q_slot"]))


def decode_batch(shape=SHAPE) -> dict:
    b = _decode_batch(tuple(shape))
    if any(k in b for k in ENCODER_ONLY):
        raise RuntimeError("decode batch must not carry values")
    return dict(b)                                                     # shallow copy; tensors are never mutated
