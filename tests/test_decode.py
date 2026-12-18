"""Encode / decode against the unmodified upstream model (FP32, CPU, same threads)."""
from __future__ import annotations

import hashlib
import subprocess
import sys

import numpy as np
import pytest
import torch

from ariadne_cpu import geometry, normalise
from ariadne_cpu.fields import FIXTURES

pytestmark = pytest.mark.model


def upstream_reconstruct(upstream, model, y):
    W, mp = upstream["windows"], upstream["mp"]
    bld = W.Grid2DBuilder((128, 128), W.GRID_BLOCK[2], W.OVERLAP, W.KNN)
    w = bld.window(y, dict(ds="x", field="u"))
    b = W.collate_windows([w])
    with mp.precision_mode("fp32", torch.device("cpu")):
        pred, tk = model.reconstruct(b, chunk=1 << 18)
    grid = np.empty(y.size, np.float64)
    grid[bld.gl.carve[w["q_leaf"], w["q_slot"]]] = pred.double().numpy()
    return grid.reshape(y.shape), tk


@pytest.mark.upstream
@pytest.mark.parametrize("name", ["sinusoid", "asym_gaussian", "kdv_soliton"])
def test_parity_with_upstream(codec, upstream, upstream_model, name):
    y = FIXTURES[name]()
    ref, tk = upstream_reconstruct(upstream, upstream_model, y)
    enc = codec.encode(y)
    assert np.array_equal(enc.morph, tk["morph_idx"].numpy())
    assert np.array_equal(enc.amp, tk["amp_idx"].numpy())
    z = codec.latents(enc.morph, enc.amp)
    assert (z - tk["z"]).abs().max().item() <= 1e-6
    rec = codec.decode_normalised(enc.morph, enc.amp)
    np.testing.assert_allclose(rec, ref, rtol=1e-4, atol=1e-5)


def test_geometry_only_decode_equals_full_batch_decode(codec):
    y = FIXTURES["sinusoid"]()
    full = geometry.encode_batch(y)
    enc = codec.encode(y)
    z = codec.latents(enc.morph, enc.amp)
    with torch.no_grad():
        a, _ = codec.model.decode_ctx(z, full, chunk=1 << 18)
        b, _ = codec.model.decode_ctx(z, geometry.decode_batch(), chunk=1 << 18)
    assert torch.equal(a, b)


def test_physical_units_affine(codec):
    x = 300.0 + 25.0 * FIXTURES["asym_gaussian"]()
    norm = normalise.Affine(300.0, 25.0)
    enc = codec.encode(x, normalisation=norm, units="K")
    rec = codec.decode(enc)
    assert rec.dtype == np.float32 and rec.shape == (128, 128)
    direct = 300.0 + 25.0 * codec.decode_normalised(enc.morph, enc.amp)
    assert np.allclose(rec, direct, rtol=0, atol=1e-4)
    assert np.abs(rec - x).max() < 25.0 * 0.05


def test_independent_process_decode(codec, checkpoint, tmp_path):
    y = FIXTURES["kdv_soliton"]()
    enc = codec.encode(y, units="1", axes=("x", "t"))
    in_mem = codec.decode(enc)
    path = tmp_path / "k.acpu"
    codec.save(enc, path)
    del y, enc
    out = tmp_path / "rec.npy"
    r = subprocess.run([sys.executable, "-m", "ariadne_cpu.cli", "decode", str(path), str(out), "--checkpoint",
                        str(checkpoint), "--threads", "4"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rec = np.load(out, allow_pickle=False)
    assert np.allclose(rec, in_mem, rtol=0, atol=1e-6)


def test_input_validation(codec):
    good = FIXTURES["sinusoid"]()
    for bad, err in [(good.T[:, :64], ValueError), (good[None], ValueError), (good.astype(np.int32), TypeError),
                     (good.tolist(), TypeError), (np.zeros((256, 256), np.float32), ValueError)]:
        with pytest.raises(err):
            codec.encode(bad)
    nan = good.copy()
    nan[3, 4] = np.nan
    with pytest.raises(ValueError):
        codec.encode(nan)


def test_checkpoint_mismatch_rejected(codec):
    enc = codec.encode(FIXTURES["constant"]())
    enc.header["model"]["checkpoint_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="checkpoint"):
        codec.decode(enc)


def test_unknown_checkpoint_refused(tmp_path):
    from ariadne_cpu import Tokenizer
    f = tmp_path / "x.pt"
    f.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="SHA256"):
        Tokenizer.from_checkpoint(f)


def test_codebook_buffers_unchanged(codec):
    def digest():
        return {k: hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest()
                for k, v in codec.model.tok.morph_q.state_dict().items()}
    before = digest()
    codec.decode(codec.encode(FIXTURES["near_constant"]()))
    assert digest() == before
    assert all(t.device.type == "cpu" for t in codec.model.parameters())
    assert not codec.model.training


@pytest.mark.parametrize("key,val", [("overlap", 0.7), ("knn", 8), ("patch", 8), ("shape", [128, 64])])
def test_header_geometry_must_match_decoder(codec, key, val):
    """A header claiming a different geometry than the decoder's fixed one is refused (Phase II A3 audit)."""
    enc = codec.encode(FIXTURES["sinusoid"]())
    enc.header["grid"][key] = val
    with pytest.raises(ValueError):
        codec.decode(enc)
