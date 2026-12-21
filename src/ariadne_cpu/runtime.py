"""CPU runtime around the official Ariadne checkpoint: load, encode a 128x128 field to tokens, decode tokens.

Encode = upstream JointTokenizer.tokens(batch, use_ctx=phase == "B"), the same call reconstruct() makes; phase-B
checkpoints decode with decode_ctx (context decoder), phase-A checkpoints with the patch-local decoder, as upstream.
Decode = upstream JointTokenizer.decode_ctx(z, geometry) with z rebuilt from the token ids alone:

  morph part  (morph_q.embed[morph_id] / morph_q.scale) * tok.fsq_scale    (CosineVQ output * fsq_scale), or
              morph_q.indices_to_codes(morph_id) * tok.fsq_scale              (FSQ morphology, e.g. fresh models)
  amp part    amp_q.indices_to_codes(amp_id) * tok.amp_scale              (FSQ dequantisation, rate_distortion.py)

Upstream's own z carries straight-through arithmetic (zn + (q - zn)), so the rebuilt z equals it to a few float32 ULP,
not always bitwise. Everything runs on the CPU, in FP32 by default (precision_mode("fp32")); BF16 is experimental.
"""
from __future__ import annotations

import hashlib
import json
import math
import warnings
from pathlib import Path

import numpy as np
import torch

from ariadne_cpu import __version__, geometry, tokenfile
from ariadne_cpu._upstream.joint.model import build_from_checkpoint
from ariadne_cpu._upstream.model.mixed_precision import precision_mode
from ariadne_cpu.normalise import Y_WARN, Identity, from_dict
from ariadne_cpu.tokenfile import Encoded

UPSTREAM_COMMIT = "a982ee125cff0cd341e9638f27ab65c837f6e191"
# The official checkpoint (upstream weights/ariadne_final.pt @ a982ee1, 62,049,699 bytes, CC BY-NC 4.0).
KNOWN_CHECKPOINTS = {
    "6d3738e7af2680d270db579d7ece4c09bf9b7351f23c75abdbd13820fa2348bd": "ariadne_final.pt @ a982ee1",
}
PRECISIONS = ("fp32", "bf16")
CPU = torch.device("cpu")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _numpy_safe_globals():
    """NumPy array / dtype / scalar reconstructors: data only, no code execution. Upstream training checkpoints
    (train_joint.py) store NumPy arrays (RNG state, statistics) next to the tensors."""
    import numpy._core.multiarray as ma
    g = [ma._reconstruct, ma.scalar, np.ndarray, np.dtype]
    g += [getattr(np.dtypes, n) for n in dir(np.dtypes) if n.endswith("DType")]
    return g


def load_checkpoint(path):
    """torch.load with weights_only=True; if the file holds NumPy arrays, retry with ONLY NumPy's array / dtype /
    scalar reconstructors allow-listed. Arbitrary pickled objects are never loaded."""
    import pickle
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:
        with torch.serialization.safe_globals(_numpy_safe_globals()):
            return torch.load(path, map_location="cpu", weights_only=True)


def validate_field(field, shape=geometry.SHAPE) -> np.ndarray:
    if not isinstance(field, np.ndarray):
        raise TypeError(f"field must be a numpy array, got {type(field).__name__}")
    if field.dtype.kind != "f":
        raise TypeError(f"field must have a real floating dtype, got {field.dtype}")
    if field.ndim != 2:
        raise ValueError(f"field must be 2-D, got {field.ndim}-D {field.shape}")
    if tuple(field.shape) != tuple(shape):
        raise ValueError(f"field shape {field.shape} not supported: this version encodes exactly {tuple(shape)} "
                         "(the checkpoint's 2D grid resolution); nothing is resized or transposed")
    if not np.isfinite(field).all():
        raise ValueError("field contains NaN or infinite values")
    return field


class Tokenizer:
    """The Ariadne-CPU codec. Create with Tokenizer.from_checkpoint(path)."""

    def __init__(self, model, checkpoint_sha256: str, threads: int | None, precision: str):
        self.model = model
        self.checkpoint_sha256 = checkpoint_sha256
        self.threads = threads
        self.precision = precision

    # ── construction ────────────────────────────────────────────────────────
    @classmethod
    def from_checkpoint(cls, path, threads: int | None = None, precision: str = "fp32",
                        allow_unknown_checkpoint: bool = False) -> "Tokenizer":
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}")
        if precision == "bf16":
            warnings.warn("bf16 is experimental on CPU: tokens may differ from the fp32 reference", stacklevel=2)
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        digest = sha256_file(path)
        if digest not in KNOWN_CHECKPOINTS and not allow_unknown_checkpoint:
            raise ValueError(f"checkpoint {path} has SHA256 {digest}, not the official Ariadne checkpoint "
                             f"({', '.join(KNOWN_CHECKPOINTS)}); pass allow_unknown_checkpoint=True to load it anyway")
        if threads is not None:
            if int(threads) < 1:
                raise ValueError("threads must be >= 1")
            torch.set_num_threads(int(threads))
        ck = load_checkpoint(path)
        model = build_from_checkpoint(ck, "cpu")
        if model.phase not in ("A", "B"):
            raise ValueError(f"unknown checkpoint phase {model.phase!r}")
        for t in list(model.parameters()) + list(model.buffers()):
            if t.device.type != "cpu":
                raise RuntimeError(f"model tensor on {t.device}")
        model.requires_grad_(False)
        return cls(model, digest, threads, precision)

    # ── encode ──────────────────────────────────────────────────────────────
    def _tokens(self, field, norm) -> dict:
        field = validate_field(field)
        y = norm.forward(field)
        if not np.isfinite(y).all():
            raise ValueError("normalised field is not finite")
        ymax = float(np.abs(y).max())
        if ymax > Y_WARN:
            warnings.warn(f"normalised |y| reaches {ymax:.3g} (> {Y_WARN}): beyond the grid2d training range, the "
                          "amplitude code may saturate; consider an Affine normalisation", stacklevel=3)
        b = geometry.encode_batch(y)
        with torch.no_grad(), precision_mode(self.precision, CPU):
            return self.model.tokens(b, use_ctx=(self.model.phase == "B"), grad=False)

    def encode_states(self, field, normalisation=None) -> dict:
        """Research access to the encoder: the token ids of encode() plus the continuous states of the same model call,
        per leaf in token order: zpre (L, 9) the encoder head output before quantisation, fc (L, 130) the patch
        features after the encoder context. -> dict(morph, amp, zpre, fc) of numpy arrays."""
        tk = self._tokens(field, normalisation if normalisation is not None else Identity())
        return dict(morph=tk["morph_idx"].to(torch.int64).numpy().copy(),
                    amp=tk["amp_idx"].to(torch.int64).numpy().copy(),
                    zpre=tk["zpre"].float().numpy().copy(), fc=tk["fc"].float().numpy().copy())

    def encode(self, field, normalisation=None, units: str = "", axes=("axis0", "axis1")) -> Encoded:
        """field (128, 128) physical values -> Encoded tokens + header.
        normalisation: Identity() (default) or Affine."""
        norm = normalisation if normalisation is not None else Identity()
        tk = self._tokens(field, norm)
        morph = tk["morph_idx"].to(torch.int64).numpy().copy()
        amp = tk["amp_idx"].to(torch.int64).numpy().copy()
        header = dict(
            format=tokenfile.FORMAT, version=tokenfile.VERSION,
            grid=dict(geometry.grid_info(), leaf_order=tokenfile.LEAF_ORDER, frame=tokenfile.FRAME),
            field=dict(dtype="float32", units=str(units), axes=[str(a) for a in axes]),
            normalisation=norm.to_dict(),
            tokens=tokenfile.tokens_header(morph.size),
            model=dict(checkpoint_sha256=self.checkpoint_sha256, upstream_commit=UPSTREAM_COMMIT, phase="B"),
            encoder=dict(precision=self.precision, threads=int(torch.get_num_threads()), torch=torch.__version__,
                         ariadne_cpu=__version__))
        tokenfile.validate_header(header)
        return Encoded(morph, amp, header)

    # ── tokens -> latents -> field ─────────────────────────────────────────
    def latents(self, morph, amp) -> torch.Tensor:
        """Token ids -> dequantised latent z (L, 9) fp32, from the codebook and the amplitude FSQ only."""
        tok = self.model.tok
        mi = torch.as_tensor(np.asarray(morph, np.int64))
        ai = torch.as_tensor(np.asarray(amp, np.int64))
        if mi.ndim != 1 or ai.shape != mi.shape:
            raise ValueError("morph / amp must be equal-length 1-D")
        if mi.numel() and (mi.min() < 0 or mi.max() >= tok.morph_q.codebook_size or ai.min() < 0
                           or ai.max() >= tok.amp_L):
            raise ValueError("token id out of the checkpoint's range")
        with torch.no_grad():
            mq = tok.morph_q
            if hasattr(mq, "embed"):                  # learned cosine-VQ codebook (the official checkpoint)
                zm = (mq.embed[mi] / mq.scale) * tok.fsq_scale
            elif hasattr(mq, "indices_to_codes"):     # FSQ morphology (upstream's default for a fresh model)
                zm = mq.indices_to_codes(mi).reshape(-1, tok.nm).float() * tok.fsq_scale
            else:
                raise NotImplementedError(f"morphology quantizer {type(mq).__name__} is not supported")
            za = tok.amp_q.indices_to_codes(ai).reshape(-1, 1).float() * tok.amp_scale
        return torch.cat([zm.float(), za], dim=-1)

    def decode_normalised(self, morph, amp) -> np.ndarray:
        """Tokens -> (128, 128) float64 in the model's normalised space. Uses only z and the fixed geometry."""
        z = self.latents(morph, amp)
        b = geometry.decode_batch()
        if z.shape[0] != b["leaf_logh"].shape[0]:
            raise ValueError(f"{z.shape[0]} tokens, the grid has {b['leaf_logh'].shape[0]} patches")
        with torch.no_grad(), precision_mode(self.precision, CPU):
            if self.model.phase == "B":
                out, _ = self.model.decode_ctx(z, b, chunk=1 << 18)
            else:                                  # phase A: the patch-local decoder (upstream reconstruct, phase A)
                pos, q_leaf, q_slot = geometry.local_decoder_inputs()
                rec, _, _ = self.model.decode_local(z, pos, gate=None)
                out = rec[q_leaf, q_slot]
        grid = np.empty(math.prod(geometry.SHAPE), np.float64)
        grid[geometry.scatter_index()] = out.double().numpy()
        return grid.reshape(geometry.SHAPE)

    def decode(self, enc: Encoded, dtype=np.float32) -> np.ndarray:
        """Encoded -> (128, 128) field in physical units (inverse normalisation in float64, then cast to dtype)."""
        tokenfile.validate_header(enc.header)
        g, want = enc.header["grid"], geometry.grid_info()
        for k in ("shape", "patch", "overlap", "knn"):
            if g[k] != want[k]:
                raise ValueError(f"token file grid {k}={g[k]!r}, this decoder's fixed geometry has {want[k]!r}")
        sha = enc.header["model"]["checkpoint_sha256"]
        if sha != self.checkpoint_sha256:
            raise ValueError(f"tokens were encoded with checkpoint {sha[:12]}..., this codec has "
                             f"{self.checkpoint_sha256[:12]}...")
        y = self.decode_normalised(enc.morph, enc.amp)
        return from_dict(enc.header["normalisation"]).inverse(y).astype(dtype)

    # ── files ───────────────────────────────────────────────────────────────
    @staticmethod
    def save(enc: Encoded, path) -> int:
        return tokenfile.write(enc, path)

    @staticmethod
    def load(path) -> Encoded:
        return tokenfile.read(path)


def describe(enc: Encoded) -> str:
    return json.dumps(enc.header, indent=1, sort_keys=True)
