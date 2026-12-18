"""The .acpu token file: 23 bits per patch, no pickle, no continuous data.

Layout (all integers little-endian):

  offset 0      4 B   magic b"ACPU"
  offset 4      2 B   u16 format version (1)
  offset 6      4 B   u32 header length H, 1 <= H <= 65,536
  offset 10     H B   header: UTF-8 JSON object (schema below)
  offset 10+H   P B   payload, P = ceil(23 n / 8); the file ends exactly here

Payload: one 23-bit word per patch, word = morph_id | (amp_id << 13) (morph 0..8191, amp 0..1023), in leaf order.
Words are concatenated into one bitstream, least significant bit first: bit j of word i is stream bit 23 i + j, and
stream bit k is bit (k mod 8) of payload byte floor(k / 8) (LSB = bit 0). The 8 P - 23 n trailing pad bits are zero
and checked. A 128x128 field has n = 1,024 tokens and P = 2,944 bytes, no padding.

The header records everything needed to regenerate the fixed geometry and invert the normalisation (see HEADER_KEYS);
the model weights are referenced by SHA256 only.
"""
from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAGIC = b"ACPU"
VERSION = 1
FORMAT = "ariadne-cpu-tokens"
MORPH_BITS, AMP_BITS = 13, 10
WORD_BITS = MORPH_BITS + AMP_BITS
MAX_HEADER = 1 << 16
PREFIX = struct.Struct("<4sHI")
LEAF_ORDER = "leaf=bi*(W/p)+bj; slot=ki*p+kj"
FRAME = "cell centre ((i+0.5)/max(H,W), (j+0.5)/max(H,W))"
HEADER_KEYS = {
    "format": str, "version": int, "grid": dict, "field": dict, "normalisation": dict, "tokens": dict, "model": dict,
    "encoder": dict,
}


class TokenFileError(ValueError):
    """The file is not a valid .acpu file (or is incompatible with what the caller expects)."""


def payload_bytes(n: int) -> int:
    return math.ceil(WORD_BITS * int(n) / 8)


def pack(morph, amp) -> bytes:
    """(n,) morph ids and (n,) amp ids -> the bitstream payload."""
    m = np.asarray(morph)
    a = np.asarray(amp)
    if m.ndim != 1 or a.shape != m.shape:
        raise ValueError(f"morph / amp must be equal-length 1-D arrays, got {m.shape} / {a.shape}")
    if not (np.issubdtype(m.dtype, np.integer) and np.issubdtype(a.dtype, np.integer)):
        raise ValueError("token ids must be integers")
    m = m.astype(np.int64)
    a = a.astype(np.int64)
    if m.size and (m.min() < 0 or m.max() >= 1 << MORPH_BITS or a.min() < 0 or a.max() >= 1 << AMP_BITS):
        raise ValueError("token id out of range (morph 0..8191, amp 0..1023)")
    words = (m | (a << MORPH_BITS)).astype(np.uint32)
    bits = ((words[:, None] >> np.arange(WORD_BITS, dtype=np.uint32)) & 1).astype(np.uint8).ravel()
    return np.packbits(bits, bitorder="little").tobytes()


def unpack(payload: bytes, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Payload -> (morph (n,) int64, amp (n,) int64); checks length and zero padding."""
    n = int(n)
    if n < 0 or len(payload) != payload_bytes(n):
        raise TokenFileError(f"payload is {len(payload)} bytes, {n} tokens need {payload_bytes(n)}")
    bits = np.unpackbits(np.frombuffer(payload, np.uint8), bitorder="little")
    if bits[WORD_BITS * n:].any():
        raise TokenFileError("nonzero padding bits")
    weights = np.int64(1) << np.arange(WORD_BITS, dtype=np.int64)
    w = bits[:WORD_BITS * n].reshape(n, WORD_BITS).astype(np.int64) @ weights
    return w & ((1 << MORPH_BITS) - 1), w >> MORPH_BITS


@dataclass
class Encoded:
    """Tokens of one field plus the header that makes them decodable."""
    morph: np.ndarray
    amp: np.ndarray
    header: dict = field(default_factory=dict)

    @property
    def n_tokens(self) -> int:
        return int(self.morph.size)


def _req(d, key, typ, where):
    if key not in d:
        raise TokenFileError(f"header {where}: missing {key!r}")
    v = d[key]
    ok = isinstance(v, typ) and not (typ in (int, float) and isinstance(v, bool))
    if typ is float:
        ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    if not ok:
        raise TokenFileError(f"header {where}: {key!r} has type {type(v).__name__}, expected {typ.__name__}")
    return v


def validate_header(h: dict, expect_shape=(128, 128)) -> None:
    """Structural checks that need no model. expect_shape=None accepts any positive shape divisible by the patch."""
    if not isinstance(h, dict):
        raise TokenFileError("header is not a JSON object")
    for k, t in HEADER_KEYS.items():
        _req(h, k, t, "top")
    if h["format"] != FORMAT or h["version"] != VERSION:
        raise TokenFileError(f"unsupported format {h['format']!r} version {h['version']!r}")
    g = h["grid"]
    shape = _req(g, "shape", list, "grid")
    p = _req(g, "patch", int, "grid")
    if len(shape) != 2 or not all(isinstance(s, int) and not isinstance(s, bool) and s > 0 for s in shape):
        raise TokenFileError(f"grid shape {shape!r} must be two positive integers")
    if p <= 0 or shape[0] % p or shape[1] % p:
        raise TokenFileError(f"grid shape {shape} not divisible into {p}x{p} patches")
    if expect_shape is not None and tuple(shape) != tuple(expect_shape):
        raise TokenFileError(f"grid shape {tuple(shape)} not supported (this version decodes {tuple(expect_shape)})")
    _req(g, "overlap", float, "grid")
    _req(g, "knn", int, "grid")
    if g.get("leaf_order") != LEAF_ORDER or g.get("frame") != FRAME:
        raise TokenFileError("unknown leaf order or coordinate frame")
    f = h["field"]
    if _req(f, "dtype", str, "field") != "float32":
        raise TokenFileError(f"field dtype {f['dtype']!r} unsupported")
    _req(f, "units", str, "field")
    axes = _req(f, "axes", list, "field")
    if len(axes) != 2 or not all(isinstance(a, str) for a in axes):
        raise TokenFileError("field axes must be two strings")
    from ariadne_cpu.normalise import from_dict          # no torch import
    try:
        from_dict(h["normalisation"])
    except ValueError as ex:
        raise TokenFileError(str(ex)) from None
    t = h["tokens"]
    n = _req(t, "count", int, "tokens")
    if n != (shape[0] // p) * (shape[1] // p):
        raise TokenFileError(f"token count {n} != patches of a {shape} grid")
    if (_req(t, "morph_bits", int, "tokens"), _req(t, "amp_bits", int, "tokens")) != (MORPH_BITS, AMP_BITS):
        raise TokenFileError("unsupported token bit widths")
    if _req(t, "payload_bytes", int, "tokens") != payload_bytes(n):
        raise TokenFileError("payload_bytes inconsistent with token count")
    if _req(t, "pad_bits", int, "tokens") != 8 * payload_bytes(n) - WORD_BITS * n:
        raise TokenFileError("pad_bits inconsistent with token count")
    m = h["model"]
    s = _req(m, "checkpoint_sha256", str, "model")
    if len(s) != 64 or any(c not in "0123456789abcdef" for c in s):
        raise TokenFileError("model.checkpoint_sha256 must be 64 lowercase hex digits")
    _req(m, "upstream_commit", str, "model")
    if _req(h["encoder"], "precision", str, "encoder") not in ("fp32", "bf16"):
        raise TokenFileError("encoder.precision must be fp32 or bf16")


def tokens_header(n: int) -> dict:
    return dict(count=int(n), morph_bits=MORPH_BITS, amp_bits=AMP_BITS, word="morph | amp << 13",
                bit_order="lsb-first", payload_bytes=payload_bytes(n),
                pad_bits=8 * payload_bytes(n) - WORD_BITS * int(n))


def dumps(enc: Encoded, expect_shape=(128, 128)) -> bytes:
    validate_header(enc.header, expect_shape)
    if enc.n_tokens != enc.header["tokens"]["count"]:
        raise TokenFileError("token arrays do not match header count")
    hb = json.dumps(enc.header, separators=(",", ":"), sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    if not 1 <= len(hb) <= MAX_HEADER:
        raise TokenFileError(f"header is {len(hb)} bytes (limit {MAX_HEADER})")
    return PREFIX.pack(MAGIC, VERSION, len(hb)) + hb + pack(enc.morph, enc.amp)


def _reject_constant(c):
    raise TokenFileError(f"non-finite {c} in header")


def _no_duplicate_keys(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise TokenFileError(f"duplicate header key {k!r}")
        d[k] = v
    return d


def loads(data: bytes, expect_shape=(128, 128)) -> Encoded:
    if len(data) < PREFIX.size:
        raise TokenFileError("file too short")
    magic, ver, hl = PREFIX.unpack_from(data)
    if magic != MAGIC:
        raise TokenFileError("not an .acpu file (bad magic)")
    if ver != VERSION:
        raise TokenFileError(f"unsupported .acpu version {ver}")
    if not 1 <= hl <= MAX_HEADER:
        raise TokenFileError(f"header length {hl} out of bounds")
    if len(data) < PREFIX.size + hl:
        raise TokenFileError("truncated header")
    try:
        h = json.loads(data[PREFIX.size:PREFIX.size + hl].decode("utf-8"), parse_constant=_reject_constant,
                       object_pairs_hook=_no_duplicate_keys)
    except TokenFileError:
        raise
    except (ValueError, RecursionError) as ex:       # JSONDecodeError, UnicodeDecodeError, int-digit limit, nesting
        raise TokenFileError(f"header is not valid UTF-8 JSON: {type(ex).__name__}: {str(ex)[:200]}") from None
    validate_header(h, expect_shape)
    payload = data[PREFIX.size + hl:]
    if len(payload) != h["tokens"]["payload_bytes"]:
        raise TokenFileError(f"payload is {len(payload)} bytes, header says {h['tokens']['payload_bytes']}")
    morph, amp = unpack(payload, h["tokens"]["count"])
    return Encoded(morph, amp, h)


def write(enc: Encoded, path, expect_shape=(128, 128)) -> int:
    data = dumps(enc, expect_shape)
    Path(path).write_bytes(data)
    return len(data)


def read(path, expect_shape=(128, 128)) -> Encoded:
    p = Path(path)
    size = p.stat().st_size
    if size > PREFIX.size + MAX_HEADER + payload_bytes(1 << 24):
        raise TokenFileError(f"file is {size} bytes: too large to be an .acpu file")
    return loads(p.read_bytes(), expect_shape)
