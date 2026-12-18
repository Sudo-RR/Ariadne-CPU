from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from ariadne_cpu import tokenfile as tf
from ariadne_cpu.tokenfile import Encoded, TokenFileError

SHA = "ab" * 32


def header(shape=(128, 128), p=4, **over):
    n = (shape[0] // p) * (shape[1] // p)
    h = dict(format=tf.FORMAT, version=tf.VERSION,
             grid=dict(shape=list(shape), patch=p, overlap=0.5, knn=12, leaf_order=tf.LEAF_ORDER, frame=tf.FRAME),
             field=dict(dtype="float32", units="m/s", axes=["x", "t"]),
             normalisation={"kind": "affine", "center": 1.0, "scale": 2.0},
             tokens=tf.tokens_header(n),
             model=dict(checkpoint_sha256=SHA, upstream_commit="a982ee1", phase="B"),
             encoder=dict(precision="fp32", threads=4))
    h.update(over)
    return h


def rand_tokens(n, seed=0):
    r = np.random.default_rng(seed)
    return r.integers(0, 8192, n), r.integers(0, 1024, n)


@pytest.mark.parametrize("n", [0, 1, 2, 3, 7, 8, 9, 1023, 1024])
def test_pack_roundtrip_and_size(n):
    m, a = rand_tokens(n, n)
    b = tf.pack(m, a)
    assert len(b) == (23 * n + 7) // 8
    m2, a2 = tf.unpack(b, n)
    assert np.array_equal(m, m2) and np.array_equal(a, a2)


def test_extremes_and_bit_order():
    m = np.array([0, 8191, 0, 8191])
    a = np.array([0, 1023, 1023, 0])
    m2, a2 = tf.unpack(tf.pack(m, a), 4)
    assert np.array_equal(m, m2) and np.array_equal(a, a2)
    # word 0 = 1 -> stream bit 0 -> byte 0 bit 0 (LSB first); word 1 = 1 -> stream bit 23 -> byte 2 bit 7
    assert tf.pack(np.array([1]), np.array([0])) == bytes([1, 0, 0])
    assert tf.pack(np.array([0, 1]), np.array([0, 0])) == bytes([0, 0, 0x80, 0, 0, 0])
    # amp occupies bits 13..22: amp 1 -> bit 13 -> byte 1 bit 5
    assert tf.pack(np.array([0]), np.array([1])) == bytes([0, 0x20, 0])
    assert tf.payload_bytes(1024) == 2944


def test_pack_rejects_out_of_range():
    for m, a in [([8192], [0]), ([0], [1024]), ([-1], [0]), ([0], [-1])]:
        with pytest.raises(ValueError):
            tf.pack(np.array(m), np.array(a))
    with pytest.raises(ValueError):
        tf.pack(np.array([0.5]), np.array([1]))


def test_nonzero_padding_rejected():
    b = bytearray(tf.pack(np.array([5]), np.array([7])))       # 23 bits -> 1 pad bit (bit 7 of byte 2)
    b[2] |= 0x80
    with pytest.raises(TokenFileError, match="padding"):
        tf.unpack(bytes(b), 1)


def test_file_roundtrip_128(tmp_path):
    m, a = rand_tokens(1024)
    enc = Encoded(m, a, header())
    n = tf.write(enc, tmp_path / "f.acpu")
    data = (tmp_path / "f.acpu").read_bytes()
    assert n == len(data) and len(data) - 2944 == 10 + struct.unpack_from("<I", data, 6)[0]
    back = tf.read(tmp_path / "f.acpu")
    assert np.array_equal(back.morph, m) and np.array_equal(back.amp, a) and back.header == enc.header


def test_odd_count_synthetic_shape(tmp_path):
    h = header(shape=(12, 4))                                  # 3 tokens, 69 bits -> 9 bytes, 3 pad bits
    m, a = rand_tokens(3)
    tf.write(Encoded(m, a, h), tmp_path / "o.acpu", expect_shape=None)
    back = tf.read(tmp_path / "o.acpu", expect_shape=None)
    assert np.array_equal(back.morph, m) and back.header["tokens"]["pad_bits"] == 3
    with pytest.raises(TokenFileError, match="not supported"):
        tf.read(tmp_path / "o.acpu")                           # default policy: 128x128 only


def good_bytes():
    m, a = rand_tokens(1024)
    return tf.dumps(Encoded(m, a, header()))


def test_corruptions_rejected():
    d = good_bytes()
    hl = struct.unpack_from("<I", d, 6)[0]
    cases = {
        "empty": b"",
        "magic": b"XCPU" + d[4:],
        "version": d[:4] + struct.pack("<H", 2) + d[6:],
        "hlen_zero": d[:6] + struct.pack("<I", 0) + d[10:],
        "hlen_huge": d[:6] + struct.pack("<I", tf.MAX_HEADER + 1) + d[10:],
        "truncated_header": d[:10 + hl // 2],
        "truncated_payload": d[:-1],
        "extra_payload": d + b"\0",
        "bad_json": d[:10] + b"{" * hl + d[10 + hl:],
        "bad_utf8": d[:10] + b"\xff" * hl + d[10 + hl:],
    }
    for name, data in cases.items():
        with pytest.raises(TokenFileError):
            tf.loads(data)
        assert name


@pytest.mark.parametrize("mut", [
    lambda h: h.pop("model"),
    lambda h: h.update(format="other"),
    lambda h: h["grid"].update(shape=[128, 130]),
    lambda h: h["grid"].update(shape=[64, 64]),
    lambda h: h["grid"].update(shape=[-128, 128]),
    lambda h: h["grid"].update(patch=0),
    lambda h: h["grid"].update(leaf_order="column-major"),
    lambda h: h["tokens"].update(count=1023),
    lambda h: h["tokens"].update(payload_bytes=4096),
    lambda h: h["tokens"].update(pad_bits=1),
    lambda h: h["tokens"].update(morph_bits=14),
    lambda h: h["field"].update(dtype="float64"),
    lambda h: h["normalisation"].update(kind="asinh"),
    lambda h: h["normalisation"].update(scale=0.0),
    lambda h: h["model"].update(checkpoint_sha256="xyz"),
    lambda h: h["encoder"].update(precision="int8"),
    lambda h: h["tokens"].update(count=True),
])
def test_bad_headers_rejected(mut):
    h = header()
    mut(h)
    with pytest.raises(TokenFileError):
        tf.validate_header(h)


def test_nonfinite_header_rejected():
    d = good_bytes()
    hl = struct.unpack_from("<I", d, 6)[0]
    h = json.loads(d[10:10 + hl])
    txt = json.dumps(h).replace('"center": 1.0', '"center": NaN').encode()
    with pytest.raises(TokenFileError):
        tf.loads(struct.pack("<4sHI", b"ACPU", 1, len(txt)) + txt + d[10 + hl:])
