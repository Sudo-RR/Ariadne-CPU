"""Property-based robustness of the .acpu parser: any input either parses into a valid Encoded or raises
TokenFileError (a ValueError) -- never another exception, never an unbounded allocation."""
from __future__ import annotations

import json
import struct

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ariadne_cpu import tokenfile as tf
from ariadne_cpu.tokenfile import Encoded, TokenFileError
from test_tokenfile import header

FAST = settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def valid_bytes(seed=0, **kw):
    r = np.random.default_rng(seed)
    return tf.dumps(Encoded(r.integers(0, 8192, 1024), r.integers(0, 1024, 1024), header(**kw)))


BASE = valid_bytes()
HL = struct.unpack_from("<I", BASE, 6)[0]


def check_result(data, expect_shape=(128, 128)):
    try:
        enc = tf.loads(data, expect_shape=expect_shape)
    except TokenFileError:
        return None
    tf.validate_header(enc.header, expect_shape)
    assert enc.morph.min() >= 0 and enc.morph.max() < 8192 and enc.amp.min() >= 0 and enc.amp.max() < 1024
    assert enc.n_tokens == enc.header["tokens"]["count"]
    return enc


@given(st.integers(0, 2000).flatmap(lambda n: st.tuples(
    st.lists(st.integers(0, 8191), min_size=n, max_size=n), st.lists(st.integers(0, 1023), min_size=n, max_size=n))))
@FAST
def test_pack_unpack_roundtrip(ids):
    m, a = (np.array(x, np.int64) for x in ids)
    m2, a2 = tf.unpack(tf.pack(m, a), len(m))
    assert np.array_equal(m, m2) and np.array_equal(a, a2)


@given(st.lists(st.tuples(st.integers(0, len(BASE) - 1), st.integers(0, 255)), min_size=1, max_size=8))
@FAST
def test_byte_mutations_parse_or_reject(muts):
    b = bytearray(BASE)
    for i, v in muts:
        b[i] = v
    enc = check_result(bytes(b))
    if enc is not None and all(i >= 10 + HL for i, _ in muts):
        # payload-only mutations are NOT detectable (format v1 has no checksum): ids change, file stays valid
        assert enc.header == json.loads(BASE[10:10 + HL])


@given(st.integers(0, len(BASE)))
@FAST
def test_truncation_rejected(n):
    if n == len(BASE):
        assert check_result(BASE) is not None
    else:
        with pytest.raises(TokenFileError):
            tf.loads(BASE[:n])


@given(st.binary(max_size=4096))
@FAST
def test_random_bytes(data):
    check_result(data)
    check_result(b"ACPU\x01\x00" + data)


JSON = st.recursive(st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False, allow_infinity=False)
                    | st.text(max_size=20),
                    lambda c: st.lists(c, max_size=4) | st.dictionaries(st.text(max_size=12), c, max_size=4),
                    max_leaves=20)


@given(JSON)
@FAST
def test_random_headers_rejected_cleanly(h):
    try:
        tf.validate_header(h)
    except TokenFileError:
        pass


@given(st.sampled_from(["format", "version", "grid", "field", "normalisation", "tokens", "model", "encoder"]), JSON)
@FAST
def test_replaced_header_sections(key, val):
    h = header()
    h[key] = val
    hb = json.dumps(h).encode()
    data = struct.pack("<4sHI", b"ACPU", 1, len(hb)) + hb + BASE[10 + HL:]
    check_result(data)


def framed(header_text: bytes) -> bytes:
    return struct.pack("<4sHI", b"ACPU", 1, len(header_text)) + header_text + BASE[10 + HL:]


def test_deep_nesting_rejected():
    with pytest.raises(TokenFileError):
        tf.loads(framed(b"[" * 60000 + b"]" * 5000))


def test_huge_integer_rejected():
    with pytest.raises(TokenFileError):
        tf.loads(framed(b'{"version": ' + b"9" * 5000 + b"}"))


def test_duplicate_keys_rejected():
    h = json.dumps(header())
    dup = h[:-1] + ', "version": 1}'
    with pytest.raises(TokenFileError, match="duplicate"):
        tf.loads(framed(dup.encode()))


def test_overflowing_float_normalisation_rejected():
    h = json.dumps(header()).replace('"center": 1.0', '"center": 1e999')
    with pytest.raises(TokenFileError):
        tf.loads(framed(h.encode()))


def test_header_limit_and_file_size_guard(tmp_path):
    with pytest.raises(TokenFileError):
        tf.loads(struct.pack("<4sHI", b"ACPU", 1, tf.MAX_HEADER + 1) + b"x" * 16)
    big = tmp_path / "big.acpu"
    with open(big, "wb") as f:                                  # 60 MB file (> ~48 MB limit): refused unread
        f.seek(60 * 2 ** 20)
        f.write(b"\0")
    with pytest.raises(TokenFileError, match="too large"):
        tf.read(big)
