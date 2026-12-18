"""Binary compatibility: .acpu files written by the v0.1.0-baseline release still parse and decode identically.

The fixtures in tests/data were produced by the tagged baseline code (scripts/make_golden.py). Parsing needs no model
and runs everywhere (CI on Windows, Linux, macOS). Decoding needs the checkpoint; float reductions differ with thread
count, BLAS build and platform (measured: <= 5e-7 across 1-12 threads on the producing machine), so the decoded field is
compared with the project's documented implementation-parity tolerance (atol 1e-5, rtol 1e-4 in normalised units,
scaled by the stored normalisation)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from ariadne_cpu import tokenfile

DATA = Path(__file__).parent / "data"
GOLDEN = json.loads((DATA / "golden.json").read_text(encoding="utf-8"))
NAMES = sorted(GOLDEN["fixtures"])


@pytest.mark.parametrize("name", NAMES)
def test_golden_parses_unchanged(name):
    g = GOLDEN["fixtures"][name]
    p = DATA / f"{name}.acpu"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == g["file_sha256"]
    enc = tokenfile.read(p)
    assert hashlib.sha256(enc.morph.astype("<i8").tobytes()).hexdigest() == g["morph_sha256"]
    assert hashlib.sha256(enc.amp.astype("<i8").tobytes()).hexdigest() == g["amp_sha256"]
    assert enc.header["version"] == 1 and enc.header["normalisation"] == g["normalisation"]
    assert tokenfile.dumps(enc) == p.read_bytes()             # re-serialisation is byte-identical


@pytest.mark.model
@pytest.mark.parametrize("name", NAMES)
def test_golden_decodes_like_baseline(codec, name):
    g = GOLDEN["fixtures"][name]
    ref = np.load(DATA / f"{name}.rec.npy", allow_pickle=False)
    rec = codec.decode(tokenfile.read(DATA / f"{name}.acpu"))
    scale = g["normalisation"].get("scale", 1.0)
    np.testing.assert_allclose(rec, ref, rtol=1e-4, atol=1e-5 * scale)
