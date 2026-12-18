from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from ariadne_cpu.fields import FIXTURES


def cli(*args):
    return subprocess.run([sys.executable, "-m", "ariadne_cpu.cli", *map(str, args)], capture_output=True, text=True)


@pytest.mark.model
def test_encode_inspect_decode(tmp_path, checkpoint):
    x = 5.0 + 2.0 * FIXTURES["sinusoid"]()
    np.save(tmp_path / "w.npy", x)
    np.save(tmp_path / "cal.npy", x)
    r = cli("encode", tmp_path / "w.npy", tmp_path / "w.acpu", "--checkpoint", checkpoint,
            "--fit", tmp_path / "cal.npy",
            "--units", "m", "--axes", "x,y", "--threads", "2")
    assert r.returncode == 0, r.stderr
    r = cli("inspect", tmp_path / "w.acpu")
    assert r.returncode == 0, r.stderr
    info = json.loads(r.stdout)
    assert info["payload_bytes"] == 2944 and info["tokens"] == 1024
    assert info["file_bytes"] == (tmp_path / "w.acpu").stat().st_size
    assert info["header"]["normalisation"]["kind"] == "affine" and info["header"]["field"]["axes"] == ["x", "y"]
    r = cli("decode", tmp_path / "w.acpu", tmp_path / "r.npy", "--checkpoint", checkpoint)
    assert r.returncode == 0, r.stderr
    rec = np.load(tmp_path / "r.npy")
    assert rec.shape == (128, 128) and np.abs(rec - x).max() < 0.2


@pytest.mark.model
def test_bad_inputs_exit_cleanly(tmp_path, checkpoint):
    np.save(tmp_path / "small.npy", np.zeros((64, 64), np.float32))
    r = cli("encode", tmp_path / "small.npy", tmp_path / "s.acpu", "--checkpoint", checkpoint)
    assert r.returncode == 2 and "not supported" in r.stderr
    np.save(tmp_path / "obj.npy", np.array([{"a": 1}], dtype=object), allow_pickle=True)
    r = cli("encode", tmp_path / "obj.npy", tmp_path / "o.acpu", "--checkpoint", checkpoint)
    assert r.returncode == 2 and "pickle" in r.stderr.lower()


def test_inspect_rejects_garbage(tmp_path):
    (tmp_path / "g.acpu").write_bytes(b"ACPU garbage")
    r = cli("inspect", tmp_path / "g.acpu")
    assert r.returncode == 2


def test_missing_checkpoint_message(tmp_path, monkeypatch):
    monkeypatch.delenv("ARIADNE_CPU_CHECKPOINT", raising=False)
    np.save(tmp_path / "w.npy", FIXTURES["sinusoid"]())
    r = cli("encode", tmp_path / "w.npy", tmp_path / "w.acpu")
    assert r.returncode != 0 and "checkpoint" in r.stderr
