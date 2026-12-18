"""Public-subset selection, the HTTP range reader (against a local server) and the evaluation cache key."""
from __future__ import annotations

import http.server
import threading

import numpy as np
import pytest

from ariadne_cpu.datasets import public
from ariadne_cpu.datasets.base import Field, FieldMeta
from ariadne_cpu.datasets.remote import RangeFile


def test_public_selection_deterministic_and_trajectory_disjoint():
    for name, s in public.SOURCES.items():
        sel = {sp: public.selection(name, sp) for sp in ("calibration", "pilot", "evaluation")}
        assert sel["pilot"] == public.selection(name, "pilot")
        members = {sp: {(fk, m) for fk, _, m, _ in v} for sp, v in sel.items()}
        assert not members["calibration"] & members["pilot"], name
        assert not members["calibration"] & members["evaluation"], name
        assert not members["pilot"] & members["evaluation"], name
        for sp, v in sel.items():
            lo, hi = s["members"][sp]
            assert all(lo <= m < hi and 0 <= t < s["n_times"] for _, _, m, t in v)
            assert len(v) == len(s["files"]) * len(s["variables"]) * s["count"][sp]


def test_public_corpus_size_targets():
    n_eval = sum(len(public.selection(n, "evaluation")) for n in public.SOURCES)
    n_pilot = sum(len(public.selection(n, "pilot")) for n in public.SOURCES)
    assert n_eval >= 300 and 20 <= n_pilot <= 60


class RangeHandler(http.server.BaseHTTPRequestHandler):
    DATA = bytes(range(256)) * 4096                                   # 1 MiB

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/redirect":
            self.send_response(303)
            self.send_header("Location", "/data")
            self.end_headers()
            return
        rng = self.headers.get("Range")
        a, b = (int(x) for x in rng.split("=")[1].split("-"))
        body = self.DATA[a:b + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {a}-{b}/{len(self.DATA)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture(scope="module")
def server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_range_file_reads_exact_bytes(server):
    f = RangeFile(server + "/redirect", block_size=1000, max_blocks=3)
    assert f.size == len(RangeHandler.DATA)
    for off, n in [(0, 10), (995, 20), (123456, 5000), (len(RangeHandler.DATA) - 7, 100)]:
        f.seek(off)
        assert f.read(n) == RangeHandler.DATA[off:off + n]
    f.seek(-3, 2)
    assert f.read() == RangeHandler.DATA[-3:]
    assert f.bytes_fetched < 20 * 1000                               # only the touched blocks


def test_cache_key_changes_with_every_component():
    from ariadne_cpu.evaluation import ResultCache
    from ariadne_cpu.normalise import Affine, Identity
    meta = FieldMeta(dataset="d", field_id="f", split="pilot", category="stress", distribution="unseen_dataset",
                     system="none", axes=("x", "y"), extent=((0, 1), (0, 1)), periodic=(False, False))
    f = Field(meta, np.zeros((128, 128), np.float32))
    base = dict(field=f, norm=Identity(), checkpoint_sha="a" * 64, backend=dict(name="torch_fp32", threads=4),
                impl="v1")
    k0 = ResultCache.key(**base)
    g = Field(meta, np.ones((128, 128), np.float32))
    variants = [dict(base, field=g), dict(base, norm=Affine(0.0, 2.0)), dict(base, checkpoint_sha="b" * 64),
                dict(base, backend=dict(name="torch_fp32", threads=8)), dict(base, impl="v2")]
    keys = {ResultCache.key(**v) for v in variants}
    assert k0 not in keys and len(keys) == len(variants)


def test_near_zero_reference_gives_na_not_huge_ratio():
    from ariadne_cpu.evaluation import field_row
    from ariadne_cpu.normalise import Affine
    meta = FieldMeta(dataset="d", field_id="z", split="evaluation", category="public", distribution="unseen_dataset",
                     system="none", axes=("x", "y"), extent=((0, 1), (0, 1)), periodic=(False, False))
    info = dict(file_bytes=3662, encode_s=0.0, decode_s=0.0)
    m, a = np.zeros(1024, np.int64), np.full(1024, 500)
    tiny = Field(meta, np.full((128, 128), 1e-21, np.float32))
    r = field_row(tiny, np.full((128, 128), 5e-4), m, a, Affine(0.1, 0.25), info, False)
    assert r["rel_l1"] is None and r["rel_l2"] is None and r["rel_l2_anomaly"] is None
    assert r["max_abs"] == pytest.approx(5e-4, rel=1e-6) and "NA" in r["relative_na"]
    const = Field(meta, np.ones((128, 128), np.float32))
    r = field_row(const, np.full((128, 128), 1.001), m, a, Affine(0.5, 0.25), info, False)
    assert r["rel_l1"] == pytest.approx(1e-3, rel=1e-6) and r["rel_l2_anomaly"] is None
