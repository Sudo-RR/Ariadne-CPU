"""Cached Ariadne encode -> .acpu bytes -> decode for evaluation (the part whose OUTPUT is cached).

Cache key = sha256 of {dataset, field_id, field content sha256, checkpoint sha256, normalisation record,
backend {name, precision, threads}, implementation version}. The implementation version hashes the package version and
the bytes of every module that can change a cached value (this file, runtime, geometry, tokenfile, normalise and the
vendored upstream code). Metrics and reports live in evaluation.py and are deliberately NOT hashed: re-scoring cached
reconstructions with new metrics must not invalidate them. Cached entries keep the timings of the run that computed
them.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from ariadne_cpu import __version__, tokenfile
from ariadne_cpu.datasets.base import Field, stable_json

PKG = Path(__file__).resolve().parent
IMPL_FILES = ["evalcache.py", "runtime.py", "geometry.py", "tokenfile.py", "normalise.py"]


def implementation_version() -> str:
    h = hashlib.sha256(__version__.encode())
    files = [PKG / f for f in IMPL_FILES] + sorted((PKG / "_upstream").rglob("*.py"))
    for p in files:
        h.update(p.relative_to(PKG).as_posix().encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def backend_of(codec) -> dict:
    return dict(name="torch_fp32" if codec.precision == "fp32" else f"torch_{codec.precision}",
                precision=codec.precision, threads=codec.threads)


class ResultCache:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(field: Field, norm, checkpoint_sha, backend: dict, impl: str) -> str:
        rec = dict(dataset=field.meta.dataset, field_id=field.meta.field_id, content=field.content_sha256(),
                   checkpoint=checkpoint_sha, normalisation=norm.to_dict(), backend=backend, impl=impl)
        return hashlib.sha256(stable_json(rec).encode()).hexdigest()

    def get(self, key):
        p = self.root / key[:2] / f"{key}.npz"
        if not p.is_file():
            return None
        with np.load(p, allow_pickle=False) as z:
            return dict(morph=z["morph"], amp=z["amp"], rec=z["rec"], info=json.loads(str(z["info"])))

    def put(self, key, morph, amp, rec, info):
        p = self.root / key[:2] / f"{key}.npz"
        p.parent.mkdir(exist_ok=True)
        tmp = p.with_suffix(".tmp.npz")
        np.savez(tmp, morph=morph, amp=amp, rec=rec.astype(np.float32), info=np.array(json.dumps(info)))
        tmp.replace(p)


def compute(codec, field: Field, norm, cache: ResultCache | None, impl: str, require_cached: bool = False):
    """-> (morph, amp, rec float32, info, cached). require_cached: never run the model (re-scoring only)."""
    backend = backend_of(codec)
    key = ResultCache.key(field, norm, codec.checkpoint_sha256, backend, impl)
    hit = cache.get(key) if cache else None
    if hit is not None:
        return hit["morph"], hit["amp"], hit["rec"], hit["info"], True
    if require_cached:
        raise KeyError(f"{field.key}: no cached result for implementation {impl}")
    t0 = time.perf_counter()
    enc = codec.encode(field.values, normalisation=norm, units=field.meta.units, axes=field.meta.axes)
    t1 = time.perf_counter()
    data = tokenfile.dumps(enc)
    rec = codec.decode(tokenfile.loads(data), dtype=np.float32)
    t2 = time.perf_counter()
    info = dict(encode_s=t1 - t0, decode_s=t2 - t1, file_bytes=len(data), backend=backend, impl=impl)
    if cache:
        cache.put(key, enc.morph, enc.amp, rec, info)
    return enc.morph, enc.amp, rec, info, False
