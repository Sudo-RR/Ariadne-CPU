"""Small synthetic datasets in upstream Ariadne's own shard format, one per upstream data type, for CPU end-to-end
runs of the unmodified upstream workflows (convert -> finalize -> PoU cache -> train / eval / fine-tune).

They follow upstream's converter contract (ariadne/joint/run.py ConverterBase) and are referenced from
registry_cpu.yaml through `converter: "ariadne_cpu.upstream_cpu.converters:<Class>"`; the submodule is not modified.
Fields are deterministic functions of (member, time): smooth multi-scale signals that evolve in time, so a few
training steps have something learnable. Sizes are deliberately small (seconds to convert on a laptop).
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from ariadne.joint.run import ConverterBase                      # upstream (submodule on sys.path)

VERSION = "cpu-synthetic-v1"


def _rng(name, member, salt=0):
    h = int.from_bytes(hashlib.sha256(f"{name}/{member}/{salt}".encode()).digest()[:8], "little")
    return np.random.default_rng(h)


def _modes(rng, n, dim, kmax):
    k = rng.integers(-kmax, kmax + 1, size=(n, dim)).astype(np.float64)
    k[np.all(k == 0, axis=1)] = 1.0
    amp = rng.standard_normal(n) / np.linalg.norm(k, axis=1)
    phase = rng.uniform(0, 2 * math.pi, n)
    vel = rng.uniform(-0.5, 0.5, size=(n, dim))
    return k, amp, phase, vel


def _field(points, modes, t, n_fields=1):
    """Sum of travelling plane waves evaluated at points (N, dim) and time t -> (n_fields, N)."""
    k, amp, phase, vel = modes
    shifted = points[:, None, :] - vel[None] * t                      # (N, n, dim)
    arg = 2 * math.pi * np.einsum("nmd,md->nm", shifted, k) + phase[None]
    u = (np.sin(arg) * amp[None]).sum(1)
    out = [u]
    for j in range(1, n_fields):
        out.append((np.cos(arg + j) * amp[None]).sum(1))
    return np.stack(out)


class _Synthetic(ConverterBase):
    def fingerprint(self):
        spec = json.dumps(dict(version=VERSION, name=self.name, entry={k: self.entry[k] for k in
                                                                       ("fields", "dim", "n_members", "n_times")}),
                          sort_keys=True)
        md5 = hashlib.md5(spec.encode()).hexdigest()
        return {"path": f"synthetic:{self.name}", "kind": "synthetic", "spec_md5": md5}

    def units(self):
        out = []
        for split, members in self.split_members().items():
            for m in members:
                out.append(dict(split=split, member=int(m), times=[int(t) for t in self.times(split,
                                                                                             int(self.entry["n_times"]))]))
        return out


class SyntheticGrid(_Synthetic):
    """grid2d / grid3d: plane-wave superpositions on the registry's grid_shape (cell centres in [0, 1))."""

    def process(self, unit, w):
        shape = self.entry["grid_shape"]
        dim = len(shape)
        axes = [(np.arange(n) + 0.5) / n for n in shape]
        pts = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, dim)
        modes = _modes(_rng(self.name, unit["member"]), 12, dim, 4 if dim == 2 else 3)
        for t in unit["times"]:
            u = _field(pts, modes, 0.1 * t, len(self.entry["fields"]))
            w.add_grid_item(unit["split"], u.reshape(len(self.entry["fields"]), *shape), unit["member"], t,
                            valid=self.valid(t))


class SyntheticPoints(_Synthetic):
    """mesh2d (unit square minus a disc), surface3d (sphere surface), volume3d (unit cube): one random point set per
    member (geometry: per_sample), fields = plane waves in the ambient coordinates."""

    def _points(self, rng):
        t = self.entry["type"]
        n = int(self.entry.get("n_points", 3000))
        if t == "mesh2d":
            p = rng.uniform(0, 1, (3 * n, 2))
            p = p[np.linalg.norm(p - 0.5, axis=1) > 0.15][:n]
        elif t == "surface3d":
            v = rng.standard_normal((n, 3))
            p = v / np.linalg.norm(v, axis=1, keepdims=True)
        elif t == "volume3d":
            p = rng.uniform(0, 1, (n, 3))
        else:
            raise ValueError(t)
        return p

    def process(self, unit, w):
        rng = _rng(self.name, unit["member"], 1)
        pts = self._points(rng)
        gid = w.add_geometry(pts)
        modes = _modes(_rng(self.name, unit["member"]), 10, pts.shape[1], 3)
        for t in unit["times"]:
            u = _field(pts, modes, 0.1 * t, len(self.entry["fields"]))
            w.add_point_item(unit["split"], gid, u.T, unit["member"], t, valid=self.valid(t))
