"""Explicit, reversible value transforms between physical units and the model's input space.

The Ariadne checkpoint was trained on per-dataset z-scored values y = (x - center) / scale (one global center/scale per
dataset field, never per sample). Ariadne-CPU exposes exactly that family:

  Identity()               y = x  (the caller's values are already normalised)
  Affine(center, scale)    y = (x - center) / scale,  x = center + scale * y
  Affine.fit(arrays)       center = mean, scale = std over a caller-supplied calibration set (float64);
                           a (near-)constant calibration set gets scale = 1.

Forward runs in float64 and returns float32 (the model input); inverse runs in float64. Nothing is fitted implicitly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np

# grid2d training statistics reach |y| up to ~49 (riemann2d rho zmax 48.7, config.json); far beyond, the 1,024-level
# amplitude code saturates. Encode warns (never clips) above this.
Y_WARN = 50.0


@dataclass(frozen=True)
class Identity:
    kind = "identity"

    def forward(self, x) -> np.ndarray:
        return np.asarray(x, np.float64).astype(np.float32)

    def inverse(self, y) -> np.ndarray:
        return np.asarray(y, np.float64)

    def to_dict(self) -> dict:
        return {"kind": "identity"}


@dataclass(frozen=True)
class Affine:
    center: float
    scale: float
    kind = "affine"

    def __post_init__(self):
        c, s = float(self.center), float(self.scale)
        if not (math.isfinite(c) and math.isfinite(s)) or s <= 0.0:
            raise ValueError(f"affine normalisation needs finite center and scale > 0, got {c}, {s}")

    @classmethod
    def fit(cls, arrays: Iterable, rel_floor: float = 1e-12) -> "Affine":
        xs = [np.asarray(a, np.float64).ravel() for a in arrays]
        if not xs or sum(x.size for x in xs) == 0:
            raise ValueError("empty calibration set")
        x = np.concatenate(xs)
        if not np.isfinite(x).all():
            raise ValueError("calibration set contains non-finite values")
        c = float(x.mean())
        s = float(x.std())
        if not s > rel_floor * max(1.0, abs(c)):
            s = 1.0                                   # constant / near-constant calibration set
        return cls(c, s)

    def forward(self, x) -> np.ndarray:
        return ((np.asarray(x, np.float64) - float(self.center)) / float(self.scale)).astype(np.float32)

    def inverse(self, y) -> np.ndarray:
        return float(self.center) + float(self.scale) * np.asarray(y, np.float64)

    def to_dict(self) -> dict:
        return {"kind": "affine", "center": float(self.center), "scale": float(self.scale)}


def from_dict(d: dict):
    if not isinstance(d, dict) or "kind" not in d:
        raise ValueError(f"bad normalisation record {d!r}")
    if d["kind"] == "identity":
        if set(d) != {"kind"}:
            raise ValueError(f"bad identity record {d!r}")
        return Identity()
    if d["kind"] == "affine":
        if set(d) != {"kind", "center", "scale"} or not all(isinstance(d[k], (int, float)) and not isinstance(d[k], bool)
                                                            for k in ("center", "scale")):
            raise ValueError(f"bad affine record {d!r}")
        return Affine(float(d["center"]), float(d["scale"]))
    raise ValueError(f"unknown normalisation kind {d['kind']!r}")


def parse(spec: str | None):
    """CLI form: 'identity' | 'affine:<center>,<scale>'."""
    if spec is None or spec == "identity":
        return Identity()
    if spec.startswith("affine:"):
        c, s = spec[len("affine:"):].split(",")
        return Affine(float(c), float(s))
    raise ValueError(f"normalisation {spec!r}: use 'identity' or 'affine:<center>,<scale>'")
