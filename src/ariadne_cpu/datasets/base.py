"""Dataset records shared by the synthetic generators, public-data loaders and the evaluation runner."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

import numpy as np

# How a dataset relates to the checkpoint's training data (Phase II methodology; never upgraded without evidence):
DISTRIBUTION_CLASSES = (
    "training_distribution",   # the same dataset (and split) family the checkpoint was trained on
    "heldout_known",           # held-out trajectories / samples of a dataset family the checkpoint was trained on
    "unseen_dataset",          # a dataset not used in training, of a kind the training mixture may resemble
    "ood_physical_system",     # a physical system absent from the training mixture (by provenance, not by measurement)
)
CATEGORIES = ("analytical", "numerical", "stress", "public")


@dataclass(frozen=True)
class FieldMeta:
    dataset: str                 # e.g. "synthetic/kdv_n_soliton" or "pdebench/2d_diff_react"
    field_id: str                # unique within the dataset, stable across runs
    split: str                   # pilot | calibration | evaluation
    category: str                # CATEGORIES
    distribution: str            # DISTRIBUTION_CLASSES
    system: str                  # e.g. "KdV u_t+6uu_x+u_xxx=0", "none (stress test)"
    axes: tuple                  # names of array axis 0 and 1
    extent: tuple                # ((lo0, hi0), (lo1, hi1)) cell-centred physical coordinates
    periodic: tuple              # (bool, bool) per array axis
    units: str = "dimensionless"
    params: dict = field(default_factory=dict)
    provenance: str = ""
    license: str = ""

    def __post_init__(self):
        if self.category not in CATEGORIES:
            raise ValueError(f"category {self.category!r}")
        if self.distribution not in DISTRIBUTION_CLASSES:
            raise ValueError(f"distribution {self.distribution!r}")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["axes"], d["extent"], d["periodic"] = list(self.axes), [list(e) for e in self.extent], list(self.periodic)
        return d


@dataclass
class Field:
    meta: FieldMeta
    values: np.ndarray           # (128, 128) float32, physical units, axis 0 = meta.axes[0]

    def __post_init__(self):
        v = np.asarray(self.values)
        if v.shape != (128, 128) or v.dtype != np.float32 or not np.isfinite(v).all():
            raise ValueError(f"{self.meta.field_id}: field must be finite float32 (128, 128), got {v.dtype} {v.shape}")

    @property
    def key(self) -> str:
        return f"{self.meta.dataset}/{self.meta.field_id}"

    def content_sha256(self) -> str:
        return hashlib.sha256(np.ascontiguousarray(self.values).tobytes()).hexdigest()


def stable_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=float)
