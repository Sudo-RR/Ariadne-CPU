from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "ariadne"
CHECKPOINT = Path(os.environ.get("ARIADNE_CPU_CHECKPOINT", UPSTREAM / "weights" / "ariadne_final.pt"))


@pytest.fixture(scope="session")
def checkpoint() -> Path:
    if not CHECKPOINT.is_file():
        pytest.skip(f"official checkpoint not found at {CHECKPOINT} (set ARIADNE_CPU_CHECKPOINT)")
    return CHECKPOINT


@pytest.fixture(scope="session")
def codec(checkpoint):
    from ariadne_cpu import Tokenizer
    return Tokenizer.from_checkpoint(checkpoint, threads=4)


@pytest.fixture(scope="session")
def upstream():
    """The UNMODIFIED pinned upstream package (import-time deps h5py, omegaconf: the dev extra)."""
    if not (UPSTREAM / "ariadne" / "joint" / "model.py").is_file():
        pytest.skip("upstream submodule not checked out")
    for mod in ("h5py", "omegaconf", "einops", "scipy"):
        if importlib.util.find_spec(mod) is None:
            pytest.skip(f"upstream reference needs {mod} (pip install -e .[dev])")
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    import ariadne.joint.model as model
    import ariadne.joint.windows as windows
    import ariadne.model.mixed_precision as mp
    return dict(model=model, windows=windows, mp=mp)


@pytest.fixture(scope="session")
def upstream_model(upstream, checkpoint):
    import torch
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return upstream["model"].build_from_checkpoint(ck, "cpu")
