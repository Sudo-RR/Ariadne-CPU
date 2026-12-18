"""Deterministic subsets of public 128x128 scientific datasets, read by HTTP range requests (Phase II-B2).

Licences and provenance were verified BEFORE any data download (2026-12-18):
  PDEBench, DaRUS doi:10.18419/darus-2986 version 8, licence CC BY 4.0 (Dataverse API metadata).
    Takamoto et al., "PDEBench", NeurIPS 2022 Datasets & Benchmarks.
  The Well, Hugging Face polymathic-ai/gray_scott_reaction_diffusion, licence cc-by-4.0, not gated (HF API metadata).
    Ohana et al., "The Well", NeurIPS 2024 Datasets & Benchmarks.
All selected arrays are natively 128 x 128 (read from the files' HDF5 headers): nothing is cropped or resized.

Splits are by TRAJECTORY / sample (never by time within one trajectory), so calibration, pilot and evaluation fields
never share a simulation. Field selection is a seeded draw of (member, time, variable) per split. Extracted 128x128
slices are cached as .npy (about 64 KB each) under the cache directory; the cache size is checked against a limit.

Distribution classes (by provenance; see datasets/base.py):
  pdebench/2d_cfd_m1.0_eta0.01  heldout_known: the checkpoint was trained on this file's train members [1000, 10000);
                                these are its test members [0, 240) (upstream registry split) -- same distribution.
  pdebench/2d_rdb, 2d_diff_react, 2d_darcy_beta1.0, the_well/gray_scott: ood_physical_system (shallow-water,
                                diffusion-reaction, Darcy and Gray-Scott systems are not in the 22 training datasets).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ariadne_cpu.datasets.base import Field, FieldMeta

DARUS = "https://darus.uni-stuttgart.de/api/access/datafile/{}"
GS = ("https://huggingface.co/datasets/polymathic-ai/gray_scott_reaction_diffusion/resolve/main/data/test/"
      "gray_scott_reaction_diffusion_{}.hdf5")
GS_REGIMES = ["bubbles_F_0.098_k_0.057", "gliders_F_0.014_k_0.054", "maze_F_0.029_k_0.057",
              "spirals_F_0.018_k_0.051", "spots_F_0.03_k_0.062", "worms_F_0.058_k_0.065"]
PDEBENCH_CITE = "PDEBench (Takamoto et al. 2022), DaRUS doi:10.18419/darus-2986 v8"
WELL_CITE = "The Well (Ohana et al. 2024), HF polymathic-ai/gray_scott_reaction_diffusion, test split"

# name -> source description. members: per-split [lo, hi) ranges of trajectory / sample indices (disjoint).
SOURCES = {
    "pdebench/2d_cfd_m1.0_eta0.01": dict(
        files={"": DARUS.format(164690)}, layout="pdebench_cfd", variables=["density", "pressure", "Vx", "Vy"],
        n_times=21, members=dict(calibration=(240, 360), pilot=(0, 20), evaluation=(20, 240)),
        count=dict(calibration=8, pilot=3, evaluation=25), distribution="heldout_known",
        system="2D compressible Navier-Stokes, M=1.0, eta=zeta=0.01, random ICs (periodic)", periodic=(True, True),
        extent=((0.0, 1.0), (0.0, 1.0)), axes=("x", "y"), cite=PDEBENCH_CITE, license="CC BY 4.0",
        note="trained-on file (train members 1000-9999); these members are the upstream test / val split"),
    "pdebench/2d_rdb": dict(
        files={"": DARUS.format(133021)}, layout="pdebench_group", variables=["h"], channels=[0], n_times=101,
        members=dict(calibration=(0, 100), pilot=(100, 120), evaluation=(120, 1000)),
        count=dict(calibration=8, pilot=4, evaluation=60), distribution="ood_physical_system",
        system="2D shallow-water equations, radial dam break", periodic=(False, False),
        extent=((-2.5, 2.5), (-2.5, 2.5)), axes=("x", "y"), cite=PDEBENCH_CITE, license="CC BY 4.0", note=""),
    "pdebench/2d_diff_react": dict(
        files={"": DARUS.format(133017)}, layout="pdebench_group", variables=["u", "v"], channels=[0, 1],
        n_times=101, members=dict(calibration=(0, 100), pilot=(100, 120), evaluation=(120, 1000)),
        count=dict(calibration=8, pilot=3, evaluation=40), distribution="ood_physical_system",
        system="2D diffusion-reaction (FitzHugh-Nagumo activator u / inhibitor v)", periodic=(False, False),
        extent=((-1.0, 1.0), (-1.0, 1.0)), axes=("x", "y"), cite=PDEBENCH_CITE, license="CC BY 4.0", note=""),
    "pdebench/2d_darcy_beta1.0": dict(
        files={"": DARUS.format(133219)}, layout="pdebench_darcy", variables=["nu", "u"], n_times=1,
        members=dict(calibration=(0, 1000), pilot=(1000, 1100), evaluation=(1100, 10000)),
        count=dict(calibration=8, pilot=3, evaluation=40), distribution="ood_physical_system",
        system="2D steady Darcy flow, beta=1.0 (nu = binary coefficient field, u = solution)", periodic=(False, False),
        extent=((0.0, 1.0), (0.0, 1.0)), axes=("x", "y"), cite=PDEBENCH_CITE, license="CC BY 4.0",
        note="nu is piecewise constant (discontinuous)"),
    "the_well/gray_scott": dict(
        files={r: GS.format(r) for r in GS_REGIMES}, layout="well", variables=["A", "B"], n_times=1001,
        members=dict(calibration=(0, 4), pilot=(4, 5), evaluation=(5, 20)),
        count=dict(calibration=2, pilot=1, evaluation=6), distribution="ood_physical_system",
        system="Gray-Scott reaction-diffusion (6 F,k regimes; test split)", periodic=(True, True),
        extent=((-1.0, 1.0), (-1.0, 1.0)), axes=("x", "y"), cite=WELL_CITE, license="CC BY 4.0",
        note="counts are per regime file and variable"),
}
SPLIT_CODE = dict(calibration=1, pilot=0, evaluation=2)


def selection(name: str, split: str) -> list[tuple]:
    """Deterministic (file_key, variable, member, time) tuples for one dataset / split."""
    s = SOURCES[name]
    lo, hi = s["members"][split]
    out = []
    for fi, fk in enumerate(sorted(s["files"])):
        for vi, var in enumerate(s["variables"]):
            rng = np.random.default_rng([2026, sorted(SOURCES).index(name), SPLIT_CODE[split], fi, vi])
            n = s["count"][split]
            members = rng.choice(np.arange(lo, hi), size=min(n, hi - lo), replace=False)
            times = rng.integers(0, s["n_times"], size=len(members))
            out += [(fk, var, int(m), int(t)) for m, t in zip(members, times, strict=True)]
    return out


class PublicReader:
    """Opens each remote file once (HTTP range requests) and extracts 128x128 slices, with a local .npy cache."""

    def __init__(self, cache_dir=".cache/ariadne_cpu/public", limit_bytes=5 * 2 ** 30, log=print):
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.limit, self.log = int(limit_bytes), log
        self._open = {}
        self.bytes_fetched = 0

    def _h5(self, url):
        if url not in self._open:
            import h5py
            from ariadne_cpu.datasets.remote import RangeFile
            rf = RangeFile(url, block_size=1 << 18, max_blocks=32)
            self._open[url] = (rf, h5py.File(rf, "r"))
        return self._open[url][1]

    def cache_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.cache.rglob("*") if p.is_file())

    def _extract(self, name, fk, var, m, t) -> np.ndarray:
        s = SOURCES[name]
        h = self._h5(s["files"][fk])
        lay = s["layout"]
        if lay == "pdebench_cfd":
            a = h[var][m, t]
        elif lay == "pdebench_group":
            a = h[f"{m:04d}/data"][t, :, :, s["channels"][s["variables"].index(var)]]
        elif lay == "pdebench_darcy":
            a = h["nu"][m] if var == "nu" else h["tensor"][m, 0]
        elif lay == "well":
            a = h[f"t0_fields/{var}"][m, t]
        else:
            raise ValueError(lay)
        a = np.asarray(a, np.float32)
        if a.shape != (128, 128):
            raise ValueError(f"{name}: slice shape {a.shape}, expected (128, 128); refusing to resize")
        return a

    def field(self, name, split, fk, var, m, t) -> Field:
        s = SOURCES[name]
        fid = f"{split}-{(fk + '-') if fk else ''}{var}-m{m:05d}-t{t:04d}"
        p = self.cache / name / f"{fid}.npy"
        if p.is_file():
            a = np.load(p, allow_pickle=False)
        else:
            if self.cache_bytes() > self.limit:
                raise RuntimeError(f"public-data cache exceeds {self.limit / 2 ** 30:.1f} GiB")
            a = self._extract(name, fk, var, m, t)
            p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p, a, allow_pickle=False)
        meta = FieldMeta(dataset=f"{name}/{var}", field_id=fid, split=split, category="public",
                         distribution=s["distribution"], system=s["system"], axes=s["axes"], extent=s["extent"],
                         periodic=s["periodic"], params=dict(file=fk, variable=var, member=m, time_index=t),
                         provenance=f"{s['cite']}; {s['files'][fk]}", license=s["license"])
        return Field(meta, a)

    def corpus(self, split, names=None) -> list[Field]:
        out = []
        for name in names or SOURCES:
            for sel in selection(name, split):
                out.append(self.field(name, split, *sel))
            self.log(f"[public] {name} {split}: {len(out)} fields so far; fetched "
                     f"{self.fetched() / 2 ** 20:.1f} MiB; cache {self.cache_bytes() / 2 ** 20:.1f} MiB")
        return out

    def fetched(self) -> int:
        return sum(rf.bytes_fetched for rf, _ in self._open.values())



def manifest() -> dict:
    """The SOURCES table as JSON-ready data (for reports)."""
    return json.loads(json.dumps(SOURCES, default=list))
