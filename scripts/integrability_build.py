#!/usr/bin/env python
"""Build the integrability-probe dataset: paired KdV / KdV-BBM trajectories, counterfactual twins, tokens.

    python scripts/integrability_build.py --split pilot --n 8,8,10
    python scripts/integrability_build.py --split codebook --n 10,10,20 --no-tokens      # fields for the PatchVQ fit
    python scripts/integrability_build.py --split eval  --n 40,40,60

Stage 1 solves every (family, index, eps) in a process pool (physics only); stage 2 encodes every window and every
valid counterfactual window with each tokenizer (official Ariadne, untrained Ariadne); for --split codebook, stage 3
fits the PatchVQ control on all codebook fields. Everything is cached (ariadne_cpu.integrable.probe_store).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ariadne_cpu.integrable import controls, probe_store
from ariadne_cpu.integrable.systems import SYSTEMS

FAMS = ("single", "pair", "mixed")


def _field_job(args):
    root, system, split, fam, i, eps = args
    probe_store.build_field(root, split, fam, i, eps, system)
    if system == "kg":
        probe_store.build_fine(root, split, fam, i, eps, system)
    return fam, i, eps


def jobs(split, counts, eps_list):
    return [(split, f, i, e) for f, n in zip(FAMS, counts, strict=True) for i in range(n) for e in eps_list]


def tokenizers(names, checkpoint, threads, allow_unknown=False):
    from ariadne_cpu.runtime import Tokenizer
    for n in names:
        if n == "official":
            yield n, Tokenizer.from_checkpoint(checkpoint, threads=threads, allow_unknown_checkpoint=allow_unknown)
        elif n == "untrained":
            yield n, controls.untrained_tokenizer(checkpoint, seed=0, threads=threads)
        else:
            raise ValueError(n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", default="kdv", choices=sorted(SYSTEMS))
    ap.add_argument("--split", required=True)
    ap.add_argument("--n", required=True, help="trajectories per family: single,pair,mixed")
    ap.add_argument("--eps", default=None, help="comma list (default: the system's grid)")
    ap.add_argument("--tokenizers", default="official,untrained")
    ap.add_argument("--no-tokens", action="store_true")
    ap.add_argument("--refit", action="store_true", help="refit PatchVQ even if a fit exists (codebook split)")
    ap.add_argument("--root", default=".cache/ariadne_cpu/integrability")
    ap.add_argument("--checkpoint", default=os.environ.get("ARIADNE_CPU_CHECKPOINT",
                                                           "upstream/ariadne/weights/ariadne_final.pt"))
    ap.add_argument("--transpose", action="store_true",
                    help="encode windows with t on axis 0 (separate token dirs and manifest *_T.json)")
    ap.add_argument("--latents", action="store_true",
                    help="also store encoder states (zpre, fc mean; full fc for single windows) with the tokens")
    ap.add_argument("--allow-unknown-checkpoint", action="store_true",
                    help="encode with a checkpoint other than the official one (e.g. the C2 fine-tune)")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--shard", default=None, help="k/n: build only every n-th (family, index, eps) from k (CI matrix)")
    a = ap.parse_args()
    counts = [int(c) for c in a.n.split(",")]
    S = SYSTEMS[a.system]
    eps_list = [float(e) for e in a.eps.split(",")] if a.eps else list(S.eps)
    root = Path(a.root)
    sysarg = None if a.system == "kdv" else a.system
    todo = jobs(a.split, counts, eps_list)
    if a.shard:
        k, n = (int(x) for x in a.shard.split("/"))
        if not 0 <= k < n or a.split == "codebook":
            raise SystemExit("--shard needs 0 <= k < n and is not allowed for the codebook split (PatchVQ fit)")
        todo = todo[k::n]

    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.procs) as ex:
        for k, _ in enumerate(ex.map(_field_job, [(str(root), sysarg) + j for j in todo], chunksize=2), 1):
            if k % 50 == 0 or k == len(todo):
                print(f"[fields] {k}/{len(todo)}  {time.perf_counter() - t0:.0f} s", flush=True)
    timing = dict(fields_s=time.perf_counter() - t0)

    norm = S.normalisation()
    manifest = dict(system=a.system, split=a.split, counts=dict(zip(FAMS, counts, strict=True)), eps=eps_list,
                    eps_labels=[S.label(e) for e in eps_list], physics_key=probe_store.physics_key(sysarg),
                    normalisation=norm.to_dict(), tokenizers={})
    vq_path = root / f"patchvq_{probe_store.physics_key(sysarg)}.npz"
    if a.split == "codebook" and (a.refit or not vq_path.is_file()):
        fields = []
        for _, fam, i, e in todo:
            u = probe_store.load_field(root, a.split, fam, i, e, sysarg)["u"]
            fields += [norm.forward(w) for w in np.split(u, u.shape[1] // probe_store.W, axis=1)]
        t1 = time.perf_counter()
        vq = controls.PatchVQ.fit(fields)
        vq.save(vq_path)
        timing["patchvq_fit_s"] = time.perf_counter() - t1
        print(f"[patchvq] fitted on {len(fields)} windows in {timing['patchvq_fit_s']:.0f} s", flush=True)

    if not a.no_tokens:
        for tname, codec in tokenizers(a.tokenizers.split(","), a.checkpoint, a.threads, a.allow_unknown_checkpoint):
            tokdir = probe_store.token_dir(root, codec.checkpoint_sha256 + ("-T" if a.transpose else ""), norm, sysarg)
            t1 = time.perf_counter()
            for k, (_, fam, i, e) in enumerate(todo, 1):
                lat = ("full" if fam == "single" else "mean") if a.latents else None
                probe_store.build_tokens(root, tokdir, codec, norm, a.split, fam, i, e, sysarg, latents=lat,
                                         transpose=a.transpose)
                if k % 25 == 0 or k == len(todo):
                    print(f"[tokens:{tname}] {k}/{len(todo)}  {time.perf_counter() - t1:.0f} s", flush=True)
            manifest["tokenizers"][tname] = dict(dir=str(tokdir), checkpoint_sha256=codec.checkpoint_sha256)
            timing[f"tokens_{tname}_s"] = time.perf_counter() - t1
    manifest["timing"] = timing
    prefix = "" if a.system == "kdv" else f"{a.system}_"
    mpath = root / f"manifest_{prefix}{a.split}{'_T' if a.transpose else ''}.json"
    if mpath.is_file():                                   # keep tokenizers recorded by earlier runs (--no-tokens)
        old = json.loads(mpath.read_text()).get("tokenizers", {})
        manifest["tokenizers"] = {**old, **manifest["tokenizers"]}
    mpath.write_text(json.dumps(manifest, indent=1))
    print(json.dumps(timing), flush=True)


if __name__ == "__main__":
    main()
