#!/usr/bin/env python
"""Gate A: run the UNMODIFIED pinned upstream Ariadne code on CPU in FP32, exactly as
scripts/joint/eval_joint.py (Evaluator.run / eval_grid_item) does for a 2D grid field, and save golden outputs.

    python scripts/reference_upstream.py --out reference --threads 4

Pipeline per field (normalised float32, identity transform):
  Grid2DBuilder((128,128), p=4, overlap=0.5, knn=12).window(y, meta) -> collate_windows -> to_device(cpu)
  -> precision_mode("fp32", cpu) -> model.reconstruct(b) -> scatter through builder.gl.carve[q_leaf, q_slot].
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ariadne_cpu.fields import FIXTURES  # noqa: E402

REF_FIXTURES = ["sinusoid", "kdv_soliton", "kdv_two_soliton", "asym_gaussian", "constant", "near_constant"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def tensor_digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--upstream", default=str(ROOT / "upstream" / "ariadne"))
    ap.add_argument("--checkpoint", default=None, help="default: <upstream>/weights/ariadne_final.pt")
    ap.add_argument("--out", default=str(ROOT / "reference"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--thread-sweep", default="1,2,4,8,12", help="token agreement vs --threads")
    ap.add_argument("--fixtures", default=",".join(REF_FIXTURES))
    a = ap.parse_args()

    up = Path(a.upstream).resolve()
    sys.path.insert(0, str(up))
    import torch
    from ariadne.joint.model import build_from_checkpoint
    from ariadne.joint.windows import GRID_BLOCK, KNN, OVERLAP, Grid2DBuilder, collate_windows
    from ariadne.dataloader.region_patches import to_device
    from ariadne.model.mixed_precision import precision_mode

    torch.backends.cuda.matmul.allow_tf32 = False      # as eval_joint.py; no effect on CPU
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(a.threads)
    dev = torch.device("cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    ck_path = Path(a.checkpoint or up / "weights" / "ariadne_final.pt")
    rep = dict(upstream_commit=os.popen(f'git -C "{up}" rev-parse HEAD').read().strip(),
               checkpoint=dict(path=str(ck_path), bytes=ck_path.stat().st_size, sha256=sha256(ck_path)),
               env=dict(python=sys.version, platform=platform.platform(), processor=platform.processor(),
                        torch=torch.__version__, numpy=np.__version__, threads=a.threads,
                        cpu_count=os.cpu_count(), cuda_available=torch.cuda.is_available()),
               grid=dict(shape=[128, 128], p=GRID_BLOCK[2], overlap=OVERLAP, knn=KNN), precision="fp32")
    import scipy
    rep["env"]["scipy"] = scipy.__version__

    # ── load ────────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    try:
        ck = torch.load(ck_path, map_location="cpu", weights_only=True)
        rep["weights_only_load"] = True
    except Exception as ex:                                     # noqa: BLE001 -- recorded, then the trusted path
        rep["weights_only_load"] = f"failed: {type(ex).__name__}: {str(ex)[:300]}"
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    t_torchload = time.perf_counter() - t0
    model = build_from_checkpoint(ck, "cpu")
    t_load = time.perf_counter() - t0
    rep["checkpoint"].update(keys=sorted(ck.keys()), phase=ck.get("phase"), step=ck.get("step"))
    assert model.phase == "B", model.phase
    assert not model.training
    devs = {str(p.device) for p in model.parameters()} | {str(b.device) for b in model.buffers()}
    assert devs == {"cpu"}, devs
    n_all = sum(p.numel() for p in model.parameters())
    n_local = sum(p.numel() for p in model.tok.dec.parameters())
    rep["model"] = dict(params_total=n_all, params_local_decoder_unused_phase_b=n_local,
                        params_used=n_all - n_local, morph_codes=int(model.tok.morph_q.codebook_size),
                        amp_levels=int(model.tok.amp_L), fsq_scale=float(model.tok.fsq_scale),
                        amp_scale=float(model.tok.amp_scale), vq_scale=float(model.tok.morph_q.scale),
                        nm=int(model.tok.nm))
    buf0 = {k: tensor_digest(v) for k, v in model.tok.morph_q.state_dict().items()}

    # ── geometry ────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    bld = Grid2DBuilder((128, 128), GRID_BLOCK[2], OVERLAP, KNN)
    t_geo = time.perf_counter() - t0

    def run(y, threads=None):
        if threads:
            torch.set_num_threads(threads)
        t0 = time.perf_counter()
        w = bld.window(y, dict(ds="adhoc", field="u"))
        b = to_device(collate_windows([w]), dev)
        t1 = time.perf_counter()
        with precision_mode("fp32", dev):
            pred, tk = model.reconstruct(b, chunk=1 << 18)
        t2 = time.perf_counter()
        if threads:
            torch.set_num_threads(a.threads)
        return w, b, pred, tk, (t1 - t0, t2 - t1)

    rep["timing_s"] = dict(torch_load=t_torchload, load_and_build=t_load, geometry_cold=t_geo)
    rep["fixtures"] = {}
    sweep = [int(x) for x in a.thread_sweep.split(",") if x]
    for name in a.fixtures.split(","):
        y = FIXTURES[name]()
        w, b, pred, tk, (tp, tr) = run(y)
        q_gidx = bld.gl.carve[w["q_leaf"], w["q_slot"]]
        mi, ai = tk["morph_idx"].numpy(), tk["amp_idx"].numpy()
        chk = dict(n_tokens=int(mi.size), morph_min=int(mi.min()), morph_max=int(mi.max()),
                   amp_min=int(ai.min()), amp_max=int(ai.max()), pred_finite=bool(torch.isfinite(pred).all()),
                   n_q=int(pred.numel()), carve_covers=bool(len(q_gidx) == y.size and len(np.unique(q_gidx)) == y.size),
                   n_edges=int(b["e_src"].numel()), n_pou_pairs=int(b["p_pt"].numel()),
                   z_shape=list(tk["z"].shape))
        assert chk["n_tokens"] == 1024 and 0 <= chk["morph_min"] and chk["morph_max"] <= 8191
        assert 0 <= chk["amp_min"] and chk["amp_max"] <= 1023 and chk["pred_finite"] and chk["carve_covers"]
        grid = np.empty(y.size, np.float64)
        grid[q_gidx] = pred.double().numpy()
        grid = grid.reshape(y.shape)
        err = grid - y.astype(np.float64)
        den = np.abs(y).sum()
        chk["err_vs_true"] = dict(mae=float(np.abs(err).mean()), max_abs=float(np.abs(err).max()),
                                  rel_l1=(float(np.abs(err).sum() / den) if den > 0 else None),
                                  rel_l2=(float(np.sqrt((err ** 2).sum() / (y.astype(np.float64) ** 2).sum()))
                                          if den > 0 else None))
        # determinism at fixed threads
        same = []
        times = [tr]
        for _ in range(a.repeats - 1):
            _, _, p2, tk2, (_, tr2) = run(y)
            times.append(tr2)
            same.append(bool(torch.equal(tk2["morph_idx"], tk["morph_idx"])
                             and torch.equal(tk2["amp_idx"], tk["amp_idx"])
                             and torch.equal(p2, pred)))
        chk["repeat_bitwise_identical"] = same
        chk["reconstruct_s"] = times
        chk["prepare_s"] = tp
        # thread sweep: tokens and prediction vs the --threads run
        ts = {}
        for n in sweep:
            _, _, p3, tk3, (_, tr3) = run(y, threads=n)
            ts[n] = dict(morph_agree=float((tk3["morph_idx"] == tk["morph_idx"]).float().mean()),
                         amp_agree=float((tk3["amp_idx"] == tk["amp_idx"]).float().mean()),
                         z_max_abs_diff=float((tk3["z"] - tk["z"]).abs().max()),
                         pred_max_abs_diff=float((p3 - pred).abs().max()), reconstruct_s=tr3)
        chk["thread_sweep_vs_ref"] = ts
        rep["fixtures"][name] = chk
        np.savez(out / f"{name}.npz", y=y, morph_idx=mi, amp_idx=ai, z=tk["z"].numpy(), zpre=tk["zpre"].numpy(),
                 pred_leaf_order=pred.numpy(), pred_grid=grid, q_gidx=q_gidx)
        print(f"[ref] {name:16s} tokens {chk['n_tokens']} morph [{chk['morph_min']},{chk['morph_max']}] amp "
              f"[{chk['amp_min']},{chk['amp_max']}] relL1 {chk['err_vs_true']['rel_l1']} max|e| "
              f"{chk['err_vs_true']['max_abs']:.3e} | reconstruct {np.median(times):.3f}s | repeat-identical {same} | "
              f"threads " + " ".join(f"{n}:{v['morph_agree']:.4f}/{v['amp_agree']:.4f}/{v['reconstruct_s']:.2f}s"
                                     for n, v in ts.items()), flush=True)
    buf1 = {k: tensor_digest(v) for k, v in model.tok.morph_q.state_dict().items()}
    rep["codebook_buffers_unchanged"] = buf0 == buf1
    (out / "reference.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: rep[k] for k in ("checkpoint", "model", "timing_s", "weights_only_load",
                                          "codebook_buffers_unchanged")}, indent=1, default=str))


if __name__ == "__main__":
    main()
