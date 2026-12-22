#!/usr/bin/env python
"""LA1 and LA2 of docs/latent_hypothesis.md: Ariadne's continuous encoder states (zpre, fc) on the kink-theory eval
split, built with `integrability_build.py --system kg --split eval --latents`. GitHub Actions only (latent-probe.yml).

    python scripts/latent_analyse.py --system kg --split eval --out benchmarks/results/latent/kg
    python scripts/latent_analyse.py --la3 benchmarks/results/spectral/eval_latents      # after spectral-study.yml

LA1: blind conservation spectrum (as H3b, d = 10): held-out lambda of the key direction, sine-Gordon vs phi^4.
LA2: kink velocity from one core patch (as H1): 5-fold kNN R^2, folds stratified by velocity.
References recomputed in the same run: Ariadne's token latent z, raw patches, PatchVQ (as integrability_analyse.py).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import integrability_analyse as IA
import numpy as np

from ariadne_cpu.integrable import probe_store, probing
from ariadne_cpu.integrable import probe_data as pd

STATE_REPS = ("ariadne_zpre", "ariadne_fc", "untrained_zpre", "untrained_fc")
LA2_REPS = ("ariadne", "raw", "patchvq") + STATE_REPS
LA1_FEATS = ("ariadne_pooled", "raw_pooled", "patchvq_pooled", "ariadne_zpre_pooled", "untrained_zpre_pooled",
             "ariadne_fc_mean", "untrained_fc_mean")
TOK = dict(ariadne="official", untrained="untrained")


def latents(R, split, fam, i, e):
    return {m: probe_store.load_latents(R.dirs[TOK[m]], split, fam, i, e) for m in TOK}


def core_mask(R, f, k, eps, transpose=False):
    """H1's core patches of window k (integrability_analyse.h1), and the target."""
    xp = pd.window_centre_x()
    t = (np.arange(k * pd.W, (k + 1) * pd.W) + 0.5) * pd.DT_ROW
    target, paths = R.S.h1(f["params"], eps, pd.patch_times(t))
    core = np.zeros((32, 32), bool)
    for xs, w in paths:
        dist = np.abs((xp[:, None] - xs[None, :] + pd.L / 2) % pd.L - pd.L / 2)
        core |= dist < 0.5 * w
    return (core.T if transpose else core).reshape(-1), target            # leaf = (axis-0 block) * 32 + axis-1 block


def la2(R, split, n, eps_list, transpose=False):
    res = {}
    for eps in eps_list:
        rec = defaultdict(list)
        for i in range(n):
            f, toks = IA.load_traj(R, split, "single", i, eps)
            L = latents(R, split, "single", i, eps)
            for k, U in enumerate(IA.windows_of(f)):
                core, target = core_mask(R, f, k, eps, transpose)
                reps = R.window(R.norm.forward(U.T if transpose else U), toks, k)
                rec["traj"].append(np.full(core.sum(), i))
                rec["y"].append(np.full(core.sum(), target))
                for r in ("ariadne", "raw", "patchvq"):
                    rec[r].append(reps[r]["vec"][core])
                for m in TOK:
                    rec[m + "_zpre"].append(L[m]["zpre"][k][core])
                    rec[m + "_fc"].append(L[m]["fc"][k][core])
        rec = {k: np.concatenate(v) for k, v in rec.items()}
        y = rec["y"]
        y_traj = {i: float(y[rec["traj"] == i][0]) for i in range(n)}
        rank = {i: r_ for r_, i in enumerate(sorted(y_traj, key=y_traj.get))}
        fold = np.array([rank[i] % IA.N_FOLDS for i in rec["traj"]])
        out = dict(n_core_patches=int(len(y)))
        for r in LA2_REPS:
            pred = np.empty_like(y)
            for q in range(IA.N_FOLDS):
                a_, b_ = fold != q, fold == q
                pred[b_] = probing.knn_regression(rec[r][a_], y[a_], rec[r][b_])
            out[f"{r}_knn_r2"] = probing.r2(y, pred)
        res[f"{eps:.2f}"] = out
        print(f"[LA2] eps {eps}: " + ", ".join(f"{k}={v:.3f}" for k, v in out.items() if k.endswith("r2")), flush=True)
    return res


def la1(R, split, counts, eps_list, d, transpose=False):
    D = defaultdict(list)
    for eps in eps_list:
        for fam in ("pair", "mixed"):
            for i in range(counts[fam]):
                f, toks = IA.load_traj(R, split, fam, i, eps)
                L = latents(R, split, fam, i, eps)
                for k, U in enumerate(IA.windows_of(f)):
                    reps = R.window(R.norm.forward(U.T if transpose else U), toks, k)
                    D["eps"].append(eps)
                    D["group"].append(f"{fam}{i}")
                    D["index"].append(i)
                    for r in ("ariadne", "raw", "patchvq"):
                        D[r + "_pooled"].append(probing.pooled(reps[r]["vec"]))
                    for m in TOK:
                        D[m + "_zpre_pooled"].append(probing.pooled(L[m]["zpre"][k]))
                        D[m + "_fc_mean"].append(L[m]["fc_mean"][k])
    D = {k: np.asarray(v) for k, v in D.items()}
    tr = D["index"] % 2 == 0
    j = R.S.key_direction
    spectra = {}
    for fname in LA1_FEATS:
        for e in eps_list:
            s = D["eps"] == e
            X, g = D[fname][s], D["group"][s]
            o = probing.conservation_spectrum(X[tr[s]], g[tr[s]], X[~tr[s]], g[~tr[s]], d=d)
            boot = probing.bootstrap_spectrum(X[~tr[s]], g[~tr[s]], o, n_boot=200, seed=0)
            spectra[f"{fname}:{e:.2f}"] = dict(lam_test=o["lam_test"].tolist(), d=o["d"],
                                               lam_test_lo=np.percentile(boot, 2.5, 0).tolist(),
                                               lam_test_hi=np.percentile(boot, 97.5, 0).tolist())
    print(f"[LA1] test lambda_{j + 1}: " + "; ".join(
        f"{f}: " + " ".join(f"{spectra[f'{f}:{e:.2f}']['lam_test'][j]:.3f}" for e in eps_list) for f in LA1_FEATS),
        flush=True)
    return dict(spectra=spectra, key_direction=j, d=d)


def disjoint(a, b, j):
    return bool(a["lam_test_hi"][j] < b["lam_test_lo"][j] or b["lam_test_hi"][j] < a["lam_test_lo"][j])


def verdicts(l1, l2, eps_list):
    """Frozen rules of docs/latent_hypothesis.md (LA1: disjoint intervals; LA2: R^2 >= 0.80 for both theories)."""
    j, e0, e1 = l1["key_direction"], f"{eps_list[0]:.2f}", f"{eps_list[-1]:.2f}"
    S = l1["spectra"]
    v = {}
    for name, f in (("zpre", "ariadne_zpre_pooled"), ("fc", "ariadne_fc_mean"),
                    ("untrained_zpre", "untrained_zpre_pooled"), ("untrained_fc", "untrained_fc_mean")):
        v[f"LA1_{name}"] = disjoint(S[f"{f}:{e0}"], S[f"{f}:{e1}"], j)
    for name in ("zpre", "fc", "untrained_zpre", "untrained_fc"):
        rep = name if name.startswith("untrained") else f"ariadne_{name}"
        v[f"LA2_{name}"] = bool(all(l2[e][f"{rep}_knn_r2"] >= 0.80 for e in (e0, e1)))
    return v


def la3(results_dir):
    """LA3 verdicts from a spectral_analyse / sg_spectral_analyse results.json that includes the zpre reps (SC2 rule:
    zpre <= 2 x raw and below untrained zpre with disjoint CIs, per region)."""
    import spectral_analyse as SA
    p = Path(results_dir) / "results.json"
    L2 = json.loads(p.read_text())["L2"]
    v = {}
    for reg in ("e_q_bound", "e_q_cont"):
        A, Rw, U = (L2[r]["all"][reg] for r in ("ariadne_zpre", "raw", "untrained_zpre"))
        v[f"LA3_{reg}"] = dict(pass_=bool(A[0] <= 2 * Rw[0] and SA._disjoint_below(A, U)), ratio_to_raw=A[0] / Rw[0],
                               zpre=A, raw=Rw, untrained_zpre=U, token_z=L2["ariadne"]["all"][reg])
    (p.parent / "latent_la3.json").write_text(json.dumps(v, indent=1))
    print(json.dumps(v, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", default="kg")
    ap.add_argument("--split", default="eval")
    ap.add_argument("--root", default=".cache/ariadne_cpu/integrability")
    ap.add_argument("--checkpoint", default=os.environ.get("ARIADNE_CPU_CHECKPOINT",
                                                           "upstream/ariadne/weights/ariadne_final.pt"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--d", type=int, default=10)
    ap.add_argument("--out")
    ap.add_argument("--la3", help="score LA3 from this spectral results folder instead")
    ap.add_argument("--transpose", action="store_true", help="B1: windows built with --transpose (manifest *_T.json)")
    a = ap.parse_args()
    if a.la3:
        return la3(a.la3)
    root = Path(a.root)
    prefix = "" if a.system == "kdv" else f"{a.system}_"
    man = json.loads((root / f"manifest_{prefix}{a.split}{'_T' if a.transpose else ''}.json").read_text())
    R = IA.Reps(root, man, a.checkpoint, a.threads)
    eps_list = man["eps"]
    t0 = time.perf_counter()
    l2 = la2(R, a.split, man["counts"]["single"], eps_list, a.transpose)
    l1 = la1(R, a.split, man["counts"], eps_list, a.d, a.transpose)
    res = dict(system=a.system, split=a.split, transpose=a.transpose, counts=man["counts"], eps=eps_list,
               LA1=l1, LA2=l2, verdicts=verdicts(l1, l2, eps_list), seconds=time.perf_counter() - t0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(IA._jsonable(res), indent=1))
    print(json.dumps(res["verdicts"], indent=1), flush=True)


if __name__ == "__main__":
    main()
