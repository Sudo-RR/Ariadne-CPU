#!/usr/bin/env python
"""H1-H3: does Ariadne's token space encode integrable structure? Analysis of a built split (integrability_build.py).

    python scripts/integrability_analyse.py --split pilot --out benchmarks/results/integrability/pilot

Representations (per 4x4 patch of a 128 x 128 x-t window, Ariadne's leaf order):
  ariadne    official tokens (morph 13 bit, amp 10 bit) and their latent z (9 numbers)
  untrained  same architecture, random weights: tokens and z
  patchvq    k-means shape code (8,192) + uniform amplitude level (1,024) and the dequantised patch (16 numbers)
  raw        the 16 normalised values (continuous)
H1  single solitary waves: kappa from ONE core token (lookup) / one core vector (kNN); soliton "vocabulary".
H2  overtaking pairs: token change between each separated window and its ideal-elastic twin, eps = 0 vs eps > 0.
H3  pair + mixed windows: (a) ridge probes of KdV charges T1-T4 and Lax data from additive (pooled) features;
    (b) conservation spectra (within- vs total-variance generalised eigenproblem) per eps, with a physical-density
    oracle as the reference.
Splits by trajectory index parity (even = train, odd = test) throughout; all eps share the same initial conditions.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from ariadne_cpu.integrable import controls, probe_store, probing
from ariadne_cpu.integrable import probe_data as pd
from ariadne_cpu.integrable.systems import SYSTEMS
from ariadne_cpu.normalise import from_dict

REPS_CODES = ("ariadne", "untrained", "patchvq")
REPS_VEC = ("ariadne", "untrained", "patchvq", "raw")
N_FOLDS = 5
BG_LEVEL = 0.01          # background patches: within BG_LEVEL of a vacuum everywhere in the patch


class Reps:
    """Per-window representations, computed from stored fields and tokens."""

    def __init__(self, root, manifest, checkpoint, threads, allow_unknown=False):
        from ariadne_cpu.runtime import Tokenizer
        self.system = manifest.get("system", "kdv")
        self.S = SYSTEMS[self.system]
        self.sysarg = None if self.system == "kdv" else self.system
        self.root = Path(root)
        self.norm = from_dict(manifest["normalisation"])
        self.dirs = {k: v["dir"] for k, v in manifest["tokenizers"].items()}
        self.vq = controls.PatchVQ.load(self.root / f"patchvq_{probe_store.physics_key(self.sysarg)}.npz")
        self.codecs = dict(ariadne=Tokenizer.from_checkpoint(checkpoint, threads=threads,
                                                             allow_unknown_checkpoint=allow_unknown),
                           untrained=controls.untrained_tokenizer(checkpoint, seed=0, threads=threads))

    def z(self, rep, m, a):
        with torch.no_grad():
            return self.codecs[rep].latents(m, a).numpy().astype(np.float64)

    def fresh(self, y):
        """Encode a normalised window now (all representations)."""
        out = {}
        for rep in ("ariadne", "untrained"):
            e = self.codecs[rep].encode(np.ascontiguousarray(self.norm.inverse(y), np.float32),
                                        normalisation=self.norm, axes=("x", "t"))
            out[rep] = dict(codes=(e.morph, e.amp), vec=self.z(rep, e.morph, e.amp))
        s, a = self.vq.encode(y)
        out["patchvq"] = dict(codes=(s, a), vec=self.vq.dequantise(s, a))
        out["raw"] = dict(vec=controls.raw_patches(y))
        return out

    def window(self, y, toks, k, cf=False):
        """y: normalised (128, 128) window; toks: stored token dict; k: window index."""
        pre = "cf_" if cf else ""
        out = {}
        for rep, key in (("ariadne", "official"), ("untrained", "untrained")):
            m, a = toks[key][pre + "morph"][k], toks[key][pre + "amp"][k]
            out[rep] = dict(codes=(m, a), vec=self.z(rep, m, a))
        s, a = self.vq.encode(y)
        out["patchvq"] = dict(codes=(s, a), vec=self.vq.dequantise(s, a))
        out["raw"] = dict(vec=controls.raw_patches(y))
        return out


def background(R, U):
    """Patches lying within BG_LEVEL of a vacuum value of the system on all 16 points."""
    P = controls.raw_patches(U)
    return np.any([(np.abs(P - v) < BG_LEVEL).all(1) for v in R.S.vacua], axis=0)


def load_traj(R, split, fam, i, eps):
    f = probe_store.load_field(R.root, split, fam, i, eps, R.sysarg)
    toks = {k: probe_store.load_tokens(d, split, fam, i, eps) for k, d in R.dirs.items()}
    return f, toks


def windows_of(f):
    return [f["u"][:, k * pd.W:(k + 1) * pd.W].astype(np.float64) for k in range(f["u"].shape[1] // pd.W)]


# ──────────────────────────────────────────────────────────────────────────────
# H1
# ──────────────────────────────────────────────────────────────────────────────
def h1(R, split, n, eps_list):
    xp = pd.window_centre_x()
    res = {}
    for eps in eps_list:
        rec = defaultdict(list)
        for i in range(n):
            f, toks = load_traj(R, split, "single", i, eps)
            for k, U in enumerate(windows_of(f)):
                t = (np.arange(k * pd.W, (k + 1) * pd.W) + 0.5) * pd.DT_ROW
                tp = pd.patch_times(t)
                kap, paths = R.S.h1(f["params"], eps, tp)          # target (kappa or v), [(x path at tp, width)]
                core = np.zeros((32, 32), bool)
                for xs, w in paths:
                    dist = np.abs((xp[:, None] - xs[None, :] + pd.L / 2) % pd.L - pd.L / 2)   # (32 bi, 32 bj)
                    core |= dist < 0.5 * w
                core = core.reshape(-1)
                reps = R.window(R.norm.forward(U), toks, k)
                rec["traj"].append(np.full(core.sum(), i))
                rec["window"].append(np.full(core.sum(), k))
                rec["kappa"].append(np.full(core.sum(), kap))
                for r in REPS_CODES:
                    m, a = reps[r]["codes"]
                    rec[r + "_m"].append(m[core])
                    rec[r + "_a"].append(a[core])
                for r in REPS_VEC:
                    rec[r + "_v"].append(reps[r]["vec"][core])
        rec = {k: np.concatenate(v) for k, v in rec.items()}
        y = rec["kappa"]
        # 5 folds of trajectories, stratified by kappa (rank modulo 5): every fold spans the kappa range
        kap_traj = {i: float(y[rec["traj"] == i][0]) for i in range(n)}
        rank = {i: r_ for r_, i in enumerate(sorted(kap_traj, key=kap_traj.get))}
        fold = np.array([rank[i] % N_FOLDS for i in rec["traj"]])
        folds = [(fold != q, fold == q) for q in range(N_FOLDS)]
        out = dict(n_core_patches=int(len(y)), n_traj=n)
        for r in REPS_CODES:
            for key, K in (("morph", rec[r + "_m"]), ("amp", rec[r + "_a"]),
                           ("joint", np.c_[rec[r + "_m"], rec[r + "_a"]])):
                pred, cov = np.empty_like(y), []
                for a_, b_ in folds:
                    pred[b_], seen = probing.lookup_regression(K[a_], y[a_], K[b_])
                    cov.append(seen)
                out[f"{r}_{key}_r2"] = probing.r2(y, pred)
                out[f"{r}_{key}_seen"] = float(np.mean(cov))
            # soliton vocabulary: per trajectory, morph codes on the core
            sets = {i: rec[r + "_m"][rec["traj"] == i] for i in range(n)}
            kap_of = {i: rec["kappa"][rec["traj"] == i][0] for i in range(n)}
            out[f"{r}_codes_per_core_patch"] = float(np.mean([len(np.unique(s)) / len(s) for s in sets.values()]))
            bins = [0, 0.05, 0.1, 0.2, 0.4, 0.8, 2.0]
            jb = defaultdict(list)
            for i in range(n):
                for j in range(i + 1, n):
                    dk = abs(kap_of[i] - kap_of[j])
                    b = int(np.searchsorted(bins, dk, side="right") - 1)
                    jb[b].append(probing.jaccard(sets[i], sets[j]))
            out[f"{r}_jaccard_vs_dkappa"] = {f"{bins[b]}-{bins[b + 1]}": float(np.mean(v))
                                             for b, v in sorted(jb.items())}
            stab = []
            for i in range(n):
                s0 = rec[r + "_m"][(rec["traj"] == i) & (rec["window"] == 0)]
                s2 = rec[r + "_m"][(rec["traj"] == i) & (rec["window"] == 2)]
                stab.append(probing.jaccard(s0, s2))
            out[f"{r}_jaccard_same_soliton_w0_w2"] = float(np.mean(stab))
        for r in REPS_VEC:
            pred = np.empty_like(y)
            for a_, b_ in folds:
                pred[b_] = probing.knn_regression(rec[r + "_v"][a_], y[a_], rec[r + "_v"][b_])
            out[f"{r}_knn_r2"] = probing.r2(y, pred)
        res[f"{eps:.2f}"] = out
        print(f"[H1] eps {eps}: " + ", ".join(f"{k}={v:.3f}" for k, v in out.items()
                                              if k.endswith("r2")), flush=True)
    return res


# ──────────────────────────────────────────────────────────────────────────────
# H2
# ──────────────────────────────────────────────────────────────────────────────
def h2(R, split, n, eps_list):
    rng = np.random.default_rng(0)
    rows = []
    examples = {}
    for eps in eps_list:
        for i in range(n):
            f, toks = load_traj(R, split, "pair", i, eps)
            for k, U in enumerate(windows_of(f)):
                if not f["cf_valid"][k]:
                    continue
                V = f["cf"][k].astype(np.float64)
                n_coll = R.S.n_collisions(f, k, eps)
                ra = R.window(R.norm.forward(U), toks, k)
                rb = R.window(R.norm.forward(V), toks, k, cf=True)
                row = dict(eps=eps, traj=i, window=k, n_coll=n_coll,
                           d_phys=float(np.linalg.norm(U - V) / np.linalg.norm(V)),
                           max_phys=float(np.abs(U - V).max()))
                bg = background(R, V)
                row["bg_fraction"] = float(bg.mean())
                variants = [("", ra)]
                if n_coll >= 1:
                    # surrogate: the same radiation power spectrum with random phases, added to the twin
                    Rr = U - V
                    ph = np.angle(np.fft.fft2(rng.normal(size=Rr.shape)))
                    S = V + np.fft.ifft2(np.abs(np.fft.fft2(Rr)) * np.exp(1j * ph)).real
                    row["d_phys_surr"] = float(np.linalg.norm(S - V) / np.linalg.norm(V))
                    variants.append(("_surr", R.fresh(R.norm.forward(S))))
                for suf, rx in variants:
                    for r in REPS_CODES:
                        (ma, aa), (mb, bb) = rx[r]["codes"], rb[r]["codes"]
                        ch = (ma != mb) | (aa != bb)
                        row[f"{r}_morph{suf}"] = float((ma != mb).mean())
                        row[f"{r}_amp{suf}"] = float((aa != bb).mean())
                        row[f"{r}_any{suf}"] = float(ch.mean())
                        row[f"{r}_any_bg{suf}"] = float(ch[bg].mean()) if bg.any() else float("nan")
                        row[f"{r}_any_fg{suf}"] = float(ch[~bg].mean()) if (~bg).any() else float("nan")
                    for r in REPS_VEC:
                        va, vb = rx[r]["vec"], rb[r]["vec"]
                        row[f"{r}_vec{suf}"] = float(np.linalg.norm(va - vb) / max(np.linalg.norm(vb), 1e-300))
                rows.append(row)
                if i == 0 and n_coll >= 1 and (eps not in examples):
                    examples[eps] = dict(window=k, U=U, V=V, morph_changed=(ra["ariadne"]["codes"][0]
                                                                            != rb["ariadne"]["codes"][0]),
                                         amp_changed=(ra["ariadne"]["codes"][1] != rb["ariadne"]["codes"][1]),
                                         vq_changed=(ra["patchvq"]["codes"][0] != rb["patchvq"]["codes"][0]))
    scores = ["d_phys", "max_phys"] + [f"{r}_{c}" for r in REPS_CODES for c in ("morph", "amp", "any")] + \
             [f"{r}_vec" for r in REPS_VEC]
    summ = {}
    for eps in eps_list:
        for typ in ("pre", "post"):
            sel = [r for r in rows if r["eps"] == eps and ((r["n_coll"] == 0) == (typ == "pre"))]
            summ[f"{eps:.2f}_{typ}"] = dict(n=len(sel), **{s: float(np.median([r[s] for r in sel])) if sel else None
                                                         for s in scores})
    aucs = {}
    for eps in eps_list[1:]:
        for typ in ("pre", "post"):
            neg = [r for r in rows if r["eps"] == eps_list[0] and ((r["n_coll"] == 0) == (typ == "pre"))]
            pos = [r for r in rows if r["eps"] == eps and ((r["n_coll"] == 0) == (typ == "pre"))]
            aucs[f"{eps:.2f}_{typ}"] = {s: probing.auc([r[s] for r in neg], [r[s] for r in pos]) for s in scores}
    from scipy.stats import spearmanr
    post = [r for r in rows if r["n_coll"] >= 1]
    rho = {s: float(spearmanr([r["d_phys"] for r in post], [r[s] for r in post])[0]) for s in scores[2:]}
    from scipy.stats import wilcoxon
    surr = {}
    for eps in eps_list:
        sel = [r for r in rows if r["eps"] == eps and r["n_coll"] >= 1]
        d = {}
        for s in [f"{r}_any" for r in REPS_CODES] + [f"{r}_vec" for r in REPS_VEC] + ["d_phys"]:
            a_ = np.array([r[s] for r in sel])
            b_ = np.array([r[s + "_surr" if s != "d_phys" else "d_phys_surr"] for r in sel])
            p = float(wilcoxon(a_, b_).pvalue) if len(sel) > 5 and np.any(a_ != b_) else float("nan")
            d[s] = dict(median_real=float(np.median(a_)), median_surrogate=float(np.median(b_)),
                        median_ratio=float(np.median(a_ / np.maximum(b_, 1e-300))), wilcoxon_p=p)
        surr[f"{eps:.2f}"] = d
    print("[H2] token change real / phase-randomised surrogate (median ratio): " + "; ".join(
        f"{e}: ariadne {v['ariadne_any']['median_ratio']:.2f} vq {v['patchvq_any']['median_ratio']:.2f}"
        for e, v in surr.items()), flush=True)
    print("[H2] AUC eps=0 vs eps (post): " + "; ".join(
        f"{e}: phys {a['d_phys']:.2f} ariadne {a['ariadne_any']:.2f} vq {a['patchvq_any']:.2f}"
        for e, a in aucs.items() if e.endswith("post")), flush=True)
    return dict(rows=rows, summary=summ, auc=aucs, spearman_post=rho, surrogate=surr), examples


SENS_DELTAS = tuple(10.0 ** np.arange(-6, -0.5, 0.5))


def h2_sensitivity(R, split, n_pairs, n_windows=6, deltas=SENS_DELTAS, seed=0):
    """Token flips vs the amplitude delta of a smooth random perturbation added to separated KdV pair windows:
    xi = low-pass Gaussian noise (Fourier modes |k_x|, |k_t| <= 8, max |xi| = 1), U' = U + delta xi."""
    rng = np.random.default_rng(seed)
    out = {r: dict(bg=[], fg=[]) for r in REPS_CODES}
    out["raw_rel"] = []
    used = 0
    for i in range(n_pairs):
        f, toks = load_traj(R, split, "pair", i, R.S.integrable_eps)
        if not f["cf_valid"][0]:
            continue
        U = windows_of(f)[0]
        bg = background(R, U)
        base = R.fresh(R.norm.forward(U))
        F = np.fft.fft2(rng.normal(size=U.shape))
        k = np.abs(np.fft.fftfreq(128, 1 / 128))
        F[(k[:, None] > 8) | (k[None, :] > 8)] = 0
        xi = np.fft.ifft2(F).real
        xi /= np.abs(xi).max()
        rows = {r: ([], []) for r in REPS_CODES}
        for d in deltas:
            p = R.fresh(R.norm.forward(U + d * xi))
            for r in REPS_CODES:
                ch = (p[r]["codes"][0] != base[r]["codes"][0]) | (p[r]["codes"][1] != base[r]["codes"][1])
                rows[r][0].append(float(ch[bg].mean()) if bg.any() else float("nan"))
                rows[r][1].append(float(ch[~bg].mean()))
        for r in REPS_CODES:
            out[r]["bg"].append(rows[r][0])
            out[r]["fg"].append(rows[r][1])
        used += 1
        if used == n_windows:
            break
    res = dict(deltas=list(deltas), n_windows=used)
    for r in REPS_CODES:
        res[r] = dict(bg=np.nanmean(out[r]["bg"], 0).tolist(), fg=np.nanmean(out[r]["fg"], 0).tolist())
    print("[H2s] Ariadne bg flips: " + " ".join(f"{d:.0e}:{v:.2f}" for d, v in zip(deltas, res["ariadne"]["bg"],
                                                                                    strict=True)), flush=True)
    return res


# ──────────────────────────────────────────────────────────────────────────────
# H3
# ──────────────────────────────────────────────────────────────────────────────
def h3_collect(R, split, counts, eps_list):
    data = defaultdict(list)
    for eps in eps_list:
        for fam in ("pair", "mixed"):
            for i in range(counts[fam]):
                f, toks = load_traj(R, split, fam, i, eps)
                for k, U in enumerate(windows_of(f)):
                    reps = R.window(R.norm.forward(U), toks, k)
                    data["eps"].append(eps)
                    data["group"].append(f"{fam}{i}")
                    data["index"].append(i)
                    data["window"].append(k)
                    data["targets"].append(R.S.h3_targets(f, k, eps))
                    data["oracle"].append(R.S.oracle(f, k, eps))
                    for r in ("ariadne", "untrained", "patchvq"):
                        m, a = reps[r]["codes"]
                        h = np.zeros(8192 + 1024)
                        np.add.at(h, m, 1.0)
                        np.add.at(h, 8192 + a, 1.0)
                        data[r + "_hist"].append(sp.csr_matrix(h / 1024.0))
                    for r in REPS_VEC:
                        data[r + "_pooled"].append(probing.pooled(reps[r]["vec"]))
                    data["raw_linear"].append(reps["raw"]["vec"].mean(0))
    out = {}
    for k, v in data.items():
        out[k] = sp.vstack(v).tocsr() if k.endswith("_hist") else np.asarray(v)
    return out


FEATS = ("oracle", "ariadne_pooled", "ariadne_hist", "untrained_pooled", "untrained_hist", "patchvq_pooled",
         "patchvq_hist", "raw_pooled", "raw_linear")


def h3(D, eps_list, d_spec, S):
    TARGETS = S.h3_targets_names
    tr = D["index"] % 2 == 0
    res = dict(probes={}, sample_efficiency={}, spectra={})
    for fname in FEATS:
        X = D[fname]
        for ti, tn in enumerate(TARGETS):
            y = D["targets"][:, ti]
            predict, alpha = probing.ridge_fit(X[tr], y[tr], D["group"][tr])
            yh = predict(X[~tr])
            per = {f"{e:.2f}": probing.r2(y[~tr][D["eps"][~tr] == e], yh[D["eps"][~tr] == e]) for e in eps_list}
            res["probes"][f"{fname}:{tn}"] = dict(r2_all=probing.r2(y[~tr], yh), r2_by_eps=per, alpha=alpha)
    groups_tr = np.unique(D["group"][tr])
    rng = np.random.default_rng(0)
    for fname in ("oracle", "ariadne_pooled", "patchvq_pooled", "raw_pooled", "ariadne_hist"):
        for tn in S.sample_eff_targets:
            y = D["targets"][:, TARGETS.index(tn)]
            curve = []
            for frac in (0.125, 0.25, 0.5, 1.0):
                gs = rng.choice(groups_tr, max(4, int(frac * len(groups_tr))), replace=False)
                s = np.isin(D["group"], gs) & tr
                predict, _ = probing.ridge_fit(D[fname][s], y[s], D["group"][s])
                curve.append(dict(n_windows=int(s.sum()), r2=probing.r2(y[~tr], predict(D[fname][~tr]))))
            res["sample_efficiency"][f"{fname}:{tn}"] = curve
    from sklearn.decomposition import TruncatedSVD
    for fname in FEATS:
        for e in eps_list:
            s = D["eps"] == e
            X = D[fname]
            if sp.issparse(X):
                svd = TruncatedSVD(n_components=min(30, X.shape[1] - 1), random_state=0).fit(X[s & tr])
                Xd = svd.transform(X[s])
            else:
                Xd = X[s]
            d = Xd.shape[1] if fname == "oracle" else min(d_spec, Xd.shape[1])   # the oracle is never truncated
            gte = D["group"][s][~tr[s]]
            o = probing.conservation_spectrum(Xd[tr[s]], D["group"][s][tr[s]], Xd[~tr[s]], gte, d=d)
            boot = probing.bootstrap_spectrum(Xd[~tr[s]], gte, o, n_boot=200, seed=0)
            res["spectra"][f"{fname}:{e:.2f}"] = dict(lam_train=o["lam_train"].tolist(),
                                                      lam_test=o["lam_test"].tolist(), d=o["d"],
                                                      lam_test_lo=np.percentile(boot, 2.5, 0).tolist(),
                                                      lam_test_hi=np.percentile(boot, 97.5, 0).tolist())
    # the oracle's 4th direction: KdV's fourth charge, conserved only at eps = 0
    j = S.key_direction
    print(f"[H3] test lambda_{j + 1} by eps: " + "; ".join(
        f"{f}: " + " ".join(f"{res['spectra'][f'{f}:{e:.2f}']['lam_test'][j]:.3f}" for e in eps_list)
        for f in ("oracle", "ariadne_pooled", "patchvq_pooled", "raw_pooled")), flush=True)
    return res


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", default="kdv", choices=sorted(SYSTEMS))
    ap.add_argument("--split", required=True)
    ap.add_argument("--root", default=".cache/ariadne_cpu/integrability")
    ap.add_argument("--checkpoint", default=os.environ.get("ARIADNE_CPU_CHECKPOINT",
                                                           "upstream/ariadne/weights/ariadne_final.pt"))
    ap.add_argument("--allow-unknown-checkpoint", action="store_true",
                    help="'ariadne' = a checkpoint other than the official one (e.g. the C2 fine-tune)")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--d", type=int, default=12, help="components in the conservation spectra")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    ap_sys = a.system
    prefix = "" if ap_sys == "kdv" else f"{ap_sys}_"
    man = json.loads((root / f"manifest_{prefix}{a.split}.json").read_text())
    R = Reps(root, man, a.checkpoint, a.threads, a.allow_unknown_checkpoint)
    eps_list = man["eps"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    S = R.S
    res = dict(system=R.system, split=a.split, counts=man["counts"], eps=eps_list,
               eps_labels=[S.label(e) for e in eps_list], key_direction=S.key_direction,
               target_name=S.target_name, targets=list(S.h3_targets_names),
               normalisation=man["normalisation"], physics_key=man["physics_key"])
    res["H1"] = h1(R, a.split, man["counts"]["single"], eps_list)
    res["H2"], ex = h2(R, a.split, man["counts"]["pair"], eps_list)
    res["H2"]["sensitivity"] = h2_sensitivity(R, a.split, man["counts"]["pair"])
    D = h3_collect(R, a.split, man["counts"], eps_list)
    res["H3"] = h3(D, eps_list, a.d, S)
    res["seconds"] = time.perf_counter() - t0
    (out / "results.json").write_text(json.dumps(_jsonable(res), indent=1))
    np.savez_compressed(out / "h2_examples.npz", **{f"{k}_{e:.2f}": v for e, d in ex.items() for k, v in d.items()})
    np.savez_compressed(out / "h3_windows.npz", eps=D["eps"], group=D["group"], window=D["window"],
                        targets=D["targets"], oracle=D["oracle"], ariadne_pooled=D["ariadne_pooled"],
                        patchvq_pooled=D["patchvq_pooled"], raw_pooled=D["raw_pooled"])
    print(f"[done] {res['seconds']:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
