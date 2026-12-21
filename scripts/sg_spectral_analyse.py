#!/usr/bin/env python
"""SC4 of the spectral-curve study (docs/curve_hypothesis.md): SC1-SC3 with the sine-Gordon curve, sine-Gordon
(eps = 0) vs phi^4 (eps = 1), for a split built by sg_spectral_build.py.

    python scripts/sg_spectral_analyse.py --split pilot --train codebook --out benchmarks/results/spectral/sg_pilot

Same structure, statistics and thresholds as spectral_analyse.py (whose helpers are reused):
L1  curves of decoded fields against the lifted 256-point truth: bound-state count (with multiplicity) and relative
    position error, continuum gap widths above the resolvability floor, e_q on Z_B and Z_C.
L2  patch-local MLP g: features -> complex interaction-picture residuals of the patch's 4 rows, composed exactly.
L3  static witness (single family: sum of continuum gaps) and dynamic witness (q drift, pair family;
    mixed reported separately).
References that are not scored: sampled (128-point chi), noise (sampled + Ariadne-sized white noise),
unlifted (sine-Gordon only: the curve of phi itself, which chi cannot see).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spectral_analyse as SA  # noqa: E402

from ariadne_cpu.integrable import probe_store  # noqa: E402
from ariadne_cpu.integrable import sg_probe as P  # noqa: E402

ROOT = SA.ROOT
L1_REPS = ("sampled", "ariadne", "untrained", "patchvq", "noise")
L2_REPS = ("raw", "ariadne", "untrained", "patchvq")
NB = P.NB
EPS = (0.0, 1.0)


def load_manifest(split):
    man = json.loads((ROOT / f"manifest_kg_{split}.json").read_text())
    for v in man["tokenizers"].values():
        v["dir"] = v["dir"].replace("\\", "/")
    return man


def load_curves(man, split):
    C = {}
    for fam, i, e in SA.items(man):
        with np.load(SA.spec_root(man) / "curves" / split / probe_store.name(fam, i, e)) as z:
            C[(fam, i, e)] = {k: z[k] for k in z.files}
    return C


def gap_floor(C):
    """10 x the median over sine-Gordon PAIR trajectories of the truth's max row-to-row gap drift (Deviation 7: the
    mixed family is excluded because the chi lift is not isospectral for breathers, so its drift is not noise)."""
    d = []
    for (fam, _, e), c in C.items():
        if e == 0.0 and fam == "pair":
            g = c["truth_gaps"].reshape(-1, P.N_GAPS)
            ok = np.isfinite(g).all(0)
            if ok.any():
                d.append(np.nanmax(np.abs(g[:, ok] - g[0, ok])))
    return 10.0 * float(np.median(d)) if d else float("nan")


def _e_q(dq):
    dq = dq.reshape(-1, len(P.Z))
    return (float(np.median(np.sqrt((dq[:, :NB] ** 2).mean(1)))),
            float(np.median(np.sqrt((dq[:, NB:] ** 2).mean(1)))))


def l1_metrics(C, floor):
    out = {}
    for rep in L1_REPS:
        r = {}
        for e in list(EPS) + ["all"]:
            cnt, zerr, gerr, qb, qc = [], [], [], [], []
            for (_, _, ee), c in C.items():
                if e != "all" and ee != e:
                    continue
                nt, nr = c["truth_n_eig"].reshape(-1), c[f"{rep}_n_eig"].reshape(-1)
                cnt.append(float((nt == nr).mean()))
                zt = c["truth_eigs"].reshape(-1, 2 * P.K_MAX)
                zr = c[f"{rep}_eigs"].reshape(-1, 2 * P.K_MAX)
                ok = nt == nr
                rel = np.abs(zr[ok] - zt[ok]) / np.abs(zt[ok])
                zerr.append(float(np.nanmedian(rel)) if np.isfinite(rel).any() else np.nan)
                gt, gr = c["truth_gaps"].reshape(-1, P.N_GAPS), c[f"{rep}_gaps"].reshape(-1, P.N_GAPS)
                res = np.isfinite(gt) & (gt > floor)
                ge = np.abs(np.nan_to_num(gr, nan=0.0) - gt)[res] / gt[res]
                gerr.append(float(np.median(ge)) if ge.size else np.nan)
                b, cc = _e_q(np.abs(c[f"{rep}_q"] - c["truth_q"]))
                qb.append(b)
                qc.append(cc)
            r[str(e)] = dict(count_correct=float(np.mean(cnt)), z_rel_err=SA.boot_ci(zerr),
                             gap_rel_err=SA.boot_ci(gerr), e_q_bound=SA.boot_ci(qb), e_q_cont=SA.boot_ci(qc))
        out[rep] = r
    lift = [_e_q(np.abs(c["unlifted_q"] - c["truth_q"])) for (_, _, e), c in C.items() if e == 0.0]
    out["lift_effect_sine_gordon"] = dict(e_q_bound=SA.boot_ci([v[0] for v in lift]),
                                          e_q_cont=SA.boot_ci([v[1] for v in lift]))
    return out


# ── L2 ─────────────────────────────────────────────────────────────────────────

def _real(R):
    R = np.asarray(R)
    return np.concatenate([R.real, R.imag], -1).reshape(len(R), -1).astype(np.float32)


def eval_features(man, split, fam, i, e, rep, F, norm, vq):
    from ariadne_cpu.integrable import controls
    f = probe_store.load_field(ROOT, split, fam, i, e, system="kg")
    nw = f["u"].shape[1] // P.W
    leaves = (np.arange(32)[None, :] * 32 + P.BLOCKS[:, None])
    out = []
    if rep.endswith("_zpre"):
        key = "official" if rep.startswith("ariadne") else "untrained"
        z = probe_store.load_latents(man["tokenizers"][key]["dir"], split, fam, i, e)["zpre"]
        out = [z[k][leaves] for k in range(nw)]
    elif rep in ("ariadne", "untrained"):
        key = "official" if rep == "ariadne" else "untrained"
        t = probe_store.load_tokens(man["tokenizers"][key]["dir"], split, fam, i, e)
        for k in range(nw):
            out.append(F.z(rep, t["morph"][k], t["amp"][k])[leaves])
    else:
        for k in range(nw):
            y = norm.forward(f["u"][:, k * P.W:(k + 1) * P.W].astype(np.float64))
            Pp = controls.raw_patches(y) if rep == "raw" else vq.dequantise(*vq.encode(y))
            out.append(Pp[leaves].astype(np.float32))
    return np.stack(out)


def l2_run(man_tr, man_ev, split_tr, split_ev, C, width, epochs, log):
    from ariadne_cpu.integrable import controls
    from ariadne_cpu.normalise import from_dict
    D = dict(np.load(SA.spec_root(man_tr) / "l2" / f"{split_tr}.npz"))
    shp = D["R"].shape[1:]                                                   # (4, n_z, 2, 2)
    Y = _real(D["R"].reshape(len(D["R"]), -1)[..., None]).reshape(len(D["R"]), -1)
    F = SA.Feat()
    norm = from_dict(man_ev["normalisation"])
    vq = controls.PatchVQ.load(ROOT / f"patchvq_{man_ev['physics_key']}.npz")
    q_hat, info = {}, {}
    n_out = int(np.prod(shp))
    for rep in SA.reps_of(D):
        t0 = time.perf_counter()
        X = F.from_l2(D, rep)
        log(f"[L2] {rep}: train {X.shape} -> {Y.shape}")
        gd = SA.train_g(X, Y, width, epochs, log=log)
        info[rep] = dict(val_mse_scaled=gd["val_mse"], n_train=len(X))
        for key in C:
            fam, i, e = key
            Xe = eval_features(man_ev, split_ev, fam, i, e, rep, F, norm, vq)
            nw = Xe.shape[0]
            Yh = SA.predict(gd, Xe.reshape(-1, Xe.shape[-1])).reshape(-1, n_out, 2)
            R = (Yh[..., 0] + 1j * Yh[..., 1]).reshape((nw, 8, 32) + shp).transpose(0, 1, 3, 2, 4, 5, 6)
            q_hat[(rep, key)] = P.compose(R.astype(np.complex128)).reshape(nw, len(P.ROWS), len(P.Z))
        info[rep]["seconds"] = time.perf_counter() - t0
        log(f"[L2] {rep}: done {info[rep]['seconds']:.0f}s")
    return q_hat, info


def l2_metrics(C, q_hat):
    out = {}
    for rep in sorted({r for r, _ in q_hat}):
        r = {}
        for e in list(EPS) + ["all"]:
            qb, qc = [], []
            for key, c in C.items():
                if e != "all" and key[2] != e:
                    continue
                b, cc = _e_q(np.abs(q_hat[(rep, key)] - c["truth_q"]))
                qb.append(b)
                qc.append(cc)
            r[str(e)] = dict(e_q_bound=SA.boot_ci(qb), e_q_cont=SA.boot_ci(qc))
        out[rep] = r
    return out


# ── L3 ─────────────────────────────────────────────────────────────────────────

def static_score(c, rep):
    """Mean over rows of the summed continuum gap widths: zero for reflectionless (sine-Gordon) kinks."""
    return float(np.mean(np.nansum(c[f"{rep}_gaps"].reshape(-1, P.N_GAPS), 1)))


def _qcoords(q):
    q = q.reshape(-1, len(P.Z))
    return np.concatenate([q.real, q.imag], 1)


def drift_scores(Q, keys):
    allc = np.concatenate([_qcoords(Q[k]) for k in keys])
    tot = allc.var(0).sum()
    return {k: float(_qcoords(Q[k]).var(0).sum() / tot) for k in keys}


def _dyn_auc(Q, keys):
    d = drift_scores(Q, keys)
    return SA.auc_ci([d[k] for k in keys if k[2] == 0.0], [d[k] for k in keys if k[2] == 1.0])


def l3_metrics(C, q_hat):
    """Deviation 7: dynamic witnesses are scored on the PAIR family (primary, key "1.0"); the mixed family, whose
    breathers are not isospectral after the chi lift, is reported separately (key "mixed") and never scored. The
    static witness uses the single family as before. Drift scores are normalised within each family set."""
    out = dict(static={}, dynamic_L1={}, dynamic_L2={}, drift_sine_gordon={})
    single = [k for k in C if k[0] == "single"]
    fams = {f: [k for k in C if k[0] == f] for f in ("pair", "mixed")}
    for rep in ("truth",) + L1_REPS:
        s = {k: static_score(C[k], rep) for k in single}
        out["static"][rep] = {"1.0": SA.auc_ci([s[k] for k in single if k[2] == 0.0],
                                               [s[k] for k in single if k[2] == 1.0])}
        Q = {k: C[k][f"{rep}_q"] for k in C}
        out["dynamic_L1"][rep] = {"1.0": _dyn_auc(Q, fams["pair"]), "mixed": _dyn_auc(Q, fams["mixed"])}
    for rep in L2_REPS:
        Q = {k: q_hat[(rep, k)] for k in C}
        out["dynamic_L2"][rep] = {"1.0": _dyn_auc(Q, fams["pair"]), "mixed": _dyn_auc(Q, fams["mixed"])}
    for rep in ("unlifted", "truth"):
        out["drift_sine_gordon"][rep] = {}
        for f, keys in fams.items():
            v = [float(np.abs(C[k][f"{rep}_q"] - C[k][f"{rep}_q"].reshape(-1, len(P.Z))[0]).max())
                 for k in keys if k[2] == 0.0]
            out["drift_sine_gordon"][rep][f] = dict(median_max_abs_drift=SA.boot_ci(v))
    return out


def verdicts(l1, l2, l3):
    v = {}
    a = l1["ariadne"]["all"]
    v["SC4_1a"] = bool(a["count_correct"] >= 0.95 and a["z_rel_err"][0] <= 0.01)
    v["SC4_1b"] = bool(a["gap_rel_err"][0] <= 0.25)
    for reg in ("e_q_bound", "e_q_cont"):
        A, Rw, U = l2["ariadne"]["all"][reg], l2["raw"]["all"][reg], l2["untrained"]["all"][reg]
        v[f"SC4_2_{reg}"] = bool(A[0] <= 2 * Rw[0] and SA._disjoint_below(A, U))
    for name, block in (("SC4_3s", l3["static"]), ("SC4_3d_L1", l3["dynamic_L1"]), ("SC4_3d_L2", l3["dynamic_L2"])):
        v[name] = {rep: bool(r["1.0"][0] >= 0.9 and r["1.0"][1] > 0.5) for rep, r in block.items()}
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--train", default="codebook")
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "analyse.log", "w")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")

    man_ev, man_tr = load_manifest(a.split), load_manifest(a.train)
    t0 = time.perf_counter()
    C = load_curves(man_ev, a.split)
    floor = gap_floor(C)
    log(f"[L1] {len(C)} trajectories, gap floor {floor:.3e}")
    l1 = l1_metrics(C, floor)
    q_hat, info = l2_run(man_tr, man_ev, a.train, a.split, C, a.width, a.epochs, log)
    l2 = l2_metrics(C, q_hat)
    l3 = l3_metrics(C, q_hat)
    res = dict(split=a.split, train=a.train, system="kg", gap_floor=floor,
               z_b=[[z.real, z.imag] for z in P.Z_B], z_c=P.Z_C.real.tolist(), im_min=P.IM_MIN, eta=P.ETA,
               n_gaps=P.N_GAPS, width=a.width, epochs=a.epochs, l2_info=info, L1=l1, L2=l2, L3=l3,
               verdicts=verdicts(l1, l2, l3), seconds=time.perf_counter() - t0)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    log(json.dumps(res["verdicts"], indent=1))


if __name__ == "__main__":
    main()
