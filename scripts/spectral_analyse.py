#!/usr/bin/env python
"""Spectral-curve study (docs/curve_hypothesis.md): SC1-SC3 for a built KdV split, with the L2 compositional probe.

    python scripts/spectral_analyse.py --split pilot --train codebook --out benchmarks/results/spectral/pilot

L1  curves of decoded fields (scripts/spectral_build.py --stage curves) against the 256-point truth.
L2  per representation, a patch-local MLP g: patch features -> interaction-picture residuals R_p(lam) of the 4 rows
    of the patch, trained on the --train split (spectral_build.py --stage l2data); evaluated by composing the 32
    predicted transfer matrices of each row of the evaluated split.
L3  static witness (single-wave windows, L1) and dynamic witness (q-drift, pair + mixed, L1 and L2).
Pre-registered thresholds are applied in `verdicts` and nowhere else.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ariadne_cpu.integrable import probe_store
from ariadne_cpu.integrable import spectral_probe as S

ROOT = Path(".cache/ariadne_cpu/integrability")
CHECKPOINT = "upstream/ariadne/weights/ariadne_final.pt"
L1_REPS = ("sampled", "ariadne", "untrained", "patchvq", "specvq")
L2_REPS = ("raw", "ariadne", "untrained", "patchvq")
NB = len(S.LAM_B)
N_BOOT = 1000


def spec_root(man):
    return Path(".cache/ariadne_cpu/spectral") / man["physics_key"]


def load_manifest(split):
    man = json.loads((ROOT / f"manifest_{split}.json").read_text())
    for v in man["tokenizers"].values():
        v["dir"] = v["dir"].replace("\\", "/")
    return man


def items(man):
    return [(fam, i, float(e)) for fam, n in man["counts"].items() for i in range(n) for e in man["eps"]]


def boot_ci(per_traj, stat=np.median, seed=0):
    x = np.asarray([v for v in per_traj if np.isfinite(v)])
    if len(x) == 0:
        return [float("nan")] * 3
    rng = np.random.default_rng(seed)
    b = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(N_BOOT)]
    return [float(stat(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def auc(neg, pos):
    neg, pos = np.asarray(neg), np.asarray(pos)
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def auc_ci(neg, pos, seed=0):
    rng = np.random.default_rng(seed)
    neg, pos = np.asarray(neg), np.asarray(pos)
    b = [auc(neg[rng.integers(0, len(neg), len(neg))], pos[rng.integers(0, len(pos), len(pos))])
         for _ in range(N_BOOT)]
    return [auc(neg, pos), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


# ── L1 ─────────────────────────────────────────────────────────────────────────

def load_curves(man, split):
    C = {}
    for fam, i, e in items(man):
        with np.load(spec_root(man) / "curves" / split / probe_store.name(fam, i, e)) as z:
            C[(fam, i, e)] = {k: z[k] for k in z.files}
    return C


def gap_floor(C):
    """10 x the median over KdV pair/mixed trajectories of the truth's max row-to-row gap drift."""
    d = []
    for (fam, _, e), c in C.items():
        if e == 0.0 and fam in ("pair", "mixed"):
            g = c["truth_gaps"].reshape(-1, S.N_GAPS)
            d.append(np.nanmax(np.abs(g - g[0])))
    return 10.0 * float(np.median(d))


def l1_metrics(C, floor, eps_list):
    out = {}
    for rep in L1_REPS:
        r = {}
        for e in list(eps_list) + ["all"]:
            cnt, kerr, gerr, qb, qc = [], [], [], [], []
            for (_, _, ee), c in C.items():
                if e != "all" and ee != e:
                    continue
                nt, nr = c["truth_n_bound"].reshape(-1), c[f"{rep}_n_bound"].reshape(-1)
                cnt.append(float((nt == nr).mean()))
                kt, kr = c["truth_kappas"].reshape(-1, S.K_MAX), c[f"{rep}_kappas"].reshape(-1, S.K_MAX)
                ok = nt == nr
                rel = np.abs(kr[ok] - kt[ok]) / kt[ok]
                kerr.append(float(np.nanmedian(rel)) if np.isfinite(rel).any() else np.nan)
                gt, gr = c["truth_gaps"].reshape(-1, S.N_GAPS), c[f"{rep}_gaps"].reshape(-1, S.N_GAPS)
                res = np.isfinite(gt) & (gt > floor)
                ge = np.abs(np.nan_to_num(gr, nan=0.0) - gt)[res] / gt[res]
                gerr.append(float(np.median(ge)) if ge.size else np.nan)
                dq = np.abs(c[f"{rep}_q"] - c["truth_q"]).reshape(-1, len(S.LAM))
                qb.append(float(np.median(np.sqrt((dq[:, :NB] ** 2).mean(1)))))
                qc.append(float(np.median(np.sqrt((dq[:, NB:] ** 2).mean(1)))))
            r[str(e)] = dict(count_correct=float(np.mean(cnt)), kappa_rel_err=boot_ci(kerr),
                             gap_rel_err=boot_ci(gerr), e_q_bound=boot_ci(qb), e_q_cont=boot_ci(qc))
        out[rep] = r
    return out


# ── L2 ─────────────────────────────────────────────────────────────────────────

class Feat:
    def __init__(self):
        from ariadne_cpu.integrable import controls
        from ariadne_cpu.runtime import Tokenizer
        self.codecs = dict(ariadne=Tokenizer.from_checkpoint(CHECKPOINT),
                           untrained=controls.untrained_tokenizer(CHECKPOINT, seed=0))

    def z(self, rep, m, a):
        out = []
        for s in range(0, len(m), 1 << 16):
            out.append(self.codecs[rep].latents(m[s:s + (1 << 16)], a[s:s + (1 << 16)]).numpy())
        return np.concatenate(out).astype(np.float32)

    def from_l2(self, D, rep):
        if rep.endswith("_zpre"):
            return D["zpre"][:, 0 if rep.startswith("ariadne") else 1].astype(np.float32)
        if rep in ("raw", "patchvq"):
            return D[rep].astype(np.float32)
        t = 0 if rep == "ariadne" else 1
        ids = D["ids"][:, t].astype(np.int64)
        return self.z(rep, ids[:, 0], ids[:, 1])


class G(torch.nn.Module):
    def __init__(self, d_in, d_out, width):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(d_in, width), torch.nn.SiLU(), torch.nn.Linear(width, width),
                                       torch.nn.SiLU(), torch.nn.Linear(width, width), torch.nn.SiLU(),
                                       torch.nn.Linear(width, d_out))

    def forward(self, x):
        return self.net(x)


def train_g(X, Y, width, epochs, seed=0, log=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    ysd = float(Y.std()) + 1e-12
    Xt = torch.as_tensor((X - mu) / sd)
    Yt = torch.as_tensor(Y / ysd)
    idx = rng.permutation(len(X))
    nv = len(X) // 10
    va, tr = idx[:nv], idx[nv:]
    model = G(X.shape[1], Y.shape[1], width)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, state = np.inf, None
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr)
        for s in range(0, len(perm), 1024):
            b = perm[s:s + 1024]
            loss = torch.nn.functional.mse_loss(model(Xt[b]), Yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            v = float(torch.nn.functional.mse_loss(model(Xt[va]), Yt[va]))
        if v < best:
            best, state = v, {k: t.clone() for k, t in model.state_dict().items()}
        if log:
            log(f"    epoch {ep + 1}/{epochs} val {v:.5f}")
    model.load_state_dict(state)
    return dict(model=model, mu=mu, sd=sd, ysd=ysd, val_mse=best)


def predict(gd, X):
    with torch.no_grad():
        return gd["model"](torch.as_tensor((X - gd["mu"]) / gd["sd"]).float()).numpy() * gd["ysd"]


def eval_features(man, split, fam, i, e, rep, F, norm, vq):
    """(nw, 8 blocks, 32 patches, d) features of the evaluated windows."""
    from ariadne_cpu.integrable import controls
    f = probe_store.load_field(ROOT, split, fam, i, e)
    nw = f["u"].shape[1] // S.W
    leaves = (np.arange(32)[None, :] * 32 + S.BLOCKS[:, None])           # (8, 32)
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
            y = norm.forward(f["u"][:, k * S.W:(k + 1) * S.W].astype(np.float64))
            P = controls.raw_patches(y) if rep == "raw" else vq.dequantise(*vq.encode(y))
            out.append(P[leaves].astype(np.float32))
    return np.stack(out)


def reps_of(D):
    """L2_REPS, plus Ariadne's and untrained Ariadne's encoder state zpre when the l2 data carry it (LA3)."""
    return L2_REPS + (("ariadne_zpre", "untrained_zpre") if "zpre" in D else ())


def l2_run(man_tr, man_ev, split_tr, split_ev, C, width, epochs, log):
    from ariadne_cpu.integrable import controls
    from ariadne_cpu.normalise import from_dict
    D = dict(np.load(spec_root(man_tr) / "l2" / f"{split_tr}.npz"))
    Y = D["R"].reshape(len(D["R"]), -1).astype(np.float32)
    F = Feat()
    norm = from_dict(man_ev["normalisation"])
    vq = controls.PatchVQ.load(ROOT / f"patchvq_{man_ev['physics_key']}.npz")
    q_hat, info = {}, {}
    for rep in reps_of(D):
        t0 = time.perf_counter()
        X = F.from_l2(D, rep)
        log(f"[L2] {rep}: train {X.shape} -> {Y.shape}")
        gd = train_g(X, Y, width, epochs, log=log)
        info[rep] = dict(val_mse_scaled=gd["val_mse"], n_train=len(X), seconds=None)
        for key in C:
            fam, i, e = key
            Xe = eval_features(man_ev, split_ev, fam, i, e, rep, F, norm, vq)          # (nw, 8, 32, d)
            nw = Xe.shape[0]
            R = predict(gd, Xe.reshape(-1, Xe.shape[-1])).reshape(nw, 8, 32, 4, len(S.LAM), 2, 2)
            R = R.transpose(0, 1, 3, 2, 4, 5, 6)                                         # (nw, 8, 4, 32, ...)
            q_hat[(rep, key)] = S.compose(R.astype(np.float64)).reshape(nw, len(S.ROWS), len(S.LAM))
        info[rep]["seconds"] = time.perf_counter() - t0
        log(f"[L2] {rep}: done {info[rep]['seconds']:.0f}s")
    return q_hat, info


def l2_metrics(C, q_hat, eps_list):
    out = {}
    for rep in sorted({r for r, _ in q_hat}):
        r = {}
        for e in list(eps_list) + ["all"]:
            qb, qc = [], []
            for key, c in C.items():
                if e != "all" and key[2] != e:
                    continue
                dq = np.abs(q_hat[(rep, key)] - c["truth_q"]).reshape(-1, len(S.LAM))
                qb.append(float(np.median(np.sqrt((dq[:, :NB] ** 2).mean(1)))))
                qc.append(float(np.median(np.sqrt((dq[:, NB:] ** 2).mean(1)))))
            r[str(e)] = dict(e_q_bound=boot_ci(qb), e_q_cont=boot_ci(qc))
        out[rep] = r
    return out


# ── option B: spectral codebook ─────────────────────────────────────────────

def _b_one(args):
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from ariadne_cpu.integrable import spectral_codebook as SC
    from ariadne_cpu.normalise import from_dict
    cb_path, man, split, key = args
    cb = SC.SpectralCodebook.load(cb_path)
    norm = from_dict(man["normalisation"])
    fam, i, e = key
    f = probe_store.load_field(ROOT, split, fam, i, e)
    nw = f["u"].shape[1] // S.W
    qs, rows = [], []
    for k in range(nw):
        a1, a2 = cb.encode_window(f["u"][:, k * S.W:(k + 1) * S.W].astype(np.float64))
        qs.append(cb.curve(a1, a2))
        rows.append(norm.inverse(SC.probed_field_rows(cb, a1, a2)))
    c = S.row_curves(np.concatenate(rows))
    return key, np.stack(qs), {k: v.reshape((nw, len(S.ROWS)) + v.shape[1:]) for k, v in c.items()}


def option_b(man_tr, man_ev, split_tr, split_ev, C, procs, log):
    from multiprocessing import Pool

    from ariadne_cpu.integrable import spectral_codebook as SC
    cb_path = spec_root(man_tr) / "spectral_codebook.npz"
    if not cb_path.is_file():
        D = np.load(spec_root(man_tr) / "l2" / f"{split_tr}.npz")
        t0 = time.perf_counter()
        cb = SC.SpectralCodebook.fit(D["R"].astype(np.float64), D["raw"].astype(np.float64))
        cb.save(cb_path)
        log(f"[B] codebook fitted on {len(D['R'])} patches in {time.perf_counter() - t0:.0f}s")
    q_b = {}
    with Pool(procs) as pool:
        for key, q, c in pool.imap_unordered(_b_one, [(str(cb_path), man_ev, split_ev, k) for k in C]):
            q_b[key] = q
            for name, v in c.items():
                C[key][f"specvq_{name}"] = v
    log(f"[B] evaluated {len(q_b)} trajectories")
    return q_b


# ── L3 ─────────────────────────────────────────────────────────────────────────

def static_score(c, rep):
    """Per trajectory: mean over rows of (sum of bound kappas beyond the first) + (sum of the first N_GAPS gaps):
    zero for a reflectionless (KdV) solitary wave."""
    k = c[f"{rep}_kappas"].reshape(-1, S.K_MAX)
    g = c[f"{rep}_gaps"].reshape(-1, S.N_GAPS)
    return float(np.mean(np.nansum(k[:, 1:], 1) + np.nansum(g, 1)))


def _qcoords(q):
    q = q.reshape(-1, len(S.LAM))
    return np.concatenate([q.real, q.imag], 1)


def drift_scores(Q, keys):
    """Q: key -> q (nw, rows, n_lam). Score = sum_i Var_t(c_i) / sum_i Var_total(c_i), total over all keys."""
    allc = np.concatenate([_qcoords(Q[k]) for k in keys])
    tot = allc.var(0).sum()
    return {k: float(_qcoords(Q[k]).var(0).sum() / tot) for k in keys}


def l3_metrics(C, q_hat, eps_list):
    out = dict(static={}, dynamic_L1={}, dynamic_L2={})
    single = [k for k in C if k[0] == "single"]
    dyn = [k for k in C if k[0] in ("pair", "mixed")]
    for rep in ("truth",) + L1_REPS:
        s = {k: static_score(C[k], rep) for k in single}
        out["static"][rep] = {str(e): auc_ci([s[k] for k in single if k[2] == 0.0],
                                             [s[k] for k in single if k[2] == e]) for e in eps_list if e > 0}
        r = {}
        for e in eps_list:
            if e == 0:
                continue
            keys = [k for k in dyn if k[2] in (0.0, e)]
            d = drift_scores({k: C[k][f"{rep}_q"] for k in keys}, keys)
            r[str(e)] = auc_ci([d[k] for k in keys if k[2] == 0.0], [d[k] for k in keys if k[2] == e])
        out["dynamic_L1"][rep] = r
    for rep in L2_REPS + ("specvq",):
        r = {}
        for e in eps_list:
            if e == 0:
                continue
            keys = [k for k in dyn if k[2] in (0.0, e)]
            d = drift_scores({k: q_hat[(rep, k)] for k in keys}, keys)
            r[str(e)] = auc_ci([d[k] for k in keys if k[2] == 0.0], [d[k] for k in keys if k[2] == e])
        out["dynamic_L2"][rep] = r
    return out


# ── pre-registered verdicts ──────────────────────────────────────────────────

def _disjoint_below(a, b):
    return a[2] < b[1]


def verdicts(l1, l2, l3, eps_list):
    v = {}
    a = l1["ariadne"]["all"]
    v["SC1a"] = bool(a["count_correct"] >= 0.95 and a["kappa_rel_err"][0] <= 0.01)
    v["SC1b"] = bool(a["gap_rel_err"][0] <= 0.25)
    b = l1["specvq"]["all"]
    B = l2["specvq"]["all"]
    v["B"] = dict(SC1a=bool(b["count_correct"] >= 0.95 and b["kappa_rel_err"][0] <= 0.01),
                  SC1b=bool(b["gap_rel_err"][0] <= 0.25),
                  **{f"SC2_{reg}": bool(B[reg][0] <= 2 * l2["raw"]["all"][reg][0])
                     for reg in ("e_q_bound", "e_q_cont")})
    for reg in ("e_q_bound", "e_q_cont"):
        A, Rw, U = l2["ariadne"]["all"][reg], l2["raw"]["all"][reg], l2["untrained"]["all"][reg]
        v[f"SC2_{reg}"] = bool(A[0] <= 2 * Rw[0] and _disjoint_below(A, U))
    big = [e for e in eps_list if e >= 0.2]
    for name, block in (("SC3s", l3["static"]), ("SC3d_L1", l3["dynamic_L1"]), ("SC3d_L2", l3["dynamic_L2"])):
        v[name] = {rep: {str(e): bool(r[str(e)][0] >= 0.9 and r[str(e)][1] > 0.5) for e in big}
                   for rep, r in block.items()}
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--train", default="codebook")
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--procs", type=int, default=10)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "analyse.log", "w")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")

    man_ev, man_tr = load_manifest(a.split), load_manifest(a.train)
    eps_list = [float(e) for e in man_ev["eps"]]
    t0 = time.perf_counter()
    C = load_curves(man_ev, a.split)
    q_b = option_b(man_tr, man_ev, a.train, a.split, C, a.procs, log)
    floor = gap_floor(C)
    log(f"[L1] {len(C)} trajectories, gap floor {floor:.3e}")
    l1 = l1_metrics(C, floor, eps_list)
    q_hat, info = l2_run(man_tr, man_ev, a.train, a.split, C, a.width, a.epochs, log)
    q_hat.update({("specvq", k): v for k, v in q_b.items()})
    l2 = l2_metrics(C, q_hat, eps_list)
    l3 = l3_metrics(C, q_hat, eps_list)
    res = dict(split=a.split, train=a.train, gap_floor=floor, lam_b=S.LAM_B.tolist(), lam_c=S.LAM_C.tolist(),
               delta_b=S.DELTA_B, n_gaps=S.N_GAPS, width=a.width, epochs=a.epochs, l2_info=info,
               L1=l1, L2=l2, L3=l3, verdicts=verdicts(l1, l2, l3, eps_list), seconds=time.perf_counter() - t0)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / "l2_q.npz", **{f"{r}|{k[0]}|{k[1]}|{k[2]}": v.astype(np.complex64)
                                             for (r, k), v in q_hat.items()})
    log(json.dumps(res["verdicts"], indent=1))


if __name__ == "__main__":
    main()
