"""Physical systems for the integrability probes, behind one small interface used by the build / analysis scripts.

  kdv  KdV (eps = 0, integrable) vs the KdV-BBM controls (eps > 0)       -> probe_data
  kg   sine-Gordon (eps = 0, integrable) vs phi^4 (eps = 1)             -> kg_data
Each system provides: the eps grid and labels, families, a physics key for the cache, field building (observable,
ideal-elastic twins), the tokenizer normalisation, the H1 soliton paths, collision counts, H3 targets and the
oracle (physical-density) features whose conserved span is known in closed form.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from ariadne_cpu.integrable import kg_data as kd
from ariadne_cpu.integrable import probe_data as pd
from ariadne_cpu.physics import klein_gordon as kg

W, DT_ROW, L = pd.W, pd.DT_ROW, pd.L


def _patch_paths(x0s, speeds, tp):
    return [(x0 + v * tp + L / 2) % L - L / 2 for x0, v in zip(x0s, speeds, strict=True)]


class KdV:
    name = "kdv"
    eps = pd.EPS
    families = pd.FAMILIES
    integrable_eps = 0.0
    # oracle: 4 conserved directions at eps = 0 (T1..T4), 3 for eps > 0 (M, P, H): the first non-shared one is #4
    key_direction = 3
    h3_targets_names = ("T1", "T2", "T3", "T4", "lax_N", "lax_kmax", "lax_ksum")
    sample_eff_targets = ("T3", "T4", "lax_kmax")
    target_name = "kappa"

    @staticmethod
    def label(e):
        return f"eps = {e:g}"

    @staticmethod
    def physics_key():
        rec = dict(L=pd.L, N=pd.N_GRID, N_fine=pd.N_FINE, dt_row=pd.DT_ROW, dt_solver=pd.DT_SOLVER, W=pd.W,
                   d_sep=pd.D_SEP, d0=pd.PAIR_D0, families=pd.FAMILIES, v=1)
        return hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()[:12]

    @staticmethod
    def field_dir_prefix():
        return "fields_"

    @staticmethod
    def build_arrays(split, family, index, eps):
        tr = pd.trajectory(family, eps, split, index)
        n = tr.n_windows
        cf = np.zeros((n, pd.N_GRID, pd.W), np.float32)
        valid = np.zeros(n, bool)
        infos = []
        for k in range(n):
            info = {}
            if family == "pair":
                V, info = pd.counterfactual(tr, k)
                if V is not None:
                    cf[k], valid[k] = V, True
            infos.append(info)
        return dict(u=tr.u.astype(np.float32), params=tr.params, cf=cf, cf_valid=valid, cf_info=infos)

    @staticmethod
    def normalisation():
        from ariadne_cpu.integrable.token_data import calibration_normalisation
        return calibration_normalisation()

    @staticmethod
    def h1(params, eps, tp):
        kap = params["kappas"][0]
        w = 1.0 / float(pd.kb.beta(kap, eps))
        return kap, [(p, w) for p in _patch_paths(params["x0s"], [float(pd.kb.speed(kap))], tp)]

    @staticmethod
    def n_collisions(f, k, eps):
        k1, k2 = f["params"]["kappas"]
        dc = 4 * (k1 * k1 - k2 * k2)
        t0 = k * W * DT_ROW
        return int(sum(pd.PAIR_D0 / dc + j * L / dc < t0 for j in range(10)))

    @staticmethod
    def h3_targets(f, k, eps):
        U = f["u"][:, k * W:(k + 1) * W].astype(np.float64)
        T = pd.kdv_densities(U.T).mean(0)
        kap = pd.lax_kappas(U[:, W // 2])
        kap = kap[kap > 0.25]
        return np.r_[T, len(kap), kap.max() if len(kap) else 0.0, kap.sum()]

    @staticmethod
    def oracle(f, k, eps):
        from ariadne_cpu.physics import kdv
        U = f["u"][:, k * W:(k + 1) * W].astype(np.float64).T
        ux, uxx = kdv.derivative(U, L, 1), kdv.derivative(U, L, 2)
        dens = [U, U ** 2, U ** 3, ux ** 2, U ** 4, U * ux ** 2, uxx ** 2]
        dx = L / U.shape[1]
        return np.array([d.sum(1).mean() * dx for d in dens])


class KG:
    name = "kg"
    eps = kd.EPS
    families = kd.FAMILIES
    integrable_eps = 0.0
    # oracle: sine-Gordon conserves E, P, Q3+, Q3- (4 in the span), phi^4 only E, P: the first non-shared one is #3
    key_direction = 2
    h3_targets_names = ("E", "P", "Q3p", "Q3m", "n_kinks")
    sample_eff_targets = ("E", "Q3p", "n_kinks")
    target_name = "v"

    @staticmethod
    def label(e):
        return kd.LABELS[float(e)]

    @staticmethod
    def physics_key():
        rec = dict(L=kd.L, N=kd.N_GRID, N_fine=kd.N_FINE, dt_row=kd.DT_ROW, dt_solver=kd.DT_SOLVER, W=kd.W,
                   d_sep=kd.D_SEP, families=kd.FAMILIES, observable="chi=-cos(phi/2)|phi", v=1)
        return "kg" + hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()[:10]

    @staticmethod
    def field_dir_prefix():
        return "fields_"

    @staticmethod
    def build_arrays(split, family, index, eps):
        F = kd.solve_fields(family, eps, split, index)
        n = F["chi"].shape[1] // W
        cf = np.zeros((n, kd.N_GRID, W), np.float32)
        valid = np.zeros(n, bool)
        infos = []
        for k in range(n):
            info = {}
            if family == "pair":
                V, info = kd.counterfactual(F["chi"], k)
                if V is not None:
                    cf[k], valid[k] = V, True
            infos.append(info)
        return dict(u=F["chi"].astype(np.float32), phi=F["phi"].astype(np.float32),
                    phit=F["phit"].astype(np.float32), params=F["params"], cf=cf, cf_valid=valid, cf_info=infos)

    @staticmethod
    def normalisation():
        from ariadne_cpu.normalise import Affine
        ws = []
        for fam in ("pair", "mixed"):
            for e in kd.EPS:
                for i in range(3):
                    chi = kd.solve_fields(fam, e, "calibration", i)["chi"]
                    ws += [chi[:, k * W:(k + 1) * W] for k in range(chi.shape[1] // W)]
        return Affine.fit(ws)

    @staticmethod
    def h1(params, eps, tp):
        v = params["velocities"][0]
        w = 1.0 / kg.gamma(v)
        return v, [(p, w) for p in _patch_paths(params["positions"], params["velocities"], tp)]

    @staticmethod
    def n_collisions(f, k, eps):
        return kd.n_collisions_before(f["u"].astype(np.float64), k * W)

    @staticmethod
    def _theory(eps):
        return kg.THEORIES[kd.THEORY_OF[float(eps)]]

    @classmethod
    def h3_targets(cls, f, k, eps):
        sl = slice(k * W, (k + 1) * W)
        phi, phit = f["phi"][:, sl].astype(np.float64).T, f["phit"][:, sl].astype(np.float64).T
        C = kg.charges(cls._theory(eps), phi, phit, L).mean(0)
        n = len(kd.crossings(f["u"][:, k * W + W // 2].astype(np.float64)))
        return np.r_[C, n]

    @classmethod
    def oracle(cls, f, k, eps):
        sl = slice(k * W, (k + 1) * W)
        phi, phit = f["phi"][:, sl].astype(np.float64).T, f["phit"][:, sl].astype(np.float64).T
        return kg.densities(cls._theory(eps), phi, phit, L).mean(0)


SYSTEMS = {"kdv": KdV, "kg": KG}
