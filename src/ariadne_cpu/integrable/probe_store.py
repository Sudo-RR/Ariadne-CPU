"""On-disk cache of probe trajectories (physics) and their tokens (per tokenizer), keyed by content-defining settings.

fields/<split>/<family>_<index>_eps<eps>.npz      u (128, rows) float32, params (json), counterfactual windows
                                                    cf (n_w, 128, 128) float32 (zeros where invalid), cf_valid (n_w,),
                                                    cf_info (json list)
tokens/<tokenizer>/<split>/<same name>.npz         morph, amp (n_w, 1024) int16; cf_morph, cf_amp (n_w, 1024) int16
                                                    (zeros where the counterfactual is invalid)
The directory names carry a hash of the physics settings (and of the tokenizer + normalisation for tokens), so a
change of settings never reuses stale data.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ariadne_cpu.integrable import probe_data as pd

PHYSICS_VERSION = 1


def physics_key() -> str:
    rec = dict(L=pd.L, N=pd.N_GRID, N_fine=pd.N_FINE, dt_row=pd.DT_ROW, dt_solver=pd.DT_SOLVER, W=pd.W,
               d_sep=pd.D_SEP, d0=pd.PAIR_D0, families=pd.FAMILIES, v=PHYSICS_VERSION)
    return hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()[:12]


def name(family, index, eps) -> str:
    return f"{family}_{index:04d}_eps{eps:.2f}.npz"


def field_path(root, split, family, index, eps) -> Path:
    return Path(root) / f"fields_{physics_key()}" / split / name(family, index, eps)


def token_dir(root, tokenizer_tag, norm) -> Path:
    k = hashlib.sha256(json.dumps(dict(t=tokenizer_tag, n=norm.to_dict(), p=physics_key()),
                                  sort_keys=True).encode()).hexdigest()[:12]
    return Path(root) / f"tokens_{k}"


def _atomic_savez(p: Path, **arrays):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(p)


def build_field(root, split, family, index, eps) -> Path:
    p = field_path(root, split, family, index, eps)
    if p.is_file():
        return p
    tr = pd.trajectory(family, eps, split, index)
    n = tr.n_windows
    cf = np.zeros((n, pd.N_GRID, pd.W), np.float32)
    valid = np.zeros(n, bool)
    infos = []
    for k in range(n):
        if family == "pair":
            V, info = pd.counterfactual(tr, k)
            if V is not None:
                cf[k], valid[k] = V, True
        else:
            info = {}
        infos.append(info)
    _atomic_savez(p, u=tr.u.astype(np.float32), params=np.array(json.dumps(tr.params)), cf=cf, cf_valid=valid,
                  cf_info=np.array(json.dumps(infos)))
    return p


def load_field(root, split, family, index, eps) -> dict:
    with np.load(field_path(root, split, family, index, eps), allow_pickle=False) as z:
        return dict(u=z["u"], params=json.loads(str(z["params"])), cf=z["cf"], cf_valid=z["cf_valid"],
                    cf_info=json.loads(str(z["cf_info"])), family=family, index=index, eps=eps, split=split)


def build_tokens(root, tokdir, codec, norm, split, family, index, eps) -> Path:
    p = Path(tokdir) / split / name(family, index, eps)
    if p.is_file():
        return p
    f = load_field(root, split, family, index, eps)
    n = f["u"].shape[1] // pd.W
    out = {k: np.zeros((n, 1024), np.int16) for k in ("morph", "amp", "cf_morph", "cf_amp")}
    for k in range(n):
        e = codec.encode(np.ascontiguousarray(f["u"][:, k * pd.W:(k + 1) * pd.W]), normalisation=norm, axes=("x", "t"))
        out["morph"][k], out["amp"][k] = e.morph, e.amp
        if f["cf_valid"][k]:
            e = codec.encode(np.ascontiguousarray(f["cf"][k]), normalisation=norm, axes=("x", "t"))
            out["cf_morph"][k], out["cf_amp"][k] = e.morph, e.amp
    _atomic_savez(p, **out)
    return p


def load_tokens(tokdir, split, family, index, eps) -> dict:
    with np.load(Path(tokdir) / split / name(family, index, eps)) as z:
        return {k: z[k].astype(np.int64) for k in z.files}
