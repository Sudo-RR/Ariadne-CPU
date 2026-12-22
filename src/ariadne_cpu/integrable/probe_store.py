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

W = 128                      # rows (time samples) per window


def _system(system):
    from ariadne_cpu.integrable.systems import SYSTEMS
    return SYSTEMS[system or "kdv"]


def physics_key(system=None) -> str:
    """Cache key of the physics settings of a system (KdV by default; unchanged from the first KdV runs)."""
    return _system(system).physics_key()


def name(family, index, eps) -> str:
    return f"{family}_{index:04d}_eps{eps:.2f}.npz"


def field_path(root, split, family, index, eps, system=None) -> Path:
    return Path(root) / f"fields_{physics_key(system)}" / split / name(family, index, eps)


def _key_norm(norm) -> dict:
    """Normalisation as a cache key: floats to 10 significant digits. The calibration fit is recomputed in every
    process and differs in the last bits between machines (different FFT/BLAS paths), which must not change the
    directory name: sharded CI jobs on different runners have to agree on it."""
    return {k: (float(f"{v:.10g}") if isinstance(v, float) else v) for k, v in norm.to_dict().items()}


def token_dir(root, tokenizer_tag, norm, system=None) -> Path:
    k = hashlib.sha256(json.dumps(dict(t=tokenizer_tag, n=_key_norm(norm), p=physics_key(system)),
                                  sort_keys=True).encode()).hexdigest()[:12]
    return Path(root) / f"tokens_{k}"


def _atomic_savez(p: Path, **arrays):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(p)


def build_field(root, split, family, index, eps, system=None) -> Path:
    p = field_path(root, split, family, index, eps, system)
    if p.is_file():
        return p
    A = _system(system).build_arrays(split, family, index, eps)
    A["params"] = np.array(json.dumps(A["params"]))
    A["cf_info"] = np.array(json.dumps(A["cf_info"]))
    _atomic_savez(p, **A)
    return p


def fine_path(root, split, family, index, eps, system) -> Path:
    return Path(root) / f"fine_{physics_key(system)}" / split / name(family, index, eps)


def build_fine(root, split, family, index, eps, system) -> Path:
    """Sidecar of solver-grid diagnostics (systems that provide fine_diagnostics, i.e. kg)."""
    from ariadne_cpu.integrable import kg_data
    p = fine_path(root, split, family, index, eps, system)
    if not p.is_file():
        _atomic_savez(p, **kg_data.fine_diagnostics(family, eps, split, index))
    return p


def load_field(root, split, family, index, eps, system=None) -> dict:
    with np.load(field_path(root, split, family, index, eps, system), allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    fp = fine_path(root, split, family, index, eps, system)
    if system and fp.is_file():
        with np.load(fp) as z:
            out.update(fine_oracle=z["oracle"], fine_charges=z["charges"])
    out["params"] = json.loads(str(out["params"]))
    out["cf_info"] = json.loads(str(out["cf_info"]))
    out.update(family=family, index=index, eps=eps, split=split)
    return out


def latent_path(tokdir, split, family, index, eps) -> Path:
    return Path(tokdir) / "latents" / split / name(family, index, eps)


def build_tokens(root, tokdir, codec, norm, split, family, index, eps, system=None, latents=None,
                 transpose=False) -> Path:
    """latents: None, 'mean' or 'full' -- also store the encoder states of the same model call (latent_path):
    zpre (n, 1024, 9) float32 and fc_mean (n, 130) float32, plus fc (n, 1024, 130) float16 for 'full'.
    transpose: encode every window with t on axis 0 (docs/orientation_hypothesis.md); use a separate tokdir."""
    tr = (lambda a: np.ascontiguousarray(a.T)) if transpose else np.ascontiguousarray
    p = Path(tokdir) / split / name(family, index, eps)
    lp = latent_path(tokdir, split, family, index, eps)
    if p.is_file() and (latents is None or lp.is_file()):
        return p
    f = load_field(root, split, family, index, eps, system)
    n = f["u"].shape[1] // W
    out = {k: np.zeros((n, 1024), np.int16) for k in ("morph", "amp", "cf_morph", "cf_amp")}
    lat = {}
    for k in range(n):
        w = tr(f["u"][:, k * W:(k + 1) * W])
        if latents:
            st = codec.encode_states(w, normalisation=norm)
            out["morph"][k], out["amp"][k] = st["morph"], st["amp"]
            lat.setdefault("zpre", []).append(st["zpre"])
            lat.setdefault("fc_mean", []).append(st["fc"].mean(0))
            if latents == "full":
                lat.setdefault("fc", []).append(st["fc"].astype(np.float16))
        else:
            e = codec.encode(w, normalisation=norm, axes=("x", "t"))
            out["morph"][k], out["amp"][k] = e.morph, e.amp
        if f["cf_valid"][k]:
            e = codec.encode(tr(f["cf"][k]), normalisation=norm, axes=("x", "t"))
            out["cf_morph"][k], out["cf_amp"][k] = e.morph, e.amp
    _atomic_savez(p, **out)
    if latents:
        _atomic_savez(lp, **{k: np.stack(v) for k, v in lat.items()})
    return p


def load_latents(tokdir, split, family, index, eps) -> dict:
    with np.load(latent_path(tokdir, split, family, index, eps)) as z:
        return {k: z[k].astype(np.float32) for k in z.files}


def load_tokens(tokdir, split, family, index, eps) -> dict:
    with np.load(Path(tokdir) / split / name(family, index, eps)) as z:
        return {k: z[k].astype(np.int64) for k in z.files}
