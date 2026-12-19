"""Physics-agnostic control representations for the integrability probes.

PatchVQ ("dumb" 23-bit tokenizer): every 4x4 patch y_p of the normalised field (Ariadne's own patch grid and leaf
order) -> amplitude code = mean of y_p quantised uniformly to 1,024 levels on [lo, hi] (10 bits), shape code = nearest
of 8,192 k-means centroids of the zero-mean patch y_p - mean(y_p) (13 bits). Same vocabulary sizes as Ariadne's
(8,192 morphology x 1,024 amplitude), no context, no learning beyond k-means on the probe distribution itself (an
in-distribution advantage Ariadne does not have). Dequantised patch = centroid + level value (16 numbers).

untrained_tokenizer: Ariadne's architecture with random weights (seeded), wrapped in the same runtime: isolates what the
architecture alone (graph context, quantisers) does without training.

raw_patches: the 16 normalised values of each patch, continuous (no quantisation).
"""
from __future__ import annotations

import hashlib

import numpy as np

N_SHAPE, N_AMP = 8192, 1024


def raw_patches(y) -> np.ndarray:
    """(128, 128) -> (1024, 16), leaf order b = bi * 32 + bj, slot ki * 4 + kj (as Ariadne's carve)."""
    y = np.asarray(y, np.float64)
    return y.reshape(32, 4, 32, 4).transpose(0, 2, 1, 3).reshape(1024, 16)


class PatchVQ:
    def __init__(self, centroids, lo, hi):
        self.centroids = np.asarray(centroids, np.float64)
        self.lo, self.hi = float(lo), float(hi)
        self._c2 = (self.centroids ** 2).sum(1)

    @classmethod
    def fit(cls, fields, n_shape=N_SHAPE, seed=0, max_patches=400_000):
        """k-means (scikit-learn MiniBatchKMeans) on zero-mean patches of normalised fields; amplitude range from
        the patch means (padded by 1 %)."""
        from sklearn.cluster import MiniBatchKMeans
        P = np.concatenate([raw_patches(f) for f in fields])
        rng = np.random.default_rng(seed)
        if len(P) > max_patches:
            P = P[rng.choice(len(P), max_patches, replace=False)]
        m = P.mean(1)
        km = MiniBatchKMeans(n_clusters=n_shape, random_state=seed, batch_size=8192, n_init=1, max_iter=60)
        km.fit(P - m[:, None])
        pad = 0.01 * (m.max() - m.min())
        return cls(km.cluster_centers_, m.min() - pad, m.max() + pad)

    def encode(self, y):
        P = raw_patches(y)
        m = P.mean(1)
        S = P - m[:, None]
        d = self._c2[None, :] - 2.0 * S @ self.centroids.T
        shape = d.argmin(1)
        amp = np.clip(np.rint((m - self.lo) / (self.hi - self.lo) * (N_AMP - 1)), 0, N_AMP - 1).astype(np.int64)
        return shape.astype(np.int64), amp

    def dequantise(self, shape, amp):
        level = self.lo + np.asarray(amp, np.float64) / (N_AMP - 1) * (self.hi - self.lo)
        return self.centroids[np.asarray(shape)] + level[:, None]

    def save(self, path):
        np.savez(path, centroids=self.centroids, lo=self.lo, hi=self.hi)

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            return cls(z["centroids"], float(z["lo"]), float(z["hi"]))


def untrained_tokenizer(checkpoint_path, seed=0, threads=None):
    """Ariadne's architecture and config, freshly initialised with torch.manual_seed(seed), phase B, in the runtime's
    Tokenizer (same encode / latents code paths as the official model)."""
    import torch

    from ariadne_cpu._upstream.joint.model import JointTokenizer
    from ariadne_cpu.runtime import Tokenizer, load_checkpoint
    ck = load_checkpoint(checkpoint_path)
    torch.manual_seed(seed)
    m = JointTokenizer.from_config(ck["config"]["model"])
    m.phase = "B"
    m.freeze_local_decoder()
    m = m.to("cpu").eval()
    m.requires_grad_(False)
    if threads:
        torch.set_num_threads(int(threads))
    tag = hashlib.sha256(f"untrained-ariadne-seed{seed}".encode()).hexdigest()
    return Tokenizer(m, tag, threads, "fp32")
