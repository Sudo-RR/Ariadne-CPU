"""Option B of docs/curve_hypothesis.md: a 23-bit *spectral* patch tokenizer (no neural training).

Each 4x4 patch p of a KdV window is described by the interaction-picture residuals R_p(lam) = F^-1 T_p - I of its
transfer matrices across the patch, for its 4 time rows and lam in spectral_probe.LAM (4 x 64 x 4 = 1,024 numbers,
standardised per coordinate). Two-stage residual k-means: 8,192 centroids (13 bits), then 1,024 centroids on the
residual (10 bits) - Ariadne's budget. Decoding:
  curve: the code's R (stage-1 centroid + stage-2 centroid, de-standardised) -> T_p = F (I + R_p), composed exactly
         by spectral_probe.compose (no learned global step);
  field: the mean normalised 4x4 patch of the training patches of the stage-1 code, plus the mean of their residual
         patches per stage-2 code.
The encoder computes R_p from the 128-point samples of the window by Fourier interpolation along each row (as for
the "sampled truth"); it uses the whole row to interpolate between samples, and is otherwise patch-local.
"""
from __future__ import annotations

import numpy as np

from ariadne_cpu.integrable import spectral_probe as S

N1, N2 = 8192, 1024


def window_residuals(u_window):
    """Physical (128 x, 128 t) window -> R (8 blocks, 32 patches, 4 rows, n_lam, 2, 2) on the probed rows."""
    R = S.patch_residuals(np.asarray(u_window, np.float64).T[S.ROWS])        # (32 rows, 32 patches, n_lam, 2, 2)
    return R.reshape(8, 4, 32, len(S.LAM), 2, 2).transpose(0, 2, 1, 3, 4, 5)


class SpectralCodebook:
    def __init__(self, mu, sd, c1, c2, f1, f2):
        self.mu, self.sd = mu, sd
        self.c1, self.c2, self.f1, self.f2 = c1, c2, f1, f2
        self._n1 = (c1 ** 2).sum(1)
        self._n2 = (c2 ** 2).sum(1)

    @classmethod
    def fit(cls, R, patches, seed=0, n1=N1, n2=N2):
        """R (n, 4, n_lam, 2, 2) training residuals; patches (n, 16) the matching normalised raw patches."""
        from sklearn.cluster import MiniBatchKMeans
        X = R.reshape(len(R), -1).astype(np.float64)
        mu, sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - mu) / sd
        k1 = MiniBatchKMeans(n1, random_state=seed, batch_size=8192, n_init=1, max_iter=100).fit(Z)
        a1 = k1.predict(Z)
        res = Z - k1.cluster_centers_[a1]
        k2 = MiniBatchKMeans(n2, random_state=seed, batch_size=8192, n_init=1, max_iter=100).fit(res)
        a2 = k2.predict(res)
        P = np.asarray(patches, np.float64)
        f1 = np.zeros((n1, 16))
        cnt = np.bincount(a1, minlength=n1)
        np.add.at(f1, a1, P)
        f1 /= np.maximum(cnt, 1)[:, None]
        f2 = np.zeros((n2, 16))
        cnt2 = np.bincount(a2, minlength=n2)
        np.add.at(f2, a2, P - f1[a1])
        f2 /= np.maximum(cnt2, 1)[:, None]
        return cls(mu, sd, k1.cluster_centers_, k2.cluster_centers_, f1, f2)

    def encode_R(self, R):
        Z = (R.reshape(len(R), -1) - self.mu) / self.sd
        a1 = (self._n1[None] - 2 * Z @ self.c1.T).argmin(1)
        res = Z - self.c1[a1]
        a2 = (self._n2[None] - 2 * res @ self.c2.T).argmin(1)
        return a1, a2

    def decode_R(self, a1, a2):
        Z = self.c1[a1] + self.c2[a2]
        return (Z * self.sd + self.mu).reshape((len(a1), 4, len(S.LAM), 2, 2))

    def encode_window(self, u_window):
        """-> (a1, a2) of shape (8, 32) for the probed blocks."""
        R = window_residuals(u_window)
        a1, a2 = self.encode_R(R.reshape(-1, 4, len(S.LAM), 2, 2))
        return a1.reshape(8, 32), a2.reshape(8, 32)

    def curve(self, a1, a2):
        """Exact composition: q (32 rows, n_lam) for the probed rows."""
        R = self.decode_R(a1.reshape(-1), a2.reshape(-1)).reshape(8, 32, 4, len(S.LAM), 2, 2)
        return S.compose(R.transpose(0, 2, 1, 3, 4, 5)).reshape(len(S.ROWS), len(S.LAM))

    def field_patches(self, a1, a2):
        return self.f1[a1] + self.f2[a2]

    def save(self, path):
        np.savez(path, mu=self.mu, sd=self.sd, c1=self.c1, c2=self.c2, f1=self.f1, f2=self.f2)

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            return cls(*(z[k] for k in ("mu", "sd", "c1", "c2", "f1", "f2")))


def probed_field_rows(cb, a1, a2):
    """Decoded field on the probed rows only: (32 rows, 128 x), normalised units. Patch slots follow
    controls.raw_patches (slot = ki * 4 + kj, ki along x, kj along t)."""
    P = cb.field_patches(a1.reshape(-1), a2.reshape(-1)).reshape(8, 32, 4, 4)     # (block, bi, ki=x, kj=t)
    rows = P.transpose(0, 3, 1, 2).reshape(8 * 4, 32 * 4)                          # (block*kj, bi*ki)
    return rows

