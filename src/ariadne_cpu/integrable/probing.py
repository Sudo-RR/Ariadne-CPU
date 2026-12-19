"""Generic statistics for probing representations (independent of Ariadne and of the physics).

lookup_regression     piecewise-constant probe y ~ g(key): mean target per discrete key (a token id), fitted on the
                      training set; unseen keys get the training mean
knn_regression        k-nearest-neighbour regression on standardised continuous vectors
r2                    coefficient of determination 1 - SS_res / SS_tot (on the evaluation set's own mean)
jaccard               |A & B| / |A | B| of two code sets
auc                   P(X_pos > X_neg) + P(=)/2 (Mann-Whitney), the area under the ROC curve of a scalar score
pooled                window feature = mean over patches of [v, upper-triangular v v^T] (an additive functional of
                      the per-patch vectors with a quadratic local density)
ridge_fit             ridge regression with the penalty chosen on a held-out part of the training trajectories
conservation_spectrum generalised eigenproblem  S_w v = lambda S_t v  of within-trajectory vs total covariance of
                      window features: lambda ~ 0 marks a (near-)conserved linear functional of the features, lambda ~ 1
                      a functional that varies within trajectories as much as across them
"""
from __future__ import annotations

import numpy as np


def lookup_regression(keys_tr, y_tr, keys_te):
    keys_tr = np.asarray(keys_tr)
    y_tr = np.asarray(y_tr, np.float64)
    uniq, inv = np.unique(keys_tr, return_inverse=True, axis=0 if keys_tr.ndim > 1 else None)
    inv = inv.reshape(-1)
    means = np.bincount(inv, weights=y_tr, minlength=len(uniq)) / np.bincount(inv, minlength=len(uniq))
    table = {tuple(np.atleast_1d(u)): m for u, m in zip(uniq, means, strict=True)}
    default = float(y_tr.mean())
    keys_te = np.asarray(keys_te)
    pred = np.array([table.get(tuple(np.atleast_1d(k)), default) for k in keys_te])
    seen = np.array([tuple(np.atleast_1d(k)) in table for k in keys_te])
    return pred, float(seen.mean()) if len(seen) else float("nan")


def knn_regression(X_tr, y_tr, X_te, k=10):
    from sklearn.neighbors import KNeighborsRegressor
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-12
    m = KNeighborsRegressor(n_neighbors=min(k, len(X_tr))).fit((X_tr - mu) / sd, y_tr)
    return m.predict((X_te - mu) / sd)


def r2(y, yhat):
    y, yhat = np.asarray(y, np.float64), np.asarray(yhat, np.float64)
    ss = ((y - y.mean()) ** 2).sum()
    return float(1.0 - ((y - yhat) ** 2).sum() / ss) if ss > 0 else float("nan")


def jaccard(a, b):
    a, b = set(np.asarray(a).tolist()), set(np.asarray(b).tolist())
    return len(a & b) / len(a | b) if a | b else float("nan")


def auc(neg, pos):
    neg, pos = np.asarray(neg, np.float64), np.asarray(pos, np.float64)
    if not len(neg) or not len(pos):
        return float("nan")
    allv = np.concatenate([neg, pos])
    from scipy.stats import rankdata
    r = rankdata(allv)
    rp = r[len(neg):].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def pooled(V, quadratic=True):
    """V (n_patches, d) -> mean over patches of [v, v_i v_j (i <= j)]."""
    V = np.asarray(V, np.float64)
    f = [V.mean(0)]
    if quadratic:
        iu = np.triu_indices(V.shape[1])
        f.append((V[:, :, None] * V[:, None, :])[:, iu[0], iu[1]].mean(0))
    return np.concatenate(f)


def ridge_fit(X, y, groups, alphas=(1e-6, 1e-4, 1e-2, 1, 1e2), seed=0):
    """Ridge on standardised X; alpha chosen on a held-out 25 % of the training groups (trajectories), then refit on
    all. Returns a predict(X) callable. Works for dense and scipy-sparse X (sparse: scaled, not centred)."""
    import scipy.sparse as sp
    from sklearn.linear_model import Ridge
    groups = np.asarray(groups)
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    val = np.isin(groups, rng.choice(ug, max(1, len(ug) // 4), replace=False))
    if sp.issparse(X):
        sd = np.sqrt(np.asarray(X.multiply(X).mean(0)).ravel()) + 1e-12
        mu = np.zeros(X.shape[1])

        def tf(A):
            return A.multiply(1.0 / sd).tocsr()
    else:
        mu, sd = X.mean(0), X.std(0) + 1e-12

        def tf(A):
            return (A - mu) / sd
    Xs = tf(X)
    best, best_err = alphas[0], np.inf
    for a in alphas:
        m = Ridge(alpha=a).fit(Xs[~val], y[~val])
        err = float(((m.predict(Xs[val]) - y[val]) ** 2).mean())
        if err < best_err:
            best, best_err = a, err
    m = Ridge(alpha=best).fit(Xs, y)
    return lambda A: m.predict(tf(A)), best


def _covs(F, groups):
    F = np.asarray(F, np.float64)
    groups = np.asarray(groups)
    Fc = F - F.mean(0)
    St = Fc.T @ Fc / len(F)
    R = np.empty_like(F)
    for g in np.unique(groups):
        s = groups == g
        R[s] = F[s] - F[s].mean(0)
    Sw = R.T @ R / len(F)
    return Sw, St


def conservation_spectrum(F_tr, g_tr, F_te=None, g_te=None, d=None, ridge=1e-9):
    """Directions v solving S_w v = lambda S_t v on the training windows (after PCA to d whitened components).
    Returns dict(lam_train ascending, lam_test (same directions on the test windows, if given), directions in the
    original feature space (columns), d)."""
    F_tr = np.asarray(F_tr, np.float64)
    mu = F_tr.mean(0)
    sd = F_tr.std(0)
    keep = sd > 1e-12 * max(1.0, float(np.abs(F_tr).max()))
    Z = (F_tr[:, keep] - mu[keep]) / sd[keep]
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    tol = s[0] * 1e-8 if len(s) else 0
    r = int((s > tol).sum())
    d = min(d or r, r)
    P = Vt[:d].T / s[:d] * np.sqrt(len(Z))                    # whitening: Z P has identity total covariance
    Y = Z @ P
    Sw, St = _covs(Y, g_tr)
    from scipy.linalg import eigh
    lam, Wv = eigh(Sw, St + ridge * np.eye(d))
    order = np.argsort(lam)
    lam, Wv = lam[order], Wv[:, order]
    full = np.zeros((F_tr.shape[1], d))
    full[keep] = (P @ Wv) / sd[keep][:, None]
    out = dict(lam_train=lam, directions=full, mean=mu, d=d)
    if F_te is not None:
        F_te = np.asarray(F_te, np.float64)
        Yt = (F_te - mu) @ full
        Sw_t, St_t = _covs(Yt, g_te)
        out["lam_test"] = np.diag(Sw_t) / np.maximum(np.diag(St_t), 1e-300)
    return out


def bootstrap_spectrum(F_te, g_te, spectrum, n_boot=200, seed=0):
    """Held-out lambda of fixed directions (from conservation_spectrum) on trajectory-resampled test sets:
    (n_boot, d) array for percentile intervals."""
    F_te = np.asarray(F_te, np.float64)
    g_te = np.asarray(g_te)
    Y = (F_te - spectrum["mean"]) @ spectrum["directions"]
    ug = np.unique(g_te)
    idx = {g: np.flatnonzero(g_te == g) for g in ug}
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, Y.shape[1]))
    for b in range(n_boot):
        pick = rng.choice(ug, len(ug), replace=True)
        rows = np.concatenate([idx[g] for g in pick])
        grp = np.concatenate([np.full(len(idx[g]), j) for j, g in enumerate(pick)])
        Sw, St = _covs(Y[rows], grp)
        out[b] = np.diag(Sw) / np.maximum(np.diag(St), 1e-300)
    return out
