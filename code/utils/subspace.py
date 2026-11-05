"""Fitting the two-dimensional mind subspace (Experiment 4).

Kernel ridge regression from the activations of a set of entities at one layer to their
(Experience, Agency) ratings; the penalty is chosen by explicit leave-one-out refitting over a
grid scaled by tr(K)/n (the closed-form hat-matrix LOO is not used: it is unreliable at these
sample sizes); the two weight vectors are orthonormalised by QR to give Q (hidden_dim × 2,
column 0 = Experience, column 1 = Agency).

The layer is the peak of the layer-wise RSA against the model's own (E, A) map after excluding
the first 10 % of layers (EXCLUDE_FIRST_PCT; the embedding output is cache layer 0 and counts).
"""
import hashlib

import numpy as np

EXCLUDE_FIRST_PCT = 0.10


def _loo_sse(X, Y, lam):
    n = X.shape[0]
    preds = np.zeros_like(Y)
    for i in range(n):
        tr = np.arange(n) != i
        X_tr, Y_tr = X[tr], Y[tr]
        x_mean = X_tr.mean(0, keepdims=True)
        y_mean = Y_tr.mean(0, keepdims=True)
        Xc, Yc = X_tr - x_mean, Y_tr - y_mean
        alpha = np.linalg.solve(Xc @ Xc.T + lam * np.eye(n - 1), Yc)
        preds[i] = (X[i:i + 1] - x_mean) @ (Xc.T @ alpha) + y_mean
    return float(((Y - preds) ** 2).sum())


def ridge_loo(X, Y):
    """Kernel ridge with the penalty chosen by refit-LOO over (tr(K)/n) · logspace(−6, 3, 40).
    Returns (W, best_lambda, r2_loo, r2_train)."""
    n = X.shape[0]
    Yc = Y - Y.mean(0, keepdims=True)
    K = X @ X.T
    ss_tot = float((Yc ** 2).sum())
    lambdas = (np.trace(K) / n) * np.logspace(-6, 3, 40)
    best_lam, best_sse = None, np.inf
    for lam in lambdas:
        sse = _loo_sse(X, Y, lam)
        if sse < best_sse:
            best_sse, best_lam = sse, float(lam)
    alpha = np.linalg.solve(K + best_lam * np.eye(n), Yc)
    W = X.T @ alpha
    r2_train = 1.0 - float(((Yc - K @ alpha) ** 2).sum()) / max(ss_tot, 1e-12)
    r2_loo = 1.0 - best_sse / max(ss_tot, 1e-12)
    return W, best_lam, r2_loo, r2_train


def fit_subspace(X_layer, Y):
    """Centre the activations, fit the ridge, orthonormalise. Returns (Q, W, lambda, r2_loo, r2_train)."""
    Xc = X_layer - X_layer.mean(axis=0, keepdims=True)
    W, lam, r2_loo, r2_train = ridge_loo(Xc, Y)
    Q, _ = np.linalg.qr(W)
    return Q.astype(np.float32), W.astype(np.float32), lam, r2_loo, r2_train


def eligible_layers(n_layers):
    n_excl = int(EXCLUDE_FIRST_PCT * n_layers)
    return [L for L in range(n_layers) if L >= n_excl]


def peak_layer(rhos, reported_peak, n_layers):
    """The reported RSA peak if it is eligible, else the best eligible layer by rho."""
    eligible = eligible_layers(n_layers)

    def _rho(L):
        v = rhos[L]
        return v if (v is not None and np.isfinite(v)) else -np.inf

    pk = int(reported_peak)
    return pk if pk in eligible else max(eligible, key=_rho)


def md5seed(s):
    """Stable integer seed from a label string (the built-in hash() is randomised per process)."""
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)
