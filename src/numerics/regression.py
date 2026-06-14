"""Linear regression built on the from-scratch linear algebra.

OLS via Householder QR (numerically stable) or the SVD pseudo-inverse, with the
usual inferential statistics, plus ridge regression solved through a Cholesky
factorisation of the penalised normal equations.
"""
from __future__ import annotations

import numpy as np

from .linalg import lstsq, pinv, solve_spd


def _design(X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return X


class OLS:
    """Ordinary least squares with intercept and inferential statistics."""

    def __init__(self, fit_intercept: bool = True):
        self.fit_intercept = fit_intercept
        self.coef_ = None
        self.intercept_ = 0.0

    def fit(self, X, y, method: str = "qr") -> "OLS":
        X = _design(X)
        y = np.asarray(y, dtype=float).ravel()
        n = X.shape[0]
        Z = np.column_stack([np.ones(n), X]) if self.fit_intercept else X

        if method == "qr":
            beta = lstsq(Z, y)
        elif method == "svd":
            beta = pinv(Z) @ y
        else:
            raise ValueError("method must be 'qr' or 'svd'")

        if self.fit_intercept:
            self.intercept_, self.coef_ = float(beta[0]), beta[1:]
        else:
            self.intercept_, self.coef_ = 0.0, beta

        resid = y - Z @ beta
        rss = float(resid @ resid)
        tss = float(((y - y.mean()) ** 2).sum())
        dof = n - Z.shape[1]

        self.residuals_ = resid
        self.rss_ = rss
        self.r_squared_ = 1.0 - rss / tss if tss > 0 else 0.0
        self.sigma2_ = rss / dof if dof > 0 else float("nan")
        cov = self.sigma2_ * pinv(Z.T @ Z)
        self.cov_ = cov
        self.stderr_ = np.sqrt(np.diag(cov))
        with np.errstate(divide="ignore", invalid="ignore"):
            self.tstat_ = beta / self.stderr_
        self.params_ = beta
        return self

    def predict(self, X) -> np.ndarray:
        X = _design(X)
        return self.intercept_ + X @ self.coef_


def ridge_fit(X, y, alpha: float, fit_intercept: bool = True):
    """Ridge regression. Returns (intercept, coef). The intercept is unpenalised.

    Solves ``(Z'Z + alpha * P) beta = Z'y`` via Cholesky, where P penalises every
    coefficient except the intercept.
    """
    X = _design(X)
    y = np.asarray(y, dtype=float).ravel()
    n = X.shape[0]
    Z = np.column_stack([np.ones(n), X]) if fit_intercept else X
    p = Z.shape[1]
    P = np.eye(p) * alpha
    if fit_intercept:
        P[0, 0] = 0.0
    beta = solve_spd(Z.T @ Z + P, Z.T @ y)
    if fit_intercept:
        return float(beta[0]), beta[1:]
    return 0.0, beta
