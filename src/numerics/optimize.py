"""Unconstrained smooth optimisation from scratch.

Finite-difference derivatives, an Armijo backtracking line search, damped
Newton's method, and BFGS. Each returns an :class:`OptimizeResult`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .linalg import solve_spd


@dataclass
class OptimizeResult:
    x: np.ndarray
    fun: float
    n_iter: int
    converged: bool
    grad_norm: float


def numerical_gradient(f, x, eps: float = 1e-6) -> np.ndarray:
    """Central-difference gradient."""
    x = np.asarray(x, dtype=float)
    g = np.zeros_like(x)
    for i in range(len(x)):
        step = np.zeros_like(x)
        step[i] = eps
        g[i] = (f(x + step) - f(x - step)) / (2.0 * eps)
    return g


def numerical_hessian(f, x, eps: float = 1e-4) -> np.ndarray:
    """Central-difference Hessian (symmetric)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            ei = np.zeros(n); ei[i] = eps
            ej = np.zeros(n); ej[j] = eps
            fpp = f(x + ei + ej)
            fpm = f(x + ei - ej)
            fmp = f(x - ei + ej)
            fmm = f(x - ei - ej)
            H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4.0 * eps * eps)
    return H


def backtracking_line_search(f, x, direction, grad, f0=None,
                             alpha: float = 1.0, c: float = 1e-4,
                             rho: float = 0.5, max_iter: int = 50) -> float:
    """Armijo backtracking. Returns a step size satisfying sufficient decrease."""
    if f0 is None:
        f0 = f(x)
    slope = float(grad @ direction)
    for _ in range(max_iter):
        if f(x + alpha * direction) <= f0 + c * alpha * slope:
            return alpha
        alpha *= rho
    return alpha


def newton(f, grad, hess, x0, tol: float = 1e-8, max_iter: int = 100) -> OptimizeResult:
    """Damped Newton's method with a backtracking line search."""
    x = np.asarray(x0, dtype=float).copy()
    for k in range(max_iter):
        g = np.asarray(grad(x), dtype=float)
        gnorm = float(np.sqrt(g @ g))
        if gnorm < tol:
            return OptimizeResult(x, float(f(x)), k, True, gnorm)
        H = np.asarray(hess(x), dtype=float)
        try:
            step = solve_spd(H, -g)
        except ValueError:  # H not SPD -> fall back to steepest descent
            step = -g
        alpha = backtracking_line_search(f, x, step, g)
        x = x + alpha * step
    g = np.asarray(grad(x), dtype=float)
    gnorm = float(np.sqrt(g @ g))
    return OptimizeResult(x, float(f(x)), max_iter, gnorm < tol, gnorm)


def bfgs(f, grad, x0, tol: float = 1e-6, max_iter: int = 500) -> OptimizeResult:
    """BFGS quasi-Newton method with an Armijo line search."""
    x = np.asarray(x0, dtype=float).copy()
    n = len(x)
    H = np.eye(n)  # inverse-Hessian approximation
    g = np.asarray(grad(x), dtype=float)
    for k in range(max_iter):
        gnorm = float(np.sqrt(g @ g))
        if gnorm < tol:
            return OptimizeResult(x, float(f(x)), k, True, gnorm)
        direction = -H @ g
        alpha = backtracking_line_search(f, x, direction, g)
        s = alpha * direction
        x_new = x + s
        g_new = np.asarray(grad(x_new), dtype=float)
        y = g_new - g
        sy = float(s @ y)
        if sy > 1e-12:  # curvature condition -> BFGS update
            rho = 1.0 / sy
            I = np.eye(n)
            H = (I - rho * np.outer(s, y)) @ H @ (I - rho * np.outer(y, s)) \
                + rho * np.outer(s, s)
        x, g = x_new, g_new
    gnorm = float(np.sqrt(g @ g))
    return OptimizeResult(x, float(f(x)), max_iter, gnorm < tol, gnorm)


def minimize(f, x0, grad=None, method: str = "bfgs", **kwargs) -> OptimizeResult:
    """Convenience wrapper; uses numerical gradients when none is supplied."""
    if grad is None:
        grad = lambda x: numerical_gradient(f, x)  # noqa: E731
    if method == "bfgs":
        return bfgs(f, grad, x0, **kwargs)
    if method == "newton":
        hess = kwargs.pop("hess", None) or (lambda x: numerical_hessian(f, x))
        return newton(f, grad, hess, x0, **kwargs)
    raise ValueError("method must be 'bfgs' or 'newton'")
