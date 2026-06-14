"""Stochastic differential equation solvers.

Solve ``dX = a(t, X) dt + b(t, X) dW`` with the Euler-Maruyama and Milstein
schemes, plus a helper for geometric Brownian motion (the Black-Scholes asset
model), whose moments have closed forms used in the tests.
"""
from __future__ import annotations

import numpy as np


def euler_maruyama(drift, diffusion, x0: float, t, n_paths: int = 1,
                   rng=None) -> np.ndarray:
    """Euler-Maruyama. Returns an array of shape ``(len(t), n_paths)``."""
    rng = rng or np.random.default_rng()
    t = np.asarray(t, dtype=float)
    steps = len(t)
    x = np.zeros((steps, n_paths))
    x[0] = x0
    for k in range(steps - 1):
        h = t[k + 1] - t[k]
        dw = rng.standard_normal(n_paths) * np.sqrt(h)
        x[k + 1] = x[k] + drift(t[k], x[k]) * h + diffusion(t[k], x[k]) * dw
    return x


def milstein(drift, diffusion, diffusion_x, x0: float, t, n_paths: int = 1,
             rng=None) -> np.ndarray:
    """Milstein scheme (adds the ``b * b_x`` correction term).

    ``diffusion_x`` is the derivative of the diffusion coefficient w.r.t. X.
    """
    rng = rng or np.random.default_rng()
    t = np.asarray(t, dtype=float)
    steps = len(t)
    x = np.zeros((steps, n_paths))
    x[0] = x0
    for k in range(steps - 1):
        h = t[k + 1] - t[k]
        dw = rng.standard_normal(n_paths) * np.sqrt(h)
        b = diffusion(t[k], x[k])
        x[k + 1] = (x[k] + drift(t[k], x[k]) * h + b * dw
                    + 0.5 * b * diffusion_x(t[k], x[k]) * (dw * dw - h))
    return x


def simulate_gbm(s0: float, mu: float, sigma: float, t, n_paths: int = 1,
                 rng=None, scheme: str = "euler") -> np.ndarray:
    """Simulate geometric Brownian motion ``dS = mu S dt + sigma S dW``.

    Closed-form moments (used in tests): ``E[S_T] = s0 * exp(mu T)`` and
    ``Var[S_T] = s0^2 exp(2 mu T) (exp(sigma^2 T) - 1)``.
    """
    def a(_t, s):
        return mu * s

    def b(_t, s):
        return sigma * s

    if scheme == "euler":
        return euler_maruyama(a, b, s0, t, n_paths, rng)
    if scheme == "milstein":
        return milstein(a, b, lambda _t, _s: sigma, s0, t, n_paths, rng)
    raise ValueError("scheme must be 'euler' or 'milstein'")


def gbm_expected_value(s0: float, mu: float, T: float) -> float:
    return s0 * np.exp(mu * T)


def gbm_variance(s0: float, mu: float, sigma: float, T: float) -> float:
    return s0 ** 2 * np.exp(2 * mu * T) * (np.exp(sigma ** 2 * T) - 1.0)
