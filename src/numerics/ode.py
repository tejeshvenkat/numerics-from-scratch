"""Ordinary differential equation solvers.

Solve ``dy/dt = f(t, y)`` for scalar or vector ``y`` on a given grid of times.
``euler`` is first order; ``rk4`` is the classic fourth-order Runge-Kutta.
"""
from __future__ import annotations

import numpy as np


def _setup(y0, t):
    t = np.asarray(t, dtype=float)
    y0 = np.atleast_1d(np.asarray(y0, dtype=float))
    out = np.zeros((len(t), len(y0)))
    out[0] = y0
    return t, y0, out


def euler(f, y0, t) -> np.ndarray:
    """Explicit (forward) Euler. Returns states with shape ``(len(t), dim)``."""
    t, _, y = _setup(y0, t)
    for k in range(len(t) - 1):
        h = t[k + 1] - t[k]
        y[k + 1] = y[k] + h * np.atleast_1d(f(t[k], y[k]))
    return y


def rk4(f, y0, t) -> np.ndarray:
    """Classic fourth-order Runge-Kutta. Returns states ``(len(t), dim)``."""
    t, _, y = _setup(y0, t)
    for k in range(len(t) - 1):
        h = t[k + 1] - t[k]
        tk, yk = t[k], y[k]
        k1 = np.atleast_1d(f(tk, yk))
        k2 = np.atleast_1d(f(tk + h / 2.0, yk + h / 2.0 * k1))
        k3 = np.atleast_1d(f(tk + h / 2.0, yk + h / 2.0 * k2))
        k4 = np.atleast_1d(f(tk + h, yk + h * k3))
        y[k + 1] = yk + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return y
