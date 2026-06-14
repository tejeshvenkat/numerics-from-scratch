"""From-scratch numerical methods: linear algebra, regression, optimisation, ODE/SDE."""
from . import linalg, ode, optimize, regression, sde
from .linalg import cholesky, eig_symmetric, lstsq, pinv, qr, solve_spd, svd
from .ode import euler, rk4
from .optimize import OptimizeResult, bfgs, minimize, newton, numerical_gradient
from .regression import OLS, ridge_fit
from .sde import euler_maruyama, milstein, simulate_gbm

__version__ = "0.1.0"

__all__ = [
    "linalg", "regression", "optimize", "ode", "sde",
    "qr", "cholesky", "eig_symmetric", "svd", "pinv", "lstsq", "solve_spd",
    "OLS", "ridge_fit",
    "numerical_gradient", "newton", "bfgs", "minimize", "OptimizeResult",
    "euler", "rk4",
    "euler_maruyama", "milstein", "simulate_gbm",
]
