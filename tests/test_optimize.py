import numpy as np
import pytest

from numerics import optimize


def test_numerical_gradient_matches_analytic():
    f = lambda x: x[0] ** 2 + 3.0 * x[1] ** 2  # noqa: E731
    g = optimize.numerical_gradient(f, np.array([1.0, 2.0]))
    assert np.allclose(g, [2.0, 12.0], atol=1e-5)


def test_numerical_hessian_matches_analytic():
    f = lambda x: x[0] ** 2 + 3.0 * x[1] ** 2  # noqa: E731
    H = optimize.numerical_hessian(f, np.array([1.0, 2.0]))
    assert np.allclose(H, [[2.0, 0.0], [0.0, 6.0]], atol=1e-3)


def test_newton_minimises_quadratic_in_few_steps():
    A = np.array([[3.0, 1.0], [1.0, 2.0]])
    b = np.array([1.0, -1.0])
    f = lambda x: 0.5 * x @ A @ x - b @ x      # noqa: E731
    grad = lambda x: A @ x - b                  # noqa: E731
    hess = lambda x: A                          # noqa: E731
    res = optimize.newton(f, grad, hess, x0=np.zeros(2))
    assert res.converged
    assert np.allclose(res.x, np.linalg.solve(A, b), atol=1e-8)
    assert res.n_iter <= 3  # Newton nails a quadratic almost immediately


def test_bfgs_solves_rosenbrock():
    def f(x):
        return (1 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2

    def grad(x):
        return np.array([
            -2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0] ** 2),
            200 * (x[1] - x[0] ** 2),
        ])

    res = optimize.bfgs(f, grad, x0=np.array([-1.2, 1.0]), max_iter=1000)
    assert res.converged
    assert np.allclose(res.x, [1.0, 1.0], atol=1e-4)


def test_minimize_with_numerical_gradient():
    f = lambda x: (x[0] - 3.0) ** 2 + (x[1] + 1.0) ** 2  # noqa: E731
    res = optimize.minimize(f, x0=np.zeros(2), method="bfgs")
    assert np.allclose(res.x, [3.0, -1.0], atol=1e-4)
