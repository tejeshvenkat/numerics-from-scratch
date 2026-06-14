"""Tour of the from-scratch numerics library, checked against known answers.

Run from the project root with:  python examples/demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from numerics import linalg, optimize, regression  # noqa: E402
from numerics.ode import rk4  # noqa: E402
from numerics.sde import gbm_expected_value, simulate_gbm  # noqa: E402


def main() -> None:
    rng = np.random.default_rng(0)

    print("=== Linear algebra (vs numpy.linalg) ===")
    A = rng.standard_normal((6, 4))
    U, s, Vt = linalg.svd(A)
    print(f"  SVD reconstruction error : {np.max(np.abs(U @ np.diag(s) @ Vt - A)):.2e}")
    print(f"  singular values max diff : {np.max(np.abs(s - np.linalg.svd(A, compute_uv=False))):.2e}")
    Q, R = linalg.qr(A)
    print(f"  QR orthogonality error   : {np.max(np.abs(Q.T @ Q - np.eye(6))):.2e}")

    print("\n=== OLS regression ===")
    X = rng.standard_normal((400, 3))
    y = 2.0 + X @ np.array([1.5, -0.7, 0.3]) + 0.1 * rng.standard_normal(400)
    model = regression.OLS().fit(X, y)
    print(f"  intercept {model.intercept_:+.3f}, coefs {np.round(model.coef_, 3)}, "
          f"R^2 {model.r_squared_:.4f}")

    print("\n=== Optimisation: Rosenbrock via BFGS ===")
    f = lambda x: (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2  # noqa: E731
    res = optimize.minimize(f, x0=np.array([-1.2, 1.0]))
    print(f"  argmin {np.round(res.x, 6)} (true [1, 1]), iters {res.n_iter}")

    print("\n=== ODE: dy/dt = y on [0, 2] (RK4) ===")
    t = np.linspace(0, 2, 201)
    y = rk4(lambda _t, y: y, [1.0], t)[:, 0]
    print(f"  max error vs e^t : {np.max(np.abs(y - np.exp(t))):.2e}")

    print("\n=== SDE: geometric Brownian motion ===")
    tt = np.linspace(0, 1, 251)
    paths = simulate_gbm(100.0, 0.05, 0.2, tt, n_paths=40000, rng=rng)
    print(f"  E[S_T] simulated {paths[-1].mean():.3f} vs closed form "
          f"{gbm_expected_value(100.0, 0.05, 1.0):.3f}")

    print("\nEvery algorithm above is implemented by hand; numpy.linalg is used only to check it.")


if __name__ == "__main__":
    main()
