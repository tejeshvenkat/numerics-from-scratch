# numerics-from-scratch

![python](https://img.shields.io/badge/python-3.10%2B-blue)
![tests](https://img.shields.io/badge/tests-28%20passing-brightgreen)
![deps](https://img.shields.io/badge/deps-numpy%20only-orange)
![no-linalg](https://img.shields.io/badge/numpy.linalg-tests%20only-success)

**Core numerical methods implemented by hand — and verified to machine precision.**

Linear-algebra factorisations, regression, optimisation, and ODE/SDE solvers,
written with nothing but numpy array arithmetic. No `numpy.linalg`, no SciPy in
the source. The point is to show the algorithms *under the hood* — exactly the
territory a quant-research **maths interview** covers — and to prove they are
right by checking every routine against `numpy.linalg` or a closed-form answer.

---

## Highlights

- **Linear algebra** — Householder **QR**, **Cholesky**, Jacobi **symmetric
  eigendecomposition**, one-sided Jacobi **SVD**, pseudo-inverse, triangular &
  SPD solves.
- **Regression** — **OLS** (via QR or SVD) with R², standard errors and t-stats;
  **ridge** via a Cholesky factorisation of the penalised normal equations.
- **Optimisation** — finite-difference gradient/Hessian, Armijo **line search**,
  damped **Newton**, **BFGS**.
- **Differential equations** — **Euler** and **RK4** for systems; **Euler-Maruyama**
  and **Milstein** for SDEs, with geometric Brownian motion as a worked example.

## Quickstart

```bash
python -m pip install -e ".[dev]"   # optional; tests run without install
pytest                              # 28 tests, all vs numpy / closed forms
python examples/demo.py            # guided tour with error read-outs
```

```python
import numpy as np
from numerics import qr, svd, OLS, bfgs

U, s, Vt = svd(A)                    # one-sided Jacobi SVD, machine precision
model = OLS().fit(X, y)              # coefficients, R^2, standard errors, t-stats
res = bfgs(f, grad, x0=np.zeros(2))  # quasi-Newton minimiser
```

## Results (`python examples/demo.py`)

Every algorithm is hand-rolled; numpy is used only to *check* it:

```
SVD reconstruction error : 2.66e-15      QR orthogonality error : 5.55e-16
OLS:  intercept +2.011, coefs [1.508 -0.707 0.294], R^2 0.9960
BFGS on Rosenbrock -> [1. 1.] (true [1, 1])
RK4 on dy/dt = y -> max error vs e^t : 1.22e-09
GBM E[S_T] simulated 105.02 vs closed form 105.13
```

## Architecture

| Module | Contents |
|---|---|
| `linalg.py` | Householder QR, Cholesky, Jacobi eig, one-sided Jacobi SVD, pinv, solves |
| `regression.py` | OLS (QR/SVD) with inference; ridge via Cholesky |
| `optimize.py` | finite-diff derivatives, Armijo line search, Newton, BFGS |
| `ode.py` | Euler and classic RK4 (scalar + vector) |
| `sde.py` | Euler-Maruyama, Milstein; geometric Brownian motion |

## What the tests prove

- **Linear algebra** — QR/Cholesky/eig/SVD/pinv reconstruct their inputs, preserve
  orthogonality, and match `numpy.linalg` to ~1e-8 (`test_linalg.py`).
- **Regression** — OLS recovers known coefficients and matches numpy's least
  squares; standard errors match the textbook formula; ridge shrinks and reduces
  to OLS at `alpha = 0` (`test_regression.py`).
- **Optimisation** — numerical derivatives match analytic; Newton solves a
  quadratic in ≤ 3 steps; BFGS solves Rosenbrock (`test_optimize.py`).
- **ODE/SDE** — RK4 matches `e^t`, beats Euler, conserves oscillator energy;
  simulated GBM moments match closed forms (`test_ode.py`, `test_sde.py`).

## Design notes

- Source code uses only numpy array operations. Factorisations are written
  explicitly: **Householder reflectors** for QR, **Jacobi rotations** for the
  symmetric eigenproblem and the SVD.
- `numpy.linalg` appears **only in the tests**, as an independent oracle — so
  "from scratch" never means "approximately right".

## Part of a four-project quant-research suite

1. [signal-backtester](https://github.com/tejeshvenkat/signal-backtester) — leakage-free backtesting & evaluation core.
2. [ml-alpha-pipeline](https://github.com/tejeshvenkat/ml-alpha-pipeline) — ML signal research on top of it.
3. [numerics-from-scratch](https://github.com/tejeshvenkat/numerics-from-scratch) — this repo: the maths under the hood.
4. [microstructure-alpha](https://github.com/tejeshvenkat/microstructure-alpha) — order-flow-imbalance prediction.
