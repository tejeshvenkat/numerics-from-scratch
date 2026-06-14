# numerics-from-scratch

Core numerical methods implemented **by hand** — linear algebra factorisations,
regression, optimisation, and ODE/SDE solvers — using only numpy array
arithmetic. No `numpy.linalg`, no SciPy. The point is to show the algorithms
under the hood, exactly the territory a quant-research **maths interview**
covers.

Every routine is validated in the test suite against `numpy.linalg` or a
closed-form answer, so "from scratch" does not mean "approximately right".

## What's implemented

| Module | Contents |
|---|---|
| `linalg.py` | Householder **QR**, **Cholesky**, forward/back substitution, SPD solve, Jacobi **symmetric eigendecomposition**, one-sided Jacobi **SVD**, **pseudo-inverse** |
| `regression.py` | **OLS** (via QR or SVD) with R², standard errors, t-stats; **ridge** via Cholesky of the penalised normal equations |
| `optimize.py` | finite-difference gradient/Hessian, Armijo **line search**, damped **Newton**, **BFGS** |
| `ode.py` | **Euler** and classic **RK4** for scalar and vector ODEs |
| `sde.py` | **Euler-Maruyama** and **Milstein** schemes; geometric Brownian motion with closed-form moments |

## Install / run

```bash
python -m pip install -e ".[dev]"   # optional; tests run without install
pytest                              # validate everything against numpy/closed forms
python examples/demo.py            # guided tour with error readouts
```

## What the tests prove

- `test_linalg.py` — QR/Cholesky/eig/SVD/pinv reconstruct their inputs, preserve
  orthogonality, and match `numpy.linalg` to ~1e-8.
- `test_regression.py` — OLS recovers known coefficients and matches numpy's
  least squares; standard errors match the textbook formula; ridge shrinks
  coefficients and reduces to OLS at `alpha = 0`.
- `test_optimize.py` — numerical derivatives match analytic ones; Newton solves a
  quadratic in ≤3 steps; BFGS solves the Rosenbrock function.
- `test_ode.py` — RK4 matches `e^t`, beats Euler, and conserves the energy of a
  harmonic oscillator.
- `test_sde.py` — simulated GBM moments match the closed-form mean and variance.

## Design notes

- Source code uses only numpy array operations; the decompositions (QR via
  Householder reflectors, SVD/eig via Jacobi rotations) are written explicitly.
- `numpy.linalg` appears **only in the tests**, as an independent oracle.
