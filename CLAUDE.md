# numerics-from-scratch — project guide

Core numerical methods implemented by hand (linear algebra, regression,
optimisation, ODE/SDE), for quant-research maths-interview preparation.

## Commands
- Run tests: `pytest`
- Run the demo: `python examples/demo.py`
- Install (optional): `python -m pip install -e ".[dev]"`

Tests import via `pythonpath = ["src"]`; no install required.

## Stack
- Python 3.10+, **numpy only**. No SciPy.

## Non-negotiable rules (the whole point of the project)
- **Source code must not call `numpy.linalg`** (no `solve`, `lstsq`, `qr`,
  `svd`, `eig`, `inv`, `cholesky`, `pinv`). Implement the algorithm. numpy is for
  array storage and elementwise/`@` arithmetic only.
- **`numpy.linalg` may be used in tests** as an independent oracle.
- Every routine has a test against numpy or a closed-form result; keep them green.

## Conventions
- Decompositions: Householder for QR; Jacobi rotations for symmetric eig and SVD.
- Functions take/return numpy arrays; matrices are `(rows, cols)`.

## Style
- Type hints, concise docstrings, `from __future__ import annotations`.
