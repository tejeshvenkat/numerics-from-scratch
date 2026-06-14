"""Dense linear algebra implemented from scratch.

Only numpy array arithmetic is used (``@``, ``*``, slicing) -- never
``numpy.linalg``. The factorisations here (Householder QR, Cholesky, Jacobi
symmetric eigendecomposition, one-sided Jacobi SVD) are written out explicitly;
the test suite checks them against ``numpy.linalg`` as ground truth.
"""
from __future__ import annotations

import numpy as np


def _norm(v) -> float:
    v = np.asarray(v, dtype=float)
    return float(np.sqrt(v @ v))


def qr(A):
    """Householder QR. Returns (Q, R) with ``A = Q @ R`` for ``m >= n``.

    Q is ``m x m`` orthogonal, R is ``m x n`` upper triangular.
    """
    A = np.array(A, dtype=float)
    m, n = A.shape
    R = A.copy()
    Q = np.eye(m)
    for k in range(min(m, n)):
        x = R[k:, k]
        s = 1.0 if x[0] >= 0 else -1.0
        alpha = -s * _norm(x)
        if alpha == 0.0:
            continue
        v = x.copy()
        v[0] -= alpha
        vnorm = _norm(v)
        if vnorm < 1e-300:
            continue
        v = v / vnorm
        # Apply H = I - 2 v v^T to the trailing blocks of R and Q.
        R[k:, k:] -= 2.0 * np.outer(v, v @ R[k:, k:])
        Q[:, k:] -= 2.0 * np.outer(Q[:, k:] @ v, v)
    return Q, R


def solve_lower(L, b):
    """Forward substitution for a lower-triangular system ``L x = b``."""
    L = np.asarray(L, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(b)
    x = np.zeros(n)
    for i in range(n):
        x[i] = (b[i] - L[i, :i] @ x[:i]) / L[i, i]
    return x


def solve_upper(U, b):
    """Back substitution for an upper-triangular system ``U x = b``."""
    U = np.asarray(U, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(b)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


def lstsq(A, b):
    """Least-squares solution of ``A x ~= b`` via Householder QR (``m >= n``)."""
    A = np.array(A, dtype=float)
    b = np.asarray(b, dtype=float)
    m, n = A.shape
    Q, R = qr(A)
    qtb = Q.T @ b
    return solve_upper(R[:n, :n], qtb[:n])


def cholesky(A):
    """Lower-triangular Cholesky factor L with ``A = L @ L.T`` (A SPD)."""
    A = np.array(A, dtype=float)
    n = A.shape[0]
    L = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            s = A[i, j] - L[i, :j] @ L[j, :j]
            if i == j:
                if s <= 0.0:
                    raise ValueError("matrix is not positive definite")
                L[i, j] = np.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
    return L


def solve_spd(A, b):
    """Solve ``A x = b`` for symmetric positive-definite A via Cholesky."""
    L = cholesky(A)
    y = solve_lower(L, b)
    return solve_upper(L.T, y)


def eig_symmetric(A, tol: float = 1e-12, max_sweeps: int = 100):
    """Cyclic Jacobi eigendecomposition of a symmetric matrix.

    Returns (eigenvalues, eigenvectors) where ``eigenvectors[:, i]`` corresponds
    to ``eigenvalues[i]`` and ``A @ V = V @ diag(w)``.
    """
    A = np.array(A, dtype=float).copy()
    n = A.shape[0]
    V = np.eye(n)
    for _ in range(max_sweeps):
        offdiag = np.sqrt(max(np.sum(A ** 2) - np.sum(np.diag(A) ** 2), 0.0))
        if offdiag < tol:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = A[p, q]
                if abs(apq) < 1e-300:
                    continue
                theta = (A[q, q] - A[p, p]) / (2.0 * apq)
                if theta == 0.0:
                    t = 1.0
                else:
                    t = np.sign(theta) / (abs(theta) + np.sqrt(theta * theta + 1.0))
                c = 1.0 / np.sqrt(t * t + 1.0)
                s = t * c
                col_p, col_q = A[:, p].copy(), A[:, q].copy()
                A[:, p] = c * col_p - s * col_q
                A[:, q] = s * col_p + c * col_q
                row_p, row_q = A[p, :].copy(), A[q, :].copy()
                A[p, :] = c * row_p - s * row_q
                A[q, :] = s * row_p + c * row_q
                vp, vq = V[:, p].copy(), V[:, q].copy()
                V[:, p] = c * vp - s * vq
                V[:, q] = s * vp + c * vq
    return np.diag(A).copy(), V


def svd(A, tol: float = 1e-13, max_sweeps: int = 100):
    """One-sided Jacobi SVD. Returns reduced (U, sigma, Vt) with ``m >= n``.

    ``U`` is ``m x n`` with orthonormal columns, ``sigma`` are the singular
    values (descending), ``Vt`` is ``n x n`` orthogonal, and
    ``A = U @ diag(sigma) @ Vt``.
    """
    A = np.array(A, dtype=float).copy()
    m, n = A.shape
    V = np.eye(n)
    for _ in range(max_sweeps):
        converged = True
        for p in range(n - 1):
            for q in range(p + 1, n):
                ap, aq = A[:, p], A[:, q]
                alpha = ap @ ap
                beta = aq @ aq
                gamma = ap @ aq
                if abs(gamma) <= tol * np.sqrt(alpha * beta + 1e-300):
                    continue
                converged = False
                zeta = (beta - alpha) / (2.0 * gamma)
                if zeta == 0.0:
                    t = 1.0
                else:
                    t = np.sign(zeta) / (abs(zeta) + np.sqrt(zeta * zeta + 1.0))
                c = 1.0 / np.sqrt(t * t + 1.0)
                s = c * t
                ap_new = c * ap - s * aq
                aq_new = s * ap + c * aq
                A[:, p], A[:, q] = ap_new, aq_new
                vp, vq = V[:, p].copy(), V[:, q].copy()
                V[:, p] = c * vp - s * vq
                V[:, q] = s * vp + c * vq
        if converged:
            break

    sigma = np.array([_norm(A[:, j]) for j in range(n)])
    order = np.argsort(-sigma)
    sigma = sigma[order]
    Vt = V[:, order].T
    U = np.zeros((m, n))
    for j in range(n):
        if sigma[j] > 1e-300:
            U[:, j] = A[:, order[j]] / sigma[j]
    return U, sigma, Vt


def pinv(A, rcond: float = 1e-12):
    """Moore-Penrose pseudo-inverse via the from-scratch SVD."""
    U, s, Vt = svd(A)
    smax = s.max() if s.size else 0.0
    s_inv = np.array([1.0 / si if si > rcond * smax else 0.0 for si in s])
    return (Vt.T * s_inv) @ U.T
