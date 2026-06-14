import numpy as np
import pytest

from numerics import linalg


def _random_matrix(m, n, seed=0):
    return np.random.default_rng(seed).standard_normal((m, n))


def test_qr_reconstructs_and_is_orthogonal():
    A = _random_matrix(6, 4, seed=1)
    Q, R = linalg.qr(A)
    assert np.allclose(Q @ R, A, atol=1e-10)
    assert np.allclose(Q.T @ Q, np.eye(6), atol=1e-10)
    # R upper triangular
    assert np.allclose(np.tril(R[:4, :4], -1), 0.0, atol=1e-10)


def test_lstsq_matches_numpy():
    A = _random_matrix(20, 3, seed=2)
    b = _random_matrix(20, 1, seed=3).ravel()
    x = linalg.lstsq(A, b)
    x_ref, *_ = np.linalg.lstsq(A, b, rcond=None)
    assert np.allclose(x, x_ref, atol=1e-8)


def test_cholesky_matches_numpy():
    M = _random_matrix(5, 5, seed=4)
    A = M @ M.T + 5 * np.eye(5)  # SPD
    L = linalg.cholesky(A)
    assert np.allclose(L @ L.T, A, atol=1e-10)
    assert np.allclose(np.triu(L, 1), 0.0)


def test_cholesky_rejects_non_spd():
    with pytest.raises(ValueError):
        linalg.cholesky(np.array([[1.0, 2.0], [2.0, 1.0]]))  # indefinite


def test_solve_spd_matches_numpy():
    M = _random_matrix(4, 4, seed=5)
    A = M @ M.T + np.eye(4)
    b = np.array([1.0, -2.0, 3.0, 0.5])
    assert np.allclose(linalg.solve_spd(A, b), np.linalg.solve(A, b), atol=1e-10)


def test_eig_symmetric_matches_numpy():
    M = _random_matrix(5, 5, seed=6)
    A = (M + M.T) / 2.0  # symmetric
    w, V = linalg.eig_symmetric(A)
    # reconstruction and orthogonality are convention-independent
    assert np.allclose(V @ np.diag(w) @ V.T, A, atol=1e-8)
    assert np.allclose(V.T @ V, np.eye(5), atol=1e-8)
    assert np.allclose(np.sort(w), np.sort(np.linalg.eigvalsh(A)), atol=1e-8)


def test_svd_reconstructs_and_matches_numpy_singular_values():
    A = _random_matrix(7, 4, seed=7)
    U, s, Vt = linalg.svd(A)
    assert np.allclose(U @ np.diag(s) @ Vt, A, atol=1e-8)
    assert np.allclose(U.T @ U, np.eye(4), atol=1e-8)
    assert np.allclose(Vt @ Vt.T, np.eye(4), atol=1e-8)
    s_ref = np.linalg.svd(A, compute_uv=False)
    assert np.allclose(s, s_ref, atol=1e-8)


def test_pinv_matches_numpy():
    A = _random_matrix(8, 3, seed=8)
    assert np.allclose(linalg.pinv(A), np.linalg.pinv(A), atol=1e-8)
