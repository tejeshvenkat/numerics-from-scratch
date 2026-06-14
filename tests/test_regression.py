import numpy as np
import pytest

from numerics.regression import OLS, ridge_fit


def test_ols_recovers_known_coefficients():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((500, 3))
    true_coef = np.array([2.0, -1.0, 0.5])
    y = 3.0 + X @ true_coef + 0.01 * rng.standard_normal(500)
    model = OLS().fit(X, y)
    assert model.intercept_ == pytest.approx(3.0, abs=0.02)
    assert np.allclose(model.coef_, true_coef, atol=0.02)


def test_ols_matches_numpy_lstsq():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((100, 4))
    y = rng.standard_normal(100)
    model = OLS().fit(X, y, method="qr")
    Z = np.column_stack([np.ones(100), X])
    beta_ref, *_ = np.linalg.lstsq(Z, y, rcond=None)
    assert np.allclose(model.params_, beta_ref, atol=1e-8)


def test_ols_qr_and_svd_agree():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((80, 3))
    y = rng.standard_normal(80)
    m_qr = OLS().fit(X, y, method="qr")
    m_svd = OLS().fit(X, y, method="svd")
    assert np.allclose(m_qr.params_, m_svd.params_, atol=1e-8)


def test_ols_r_squared_perfect_fit():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((50, 2))
    y = 1.0 + X @ np.array([2.0, -3.0])  # noiseless
    model = OLS().fit(X, y)
    assert model.r_squared_ == pytest.approx(1.0, abs=1e-10)


def test_ols_standard_errors_match_formula():
    rng = np.random.default_rng(4)
    X = rng.standard_normal((200, 2))
    y = 1.0 + X @ np.array([0.5, -0.5]) + rng.standard_normal(200)
    model = OLS().fit(X, y)
    Z = np.column_stack([np.ones(200), X])
    resid = y - Z @ model.params_
    sigma2 = resid @ resid / (200 - 3)
    se_ref = np.sqrt(np.diag(sigma2 * np.linalg.inv(Z.T @ Z)))
    assert np.allclose(model.stderr_, se_ref, atol=1e-8)


def test_ridge_shrinks_coefficients():
    rng = np.random.default_rng(5)
    X = rng.standard_normal((100, 3))
    y = X @ np.array([3.0, -2.0, 1.0]) + 0.1 * rng.standard_normal(100)
    _, coef_small = ridge_fit(X, y, alpha=0.0)
    _, coef_big = ridge_fit(X, y, alpha=100.0)
    assert np.linalg.norm(coef_big) < np.linalg.norm(coef_small)


def test_ridge_alpha_zero_matches_ols():
    rng = np.random.default_rng(6)
    X = rng.standard_normal((100, 3))
    y = rng.standard_normal(100)
    intercept, coef = ridge_fit(X, y, alpha=0.0)
    ols = OLS().fit(X, y)
    assert intercept == pytest.approx(ols.intercept_, abs=1e-6)
    assert np.allclose(coef, ols.coef_, atol=1e-6)
