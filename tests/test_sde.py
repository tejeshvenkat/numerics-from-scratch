import numpy as np

from numerics.sde import gbm_expected_value, gbm_variance, simulate_gbm


def test_gbm_mean_matches_closed_form():
    s0, mu, sigma, T = 100.0, 0.05, 0.2, 1.0
    t = np.linspace(0, T, 251)
    rng = np.random.default_rng(0)
    paths = simulate_gbm(s0, mu, sigma, t, n_paths=40000, rng=rng)
    sample_mean = paths[-1].mean()
    expected = gbm_expected_value(s0, mu, T)
    assert abs(sample_mean - expected) / expected < 0.01


def test_gbm_variance_in_right_ballpark():
    s0, mu, sigma, T = 100.0, 0.05, 0.2, 1.0
    t = np.linspace(0, T, 251)
    rng = np.random.default_rng(1)
    paths = simulate_gbm(s0, mu, sigma, t, n_paths=40000, rng=rng)
    sample_var = paths[-1].var()
    expected_var = gbm_variance(s0, mu, sigma, T)
    assert abs(sample_var - expected_var) / expected_var < 0.05


def test_gbm_stays_positive():
    t = np.linspace(0, 1, 501)
    rng = np.random.default_rng(2)
    paths = simulate_gbm(100.0, 0.1, 0.3, t, n_paths=200, rng=rng, scheme="milstein")
    assert (paths > 0).all()


def test_milstein_mean_matches_closed_form():
    s0, mu, sigma, T = 50.0, 0.03, 0.25, 1.0
    t = np.linspace(0, T, 251)
    rng = np.random.default_rng(3)
    paths = simulate_gbm(s0, mu, sigma, t, n_paths=40000, rng=rng, scheme="milstein")
    expected = gbm_expected_value(s0, mu, T)
    assert abs(paths[-1].mean() - expected) / expected < 0.01
