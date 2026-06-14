import numpy as np

from numerics.ode import euler, rk4


def test_rk4_matches_exponential():
    # dy/dt = y, y(0) = 1 -> y = e^t
    t = np.linspace(0, 2, 201)
    y = rk4(lambda _t, y: y, [1.0], t)
    assert np.allclose(y[:, 0], np.exp(t), atol=1e-7)


def test_rk4_more_accurate_than_euler():
    t = np.linspace(0, 2, 41)
    exact = np.exp(t[-1])
    y_euler = euler(lambda _t, y: y, [1.0], t)[-1, 0]
    y_rk4 = rk4(lambda _t, y: y, [1.0], t)[-1, 0]
    assert abs(y_rk4 - exact) < abs(y_euler - exact)
    assert abs(y_rk4 - exact) < 1e-4


def test_harmonic_oscillator_conserves_energy():
    # y'' = -y  ->  state (position, velocity); energy = 0.5(x^2 + v^2)
    def f(_t, s):
        return np.array([s[1], -s[0]])

    t = np.linspace(0, 20, 4001)
    sol = rk4(f, [1.0, 0.0], t)
    energy = 0.5 * (sol[:, 0] ** 2 + sol[:, 1] ** 2)
    assert np.allclose(energy, energy[0], atol=1e-4)


def test_system_matches_analytic_rotation():
    # circular motion: solution is (cos t, -sin t) from start (1, 0)
    def f(_t, s):
        return np.array([s[1], -s[0]])

    t = np.linspace(0, np.pi, 1001)
    sol = rk4(f, [1.0, 0.0], t)
    assert np.allclose(sol[:, 0], np.cos(t), atol=1e-6)
