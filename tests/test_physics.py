import os
import sys

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import physics as ph  # noqa: E402
import sim  # noqa: E402


def start(name, drop=None):
    p = sim.PRESETS[name]
    m = p["masses"].copy()
    x, v = ph.center(p["pos"], p["vel"], m)
    if drop:
        m, x, v = np.append(m, 1.0), np.vstack([x, drop]), np.vstack([v, [0.0, 0.0]])
    return x, v, m, p["eps"], p["dt"]


def worst_energy_error(name, drop=None, frames=3000):
    x, v, m, eps, dt = start(name, drop)
    e0, worst = ph.total_energy(x, v, m, eps), 0.0
    for _ in range(frames):
        x, v = ph.step(x, v, m, eps, dt)
        worst = max(worst, abs(ph.total_energy(x, v, m, eps) / e0 - 1))
    return worst


def test_force_is_the_slope_of_the_potential():
    x, v, m, eps, _ = start("figure8", (0.3, 0.2))
    a, h = ph.accel(x, m, eps), 1e-6
    for i in range(len(m)):
        for k in range(2):
            up, down = x.copy(), x.copy()
            up[i, k] += h
            down[i, k] -= h
            slope = (ph.total_energy(up, 0 * v, m, eps) - ph.total_energy(down, 0 * v, m, eps)) / (2 * h)
            assert m[i] * a[i, k] == pytest.approx(-slope, rel=1e-5, abs=1e-6)


@pytest.mark.parametrize("name", ["planets", "figure8"])
def test_presets_keep_their_energy(name):
    assert worst_energy_error(name) < 1e-5


# These used to raise the error to between 34 and 117,000.
@pytest.mark.parametrize("name,drop", [
    ("planets", (100.0, 80.0)), ("planets", (60.0, -40.0)), ("planets", (-120.0, 30.0)), ("figure8", (0.5, 0.8)),
])
def test_dropped_bodies_do_not_create_energy(name, drop):
    assert worst_energy_error(name, drop) < 1e-3


def test_momentum_is_conserved():
    x, v, m, eps, dt = start("planets", (60.0, -40.0))
    before = m @ v
    for _ in range(1000):
        x, v = ph.step(x, v, m, eps, dt)
    assert np.allclose(m @ v, before, atol=1e-9)


def test_figure_eight_returns_to_its_start():
    x, v, m, eps, _ = start("figure8")
    x0, period, n = x.copy(), 6.32591398, 800
    for _ in range(n):
        x, v = ph.step(x, v, m, eps, period / n)
    assert np.abs(x - x0).max() < 5e-3
