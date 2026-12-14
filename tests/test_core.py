import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from quadrotor.estimator import DisturbanceEKF                     # noqa: E402
from quadrotor.lqr import LQR                                      # noqa: E402
from quadrotor.model import f, linearise_hover, rk4                # noqa: E402
from quadrotor.params import DT, NOMINAL, U_MAX                    # noqa: E402
from quadrotor.plant import Plant, PlantParams                     # noqa: E402
from quadrotor.simulate import SENSOR, run, step_gust              # noqa: E402

RNG = np.random.default_rng(5)
HOVER = np.concatenate([np.zeros(6), np.full(2, NOMINAL.u_hover)])


def test_hover_is_equilibrium():
    assert np.abs(f(HOVER, np.full(2, NOMINAL.u_hover))).max() < 1e-12


def test_plant_matches_design_model():
    pl = Plant()
    for _ in range(20):
        x = np.concatenate([RNG.uniform(-1, 1, 2), RNG.uniform(-0.5, 0.5, 1), RNG.uniform(-2, 2, 3),
                            RNG.uniform(0, U_MAX, 2)])
        u = RNG.uniform(0, U_MAX, 2)
        pl.s = x.copy()
        pl.step(u, DT)
        assert np.abs(pl.s - rk4(x, u, DT, steps=40)).max() < 1e-6


def test_linearisation_matches_finite_differences():
    A, B = linearise_hover()
    u0 = np.full(2, NOMINAL.u_hover)
    for i in range(8):
        d = np.zeros(8)
        d[i] = 1e-6
        assert np.allclose((f(HOVER + d, u0) - f(HOVER - d, u0)) / 2e-6, A[:, i], atol=1e-5)
    for i in range(2):
        d = np.zeros(2)
        d[i] = 1e-6
        assert np.allclose((f(HOVER, u0 + d) - f(HOVER, u0 - d)) / 2e-6, B[:, i], atol=1e-5)


def test_wind_force_enters_as_force():
    xd = f(HOVER, np.full(2, NOMINAL.u_hover), w=(1.0, 0.0))
    assert np.isclose(xd[3], 1.0 / NOMINAL.m)


def test_ekf_estimates_constant_force():
    pp = PlantParams()
    pl = Plant(pp)
    ekf = DisturbanceEKF(DT)
    x = pl.reset(np.zeros(6))
    ekf.reset(x)
    u = np.full(2, NOMINAL.u_hover)
    for k in range(150):
        ekf.update(x)
        ekf.predict(u)
        x = pl.step(u, DT, k * DT, wind=lambda t: np.array([0.5, -0.2]))
    assert np.allclose(ekf.w, [0.5, -0.2], atol=0.03)


def test_lqr_holds_hover_and_rejects_small_offset():
    tr = run(LQR(), [0.2, 0.1, 0, 0, 0, 0], np.zeros(6), T=4.0)
    assert tr.metrics["final_error"] < 0.01


@pytest.fixture(scope="module")
def nmpc():
    pytest.importorskip("acados_template", reason="acados not installed")
    from quadrotor.mpc import MPCSettings, NMPC
    return NMPC(MPCSettings(N=30, name="test_quad"))


def test_nmpc_reaches_target_within_limits(nmpc):
    tr = run(nmpc, np.zeros(6), [2.0, 1.0, 0, 0, 0, 0], T=4.0, noise=SENSOR)
    m = tr.metrics
    assert m["t_reach"] is not None and m["t_reach"] < 2.0
    assert m["max_tilt_deg"] < 32 and 0 <= m["min_thrust"] and m["max_thrust"] <= U_MAX + 1e-9


def test_disturbance_estimate_removes_offset(nmpc):
    h = np.array([0.0, 0.0, 0, 0, 0, 0])
    k = int(round(2.5 / DT))
    a = run(nmpc, h, h, T=3.0, wind=step_gust(1.0, 0.5, 3.0))
    b = run(nmpc, h, h, T=3.0, wind=step_gust(1.0, 0.5, 3.0), estimator=True)
    assert abs(a.X[k, 0]) > 0.1 and abs(b.X[k, 0]) < 0.02
