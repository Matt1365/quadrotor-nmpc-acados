"""Closed-loop simulation: controller at 50 Hz with zero-order hold on the independent plant, with
measurement noise, delay, model errors and wind; optionally the disturbance EKF in the loop."""
from dataclasses import dataclass, field

import numpy as np

from .estimator import DisturbanceEKF
from .params import DT
from .plant import Plant, PlantParams

POS_TOL = 0.05      # target reached: position within 5 cm ...
HOLD = 0.5          # ... and held for 0.5 s


@dataclass
class Noise:
    pos: float = 0.0
    th: float = 0.0
    vel: float = 0.0
    om: float = 0.0
    delay_steps: int = 0

    def sample(self, rng):
        s = np.array([self.pos, self.pos, self.th, self.vel, self.vel, self.om])
        return rng.normal(0, 1, 6) * s if s.any() else np.zeros(6)


SENSOR = Noise(pos=0.002, th=0.005, vel=0.02, om=0.05)


# ------------------------------------------------------------------ wind models (force in world axes [N])
def step_gust(F=1.0, t_on=1.5, t_off=2.5, angle=0.0):
    d = np.array([np.cos(angle), np.sin(angle)])
    return lambda t: F * d if t_on <= t < t_off else np.zeros(2)


def one_minus_cos(F=1.5, t_on=1.5, dur=1.0, angle=0.0):
    d = np.array([np.cos(angle), np.sin(angle)])

    def w(t):
        if t_on <= t < t_on + dur:
            return 0.5 * F * (1 - np.cos(2 * np.pi * (t - t_on) / dur)) * d
        return np.zeros(2)
    return w


def turbulent(mean=(0.6, 0.0), sigma=0.3, tau=0.5, T=8.0, seed=0, t_on=0.0):
    """Steady wind plus first-order (Gauss–Markov) turbulence, precomputed on a 5 ms grid."""
    rng = np.random.default_rng(seed)
    h = 0.005
    n = int(T / h) + 2
    v = np.zeros((n, 2))
    a = np.exp(-h / tau)
    for k in range(1, n):
        v[k] = a * v[k - 1] + sigma * np.sqrt(1 - a * a) * rng.normal(0, 1, 2)
    mean = np.asarray(mean, float)

    def w(t):
        if t < t_on:
            return np.zeros(2)
        k = min(int(t / h), n - 2)
        f = t / h - k
        return mean + (1 - f) * v[k] + f * v[k + 1]
    return w


def no_wind(t):
    return np.zeros(2)


@dataclass
class Trace:
    t: np.ndarray
    X: np.ndarray                 # true state at the control instants
    U: np.ndarray                 # commanded thrust
    W: np.ndarray                 # true wind force
    W_hat: np.ndarray             # estimated force (zeros without the estimator)
    solve_time: np.ndarray
    status: np.ndarray
    pred: list = field(default=None)          # MPC predictions (every step) for the animations
    metrics: dict = field(default=None)


def run(controller, x0, x_ref, T=5.0, pp: PlantParams = None, wind=None, noise: Noise = None,
        estimator=False, seed=0, keep_pred=False, ekf_kw=None, ref_fn=None):
    rng = np.random.default_rng(seed)
    wind = wind or no_wind
    noise = noise or Noise()
    plant = Plant(pp)
    x = plant.reset(np.asarray(x0, float))
    controller.reset(x)
    controller.set_reference(x_ref)
    ekf = DisturbanceEKF(DT, **(ekf_kw or {})) if estimator else None
    if ekf:
        ekf.reset(x)
    n = int(round(T / DT))
    X, U, W, Wh = np.zeros((n + 1, 6)), np.zeros((n, 2)), np.zeros((n + 1, 2)), np.zeros((n + 1, 2))
    st, ts, preds = np.zeros(n, int), np.zeros(n), []
    X[0], W[0] = x, wind(0.0)
    ys = []
    j_ekf = 0                                    # time index of the EKF estimate
    for k in range(n):
        t = k * DT
        if ref_fn is not None:
            controller.set_reference(ref_fn(t))
        ys.append(x + noise.sample(rng))
        j = max(0, k - noise.delay_steps)        # newest measurement available describes time j
        y = ys[j]
        if ekf:
            while j_ekf < j:
                ekf.predict(U[j_ekf])
                j_ekf += 1
            ekf.update(y)
            z = ekf.forward(U[j:k])
            xc, wc = z[:8], z[8:]
        else:
            xc, wc = y, None
        u = np.asarray(controller(xc, wc), float)
        st[k] = getattr(controller, "status", 0)
        ts[k] = getattr(controller, "solve_time", 0.0)
        if keep_pred and getattr(controller, "pred", None) is not None:
            preds.append(controller.pred.copy())
        U[k] = u
        x = plant.step(u, DT, t, wind)
        X[k + 1], W[k + 1] = x, wind(t + DT)
        Wh[k + 1] = wc if wc is not None else 0.0
    tr = Trace(np.arange(n + 1) * DT, X, U, W, Wh, ts, st, preds if keep_pred else None)
    tr.metrics = metrics(tr, x_ref)
    return tr


def metrics(tr: Trace, x_ref, obstacle=None):
    e = np.linalg.norm(tr.X[:, :2] - np.asarray(x_ref)[:2], axis=1)
    inside = e < POS_TOL
    hold = int(round(HOLD / DT))
    t_reach = None
    for k in range(len(e) - hold):
        if inside[k:k + hold].all():
            t_reach = float(tr.t[k])
            break
    m = {"t_reach": t_reach, "final_error": float(e[-1]), "max_tilt_deg": float(np.degrees(np.abs(tr.X[:, 2]).max())),
         "max_thrust": float(tr.U.max()), "min_thrust": float(tr.U.min()),
         "solve_time_max_ms": float(1000 * tr.solve_time.max()),
         "solve_time_p99_ms": float(1000 * np.percentile(tr.solve_time, 99)),
         "solve_time_median_ms": float(1000 * np.median(tr.solve_time)),
         "failures": int((tr.status != 0).sum()), "diverged": bool(not np.isfinite(tr.X).all() or e.max() > 20)}
    if obstacle is not None:
        ox, oy, r = obstacle
        m["min_obstacle_clearance"] = float((np.hypot(tr.X[:, 0] - ox, tr.X[:, 1] - oy) - r).min())
    return m
