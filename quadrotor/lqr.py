"""Baseline: discrete LQR about hover at the target on the same model (rotor lag included), thrust
commands clipped to the limits."""
import numpy as np

from .mpc import Q_DEFAULT, R_DEFAULT, discrete_lqr, q_aug
from .params import DT, NOMINAL, TAU_MOTOR, U_MAX


class LQR:
    name = "LQR"

    def __init__(self, dt=DT, p=NOMINAL, Q=Q_DEFAULT, R=R_DEFAULT):
        _, _, _, self.K = discrete_lqr(p, dt, q_aug(Q) * dt, np.diag(R) * dt)
        self.p, self.dt = p, dt
        self.x_ref = np.zeros(6)
        self.pred = None
        self.solve_time = 0.0
        self.reset()

    def set_reference(self, x_ref):
        self.x_ref = np.asarray(x_ref, float)

    def reset(self, x=None):
        self.T_hat = np.full(2, self.p.u_hover)

    def __call__(self, x, w_hat=None):
        x = np.asarray(x, float)
        x = x if len(x) == 8 else np.concatenate([x, self.T_hat])
        ref = np.concatenate([self.x_ref[:6], np.full(2, self.p.u_hover)])
        u = np.clip(self.p.u_hover - self.K @ (x - ref), 0.0, U_MAX)
        a = np.exp(-self.dt / TAU_MOTOR)
        self.T_hat = a * self.T_hat + (1 - a) * u
        return u
