"""Extended Kalman filter on the state augmented with the external force, z = (x, T1, T2, wx, wy),
with the force modelled as a random walk. Its force estimate is passed to the MPC as the model
parameter, which removes the steady offset under wind (offset-free MPC). Measurements are time-stamped;
a delayed measurement is fused at its own time and the estimate is then predicted to the present with
the thrust commands sent since."""
import numpy as np

from .model import rk4
from .params import NOMINAL, Params


class DisturbanceEKF:
    def __init__(self, dt, p: Params = NOMINAL, q_w=1.0, q_x=1e-6, q_T=1e-3, r_pos=0.002, r_th=0.005,
                 r_vel=0.02, r_om=0.05):
        self.dt, self.p = dt, p
        self.Q = np.diag([q_x] * 6 + [q_T * dt] * 2 + [q_w * dt] * 2)   # w changes by ~sqrt(q_w dt) N per step
        self.R = np.diag(np.array([r_pos, r_pos, r_th, r_vel, r_vel, r_om]) ** 2)
        self.H = np.hstack([np.eye(6), np.zeros((6, 4))])
        self.reset(np.zeros(6))

    def reset(self, x0):
        self.z = np.concatenate([x0[:6], np.full(2, self.p.u_hover), np.zeros(2)])
        self.Pz = np.diag([1e-4] * 6 + [1e-2] * 2 + [1.0, 1.0])

    def _f(self, z, u):
        return np.concatenate([rk4(z[:8], u, self.dt, z[8:], self.p), z[8:]])

    def predict(self, u):
        F = np.zeros((10, 10))
        f0 = self._f(self.z, u)
        for i in range(10):
            dz = np.zeros(10)
            dz[i] = 1e-6
            F[:, i] = (self._f(self.z + dz, u) - f0) / 1e-6
        self.z = f0
        self.Pz = F @ self.Pz @ F.T + self.Q

    def update(self, y):
        S = self.H @ self.Pz @ self.H.T + self.R
        K = self.Pz @ self.H.T @ np.linalg.inv(S)
        self.z = self.z + K @ (y - self.H @ self.z)
        self.Pz = (np.eye(10) - K @ self.H) @ self.Pz

    def forward(self, us):
        """Estimate predicted over the commands us (delay compensation); the filter itself is unchanged."""
        z = self.z.copy()
        for u in us:
            z = self._f(z, u)
        return z

    @property
    def x(self):
        return self.z[:8].copy()

    @property
    def w(self):
        return self.z[8:].copy()
