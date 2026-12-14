"""Simulation plant, written independently of the design model (rotation matrix and Newton–Euler form,
variable-step Runge–Kutta 4(5)). It adds what the controller does not know: rotor thrust lag, a thrust
gain error, linear aerodynamic drag, errors in mass and inertia, and an external wind force.

Plant state: (x, y, θ, ẋ, ẏ, θ̇, T1, T2) with T1, T2 the thrusts the rotors actually produce."""
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .params import G, NOMINAL, TAU_MOTOR


@dataclass
class PlantParams:
    m: float = NOMINAL.m
    L: float = NOMINAL.L
    I: float = NOMINAL.I
    tau_motor: float = TAU_MOTOR  # rotor time constant [s] (0: thrust follows the command at once)
    thrust_gain: float = 1.0      # produced / commanded thrust
    drag: float = 0.0             # linear drag coefficient [N s/m]
    rot_drag: float = 0.0         # rotational damping [N m s]


class Plant:
    def __init__(self, pp: PlantParams = None):
        self.pp = pp or PlantParams()
        self.s = np.zeros(8)

    def reset(self, x0):
        self.s = np.concatenate([x0, np.full(2, self.pp.m * G / 2)])
        return self.state

    @property
    def state(self):
        return self.s[:6].copy()

    @property
    def thrust(self):
        return self.s[6:].copy()

    def rhs(self, t, s, cmd, wind):
        pp = self.pp
        th, v, om, T = s[2], s[3:5], s[5], s[6:]
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        F = R @ np.array([0.0, T.sum()]) + wind(t) - pp.drag * v + np.array([0.0, -pp.m * G])
        M = pp.L * (T[0] - T[1]) - pp.rot_drag * om
        if pp.tau_motor > 0:
            Td = (pp.thrust_gain * cmd - T) / pp.tau_motor
        else:
            Td = np.zeros(2)
        return np.concatenate([[v[0], v[1], om], F / pp.m, [M / pp.I], Td])

    def step(self, cmd, dt, t0=0.0, wind=None):
        """Hold the command for dt; wind(t) is the external force [N] in world axes."""
        cmd = np.asarray(cmd, float)
        wind = wind or (lambda t: np.zeros(2))
        if self.pp.tau_motor <= 0:
            self.s[6:] = self.pp.thrust_gain * cmd
        sol = solve_ivp(self.rhs, (t0, t0 + dt), self.s, args=(cmd, wind), rtol=1e-8, atol=1e-10,
                        method="RK45", max_step=dt / 4)
        self.s = sol.y[:, -1]
        if self.pp.tau_motor <= 0:
            self.s[6:] = self.pp.thrust_gain * cmd
        return self.state
