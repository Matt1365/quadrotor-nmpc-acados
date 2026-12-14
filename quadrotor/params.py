"""Vehicle parameters and limits of the planar quadrotor (the values of the quadrotor model in
Tedrake's Underactuated Robotics notes)."""
from dataclasses import dataclass, replace

import numpy as np

G = 9.81


@dataclass(frozen=True)
class Params:
    m: float = 0.486          # mass [kg]
    L: float = 0.25           # rotor arm (centre to rotor) [m]
    I: float = 0.00383        # pitch moment of inertia [kg m^2]
    g: float = G

    @property
    def u_hover(self):        # thrust per rotor in hover [N]
        return self.m * self.g / 2

    def scaled(self, **kw):
        return replace(self, **kw)


NOMINAL = Params()
U_MAX = 2.0 * NOMINAL.u_hover            # each rotor can lift the whole vehicle: 4.77 N
TILT_MAX = np.radians(30.0)              # pitch limit [rad]
TAU_MOTOR = 0.02                         # rotor time constant assumed by the controller [s]
DT = 0.02                                # control interval = shooting interval [s] (50 Hz)
STATE_NAMES = ("x", "y", "θ", "ẋ", "ẏ", "θ̇")
