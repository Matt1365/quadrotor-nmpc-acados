"""Design model of the planar quadrotor: CasADi expression for acados and the same dynamics in NumPy.

State x = (x, y, θ, ẋ, ẏ, θ̇, T1, T2): position, pitch, their rates and the thrusts the right and left
rotors produce; input u = (u1, u2) = commanded thrusts [N]; parameter p = (wx, wy) = external force [N]
(zero unless a disturbance estimate is supplied). The rotors follow the command with a first-order lag.

    m ẍ = −(T1 + T2) sin θ + wx
    m ÿ =  (T1 + T2) cos θ − m g + wy
    I θ̈ =  L (T1 − T2)
    τ Ṫi = ui − Ti
"""
import casadi as ca
import numpy as np

from .params import NOMINAL, TAU_MOTOR, Params


def acados_model(p: Params = NOMINAL, name="planar_quadrotor", tau=TAU_MOTOR):
    from acados_template import AcadosModel
    x = ca.SX.sym("x", 8)
    u = ca.SX.sym("u", 2)
    w = ca.SX.sym("w", 2)
    xdot = ca.SX.sym("xdot", 8)
    T = x[6] + x[7]
    f = ca.vertcat(x[3], x[4], x[5],
                   (-T * ca.sin(x[2]) + w[0]) / p.m,
                   (T * ca.cos(x[2]) + w[1]) / p.m - p.g,
                   p.L * (x[6] - x[7]) / p.I,
                   (u - x[6:8]) / tau)
    mdl = AcadosModel()
    mdl.name = name
    mdl.x, mdl.u, mdl.p, mdl.xdot = x, u, w, xdot
    mdl.f_expl_expr = f
    mdl.f_impl_expr = xdot - f
    return mdl


def f(x, u, w=(0.0, 0.0), p: Params = NOMINAL, tau=TAU_MOTOR):
    """8-state model (with rotor lag); a 6-state x is taken as thrust = command (no lag)."""
    if len(x) == 6:
        T1, T2, Td = u[0], u[1], None
    else:
        T1, T2 = x[6], x[7]
        Td = (np.asarray(u) - x[6:8]) / tau
    T = T1 + T2
    s, c = np.sin(x[2]), np.cos(x[2])
    d = [x[3], x[4], x[5], (-T * s + w[0]) / p.m, (T * c + w[1]) / p.m - p.g, p.L * (T1 - T2) / p.I]
    return np.array(d if Td is None else d + list(Td))


def rk4(x, u, dt, w=(0.0, 0.0), p: Params = NOMINAL, steps=1, tau=TAU_MOTOR):
    h = dt / steps
    for _ in range(steps):
        k1 = f(x, u, w, p, tau)
        k2 = f(x + h / 2 * k1, u, w, p, tau)
        k3 = f(x + h / 2 * k2, u, w, p, tau)
        k4 = f(x + h * k3, u, w, p, tau)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def linearise_hover(p: Params = NOMINAL, tau=TAU_MOTOR):
    """Continuous A, B of the 8-state model about hover (θ = 0, T1 = T2 = m g / 2)."""
    A = np.zeros((8, 8))
    A[0, 3] = A[1, 4] = A[2, 5] = 1.0
    A[3, 2] = -p.g
    A[4, 6] = A[4, 7] = 1 / p.m
    A[5, 6], A[5, 7] = p.L / p.I, -p.L / p.I
    A[6, 6] = A[7, 7] = -1 / tau
    B = np.zeros((8, 2))
    B[6, 0] = B[7, 1] = 1 / tau
    return A, B
