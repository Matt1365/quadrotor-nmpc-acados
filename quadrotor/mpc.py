"""Nonlinear MPC with acados: multiple shooting, Gauss–Newton SQP (real-time iteration by default),
HPIPM. Terminal cost from the discrete LQR Riccati solution at hover; pitch limit and an optional circular
obstacle as soft constraints (exact L1 penalty), thrust limits as hard bounds."""
import os
import shutil
from dataclasses import dataclass, field

import casadi as ca
import numpy as np
from scipy.linalg import expm, solve_discrete_are

from .model import acados_model, linearise_hover
from .params import DT, NOMINAL, TAU_MOTOR, TILT_MAX, U_MAX, Params

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ROOT, "build")

Q_DEFAULT = (20.0, 20.0, 2.0, 1.0, 1.0, 0.1)
R_DEFAULT = (0.5, 0.5)


@dataclass
class MPCSettings:
    N: int = 60                         # shooting intervals
    dt: float = DT                      # interval [s]; horizon T = N dt
    Q: tuple = Q_DEFAULT
    R: tuple = R_DEFAULT
    rti: bool = True                    # SQP_RTI (one QP per step) or full SQP
    sqp_max_iter: int = 50
    tilt_max: float = TILT_MAX
    obstacle: tuple = None              # (ox, oy, radius) or None
    margin: float = 0.05                # extra clearance around the obstacle [m]
    soft_penalty: float = 1e4           # L1 weight on the slacks (exact penalty)
    params: Params = field(default=NOMINAL)
    name: str = None


def q_aug(Q):
    """State weight of the 8-state model: Q on (x, y, θ, ẋ, ẏ, θ̇), a small weight on the rotor thrusts."""
    return np.diag(list(Q) + [1e-3, 1e-3])


def discrete_lqr(p: Params, dt, Q, R):
    """Q: 8 x 8 (use q_aug). Returns the discretised model, the Riccati matrix and the gain."""
    A, B = linearise_hover(p)
    n = A.shape[0]
    M = expm(np.block([[A, B], [np.zeros((2, n + 2))]]) * dt)
    Ad, Bd = M[:n, :n], M[:n, n:]
    P = solve_discrete_are(Ad, Bd, Q, R)
    K = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    return Ad, Bd, P, K


class NMPC:
    def __init__(self, s: MPCSettings = None):
        from acados_template import AcadosOcp, AcadosOcpSolver
        s = s or MPCSettings()
        self.s = s
        p = s.params
        name = s.name or f"quad_N{s.N}_{'rti' if s.rti else 'sqp'}{'_obs' if s.obstacle else ''}"
        model = acados_model(p, name=name)
        ocp = AcadosOcp()
        ocp.model = model
        Q, R = np.diag(s.Q), np.diag(s.R)
        _, _, P, _ = discrete_lqr(p, s.dt, q_aug(s.Q) * s.dt, R * s.dt)   # acados weighs stage costs by dt
        self.P = P
        ocp.cost.cost_type = "NONLINEAR_LS"
        ocp.cost.cost_type_e = "NONLINEAR_LS"
        ocp.model.cost_y_expr = ca.vertcat(model.x[:6], model.u)
        ocp.model.cost_y_expr_e = model.x
        ocp.cost.W = np.block([[Q, np.zeros((6, 2))], [np.zeros((2, 6)), R]])
        ocp.cost.W_e = P                   # terminal cost = LQR cost-to-go at hover
        ocp.cost.yref = np.concatenate([np.zeros(6), np.full(2, p.u_hover)])
        ocp.cost.yref_e = np.concatenate([np.zeros(6), np.full(2, p.u_hover)])
        ocp.constraints.lbu = np.zeros(2)
        ocp.constraints.ubu = np.full(2, U_MAX)
        ocp.constraints.idxbu = np.array([0, 1])
        ocp.constraints.x0 = np.concatenate([np.zeros(6), np.full(2, p.u_hover)])
        # pitch limit, soft
        ocp.constraints.lbx = np.array([-s.tilt_max])
        ocp.constraints.ubx = np.array([s.tilt_max])
        ocp.constraints.idxbx = np.array([2])
        ocp.constraints.idxsbx = np.array([0])
        ns = 1
        if s.obstacle is not None:
            ox, oy, r = s.obstacle
            ocp.model.con_h_expr = (model.x[0] - ox) ** 2 + (model.x[1] - oy) ** 2 - (r + s.margin) ** 2
            ocp.constraints.lh = np.zeros(1)
            ocp.constraints.uh = np.array([1e6])
            ocp.constraints.idxsh = np.array([0])
            ns = 2
        z = np.zeros(ns)
        pen = np.full(ns, s.soft_penalty)
        ocp.cost.zl, ocp.cost.zu, ocp.cost.Zl, ocp.cost.Zu = pen, pen, z + 100.0, z + 100.0
        ocp.parameter_values = np.zeros(2)
        so = ocp.solver_options
        so.N_horizon = s.N
        so.tf = s.N * s.dt
        so.qp_solver = "PARTIAL_CONDENSING_HPIPM"
        so.hessian_approx = "GAUSS_NEWTON"
        so.integrator_type = "ERK"
        so.sim_method_num_stages = 4
        so.sim_method_num_steps = 1
        so.nlp_solver_type = "SQP_RTI" if s.rti else "SQP"
        so.nlp_solver_max_iter = s.sqp_max_iter
        so.qp_solver_warm_start = 1
        so.print_level = 0
        out = os.path.join(BUILD, name)
        shutil.rmtree(out, ignore_errors=True)
        os.makedirs(out, exist_ok=True)
        ocp.code_gen_options.code_export_directory = os.path.join(out, "c_generated_code")
        cwd = os.getcwd()
        os.chdir(out)
        try:
            self.solver = AcadosOcpSolver(ocp, json_file="ocp.json", verbose=False)
        finally:
            os.chdir(cwd)
        self.N, self.p = s.N, p
        self.name = "NMPC (RTI)" if s.rti else "NMPC (SQP)"
        self.x_ref = np.zeros(6)
        self.pred = None
        self.reset()

    def reset(self, x=None):
        x = np.zeros(6) if x is None else np.asarray(x, float)
        self.T_hat = np.full(2, self.p.u_hover)
        x = self._aug(x)
        for i in range(self.N + 1):
            self.solver.set(i, "x", x)
        for i in range(self.N):
            self.solver.set(i, "u", np.full(2, self.p.u_hover))
        self.first = True

    def set_reference(self, x_ref):
        self.x_ref = np.asarray(x_ref, float)
        y = np.concatenate([self.x_ref, np.full(2, self.p.u_hover)])
        for i in range(self.N):
            self.solver.set(i, "yref", y)
        self.solver.set(self.N, "yref", np.concatenate([self.x_ref[:6], np.full(2, self.p.u_hover)]))

    def _aug(self, x):
        x = np.asarray(x, float)
        return x if len(x) == 8 else np.concatenate([x, self.T_hat])

    def __call__(self, x, w_hat=None):
        """x: measured 6-state (the rotor thrusts are then taken from the controller's own lag model of
        its commands) or an estimated 8-state."""
        sol = self.solver
        x = self._aug(x)
        w = np.zeros(2) if w_hat is None else np.asarray(w_hat, float)
        for i in range(self.N + 1):
            sol.set(i, "p", w)
        if not self.first:                          # shift the previous solution as initial guess
            X = [sol.get(i, "x") for i in range(self.N + 1)]
            U = [sol.get(i, "u") for i in range(self.N)]
            for i in range(self.N):
                sol.set(i, "x", X[i + 1])
            for i in range(self.N - 1):
                sol.set(i, "u", U[i + 1])
        sol.set(0, "lbx", x)
        sol.set(0, "ubx", x)
        self.status = sol.solve()
        self.first = False
        self.solve_time = sol.get_stats("time_tot")
        self.sqp_iter = sol.get_stats("sqp_iter")
        self.pred = np.array([sol.get(i, "x")[:6] for i in range(self.N + 1)])
        u = sol.get(0, "u")
        a = np.exp(-self.s.dt / TAU_MOTOR)
        self.T_hat = a * self.T_hat + (1 - a) * u
        return u
