"""Reproduce every result: model check, flights with and without wind, offset-free MPC, obstacle,
horizon and solver studies, comparison with LQR, Monte Carlo, figures, animations and REQUIREMENTS.md.
Usage: python scripts/run_all.py [--quick] [--no-video]"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from quadrotor.lqr import LQR                                                          # noqa: E402
from quadrotor.model import rk4                                                        # noqa: E402
from quadrotor.mpc import MPCSettings, NMPC, Q_DEFAULT, R_DEFAULT                      # noqa: E402
from quadrotor.params import DT, NOMINAL, TILT_MAX, U_MAX                              # noqa: E402
from quadrotor.plant import Plant, PlantParams                                         # noqa: E402
from quadrotor.simulate import (SENSOR, Noise, metrics, one_minus_cos, run, step_gust,  # noqa: E402
                                turbulent)
import matplotlib                                                                      # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                        # noqa: E402

DATA = os.path.join(ROOT, "results", "data")
FIG = os.path.join(ROOT, "results", "figures")
X0 = np.zeros(6)
TARGET = np.array([2.0, 1.0, 0, 0, 0, 0])
VEH_R = 0.30                                    # radius of a disc around the vehicle (arm 0.25 m + rotor)
OBSTACLE = (1.0, 0.45, 0.15)                    # pole centre and radius [m]
GUST = dict(F=1.0, t_on=1.5, t_off=2.5)         # the gust of the reference tutorial
MISMATCH = PlantParams(m=NOMINAL.m * 1.10, I=NOMINAL.I * 1.15, tau_motor=0.03, thrust_gain=0.97, drag=0.10,
                       rot_drag=2e-4)
C = {"LQR": "#7f8c8d", "NMPC": "#e67e22", "NMPC + disturbance EKF": "#1f4e89", "NMPC (SQP)": "#8e44ad"}
TILT_REQ = 32.0                                 # closed-loop tilt requirement [deg] (30° in the controller)


def savefig(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=160, bbox_inches="tight")
    plt.close(fig)


def J(tr, ref):
    """Closed-loop cost with the MPC weights (per second of flight)."""
    e = tr.X[:-1] - ref
    du = tr.U - NOMINAL.u_hover
    return float(DT * (np.einsum("ij,j,ij->", e, np.array(Q_DEFAULT), e) + np.einsum("ij,j,ij->", du, np.array(R_DEFAULT), du)))


def flight_figure(traces, title, name, ref=TARGET, gust=None, obstacle=None, show_w=True):
    fig = plt.figure(figsize=(14, 7.2))
    gs = fig.add_gridspec(3, 3, width_ratios=[1.35, 1, 1])
    ax = fig.add_subplot(gs[:, 0])
    for lab, tr in traces.items():
        ax.plot(tr.X[:, 0], tr.X[:, 1], lw=2, color=C.get(lab.split(":")[0], None), label=lab)
    ax.plot(*X0[:2], "o", ms=9, color="#27ae60", label="start")
    ax.plot(*ref[:2], "*", ms=16, color="#c0392b", label="target")
    if obstacle:
        ax.add_patch(plt.Circle(obstacle[:2], obstacle[2], color="0.3"))
        ax.add_patch(plt.Circle(obstacle[:2], obstacle[2] + VEH_R, fill=False, ls="--", color="0.3", lw=1))
    ax.set(aspect="equal", xlabel="x [m]", ylabel="y [m]", title="Path")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    axs = [fig.add_subplot(gs[i, j]) for i in range(3) for j in (1, 2)]
    for lab, tr in traces.items():
        c = C.get(lab.split(":")[0], None)
        axs[0].plot(tr.t, tr.X[:, 0], color=c, lw=1.6)
        axs[0].plot(tr.t, tr.X[:, 1], color=c, lw=1.6, ls="--")
        axs[1].plot(tr.t, np.linalg.norm(tr.X[:, :2] - ref[:2], axis=1), color=c, lw=1.6)
        axs[2].plot(tr.t, np.degrees(tr.X[:, 2]), color=c, lw=1.6)
        axs[3].step(tr.t[:-1], tr.U[:, 0], where="post", color=c, lw=1.2)
        axs[3].step(tr.t[:-1], tr.U[:, 1], where="post", color=c, lw=1.2, ls="--")
        axs[4].plot(tr.t, tr.W[:, 0], color="k", lw=1.2)
        if show_w and np.abs(tr.W_hat).max() > 0:
            axs[4].plot(tr.t, tr.W_hat[:, 0], color=c, lw=1.4, label="estimated")
        if tr.solve_time.max() > 0:
            axs[5].semilogy(tr.t[:-1], 1000 * np.maximum(tr.solve_time, 1e-5), color=c, lw=1)
    axs[1].set_yscale("log")
    axs[1].axhline(0.05, color="g", ls=":", lw=1)
    axs[2].axhline(np.degrees(TILT_MAX), color="r", ls=":", lw=1)
    axs[2].axhline(-np.degrees(TILT_MAX), color="r", ls=":", lw=1)
    axs[3].axhline(U_MAX, color="r", ls=":", lw=1)
    axs[3].axhline(0, color="r", ls=":", lw=1)
    axs[5].axhline(1000 * DT, color="r", ls=":", lw=1)
    for a, t in zip(axs, ("x (solid), y (dashed) [m]", "distance to target [m]", "pitch θ [deg]",
                          "thrust u1 (solid), u2 (dashed) [N]", "wind force x [N] (black: true)", "solve time [ms]")):
        a.set_ylabel(t, fontsize=8)
        a.grid(alpha=0.3, which="both")
        if gust:
            a.axvspan(gust[0], gust[1], color="#e74c3c", alpha=0.08)
    axs[4].set_xlabel("t [s]")
    axs[5].set_xlabel("t [s]")
    fig.suptitle(title)
    fig.tight_layout()
    savefig(fig, name)


def main(quick=False, video=True):
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    S = {}
    t_all = time.time()
    # ------------------------------------------------------------------ model check
    pl = Plant()
    rng = np.random.default_rng(0)
    err = 0.0
    for _ in range(50):
        x = np.concatenate([rng.uniform(-1, 1, 2), rng.uniform(-0.6, 0.6, 1), rng.uniform(-2, 2, 3),
                            rng.uniform(0, U_MAX, 2)])
        u = rng.uniform(0, U_MAX, 2)
        pl.s = x.copy()
        pl.step(u, DT)
        err = max(err, np.abs(pl.s - rk4(x, u, DT, steps=40)).max())
    S["model_check_max_diff"] = float(err)

    nmpc = NMPC(MPCSettings())
    lqr = LQR()
    # ------------------------------------------------------------------ 1 nominal flight
    tr_n = run(nmpc, X0, TARGET, T=4.0, noise=SENSOR, keep_pred=True)
    nmpc.reset(X0)
    nmpc.set_reference(TARGET)
    nmpc(X0)
    first_plan = nmpc.pred.copy()
    tr_l = run(lqr, X0, TARGET, T=4.0, noise=SENSOR)
    S["nominal"] = {"NMPC": tr_n.metrics, "LQR": tr_l.metrics, "J_NMPC": J(tr_n, TARGET)}
    flight_figure({"NMPC": tr_n}, "Flight to a target 2.24 m away (no wind)", "flight_nominal.png", show_w=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(first_plan[:, 0], first_plan[:, 1], "--", color="0.5", lw=1.5, label="first prediction (1.2 s horizon)")
    ax.plot(tr_n.X[:, 0], tr_n.X[:, 1], color=C["NMPC"], lw=2, label="closed loop")
    for k in range(0, len(tr_n.t), 10):
        x, th = tr_n.X[k], tr_n.X[k, 2]
        d = 0.12 * np.array([np.cos(th), np.sin(th)])
        ax.plot([x[0] - d[0], x[0] + d[0]], [x[1] - d[1], x[1] + d[1]], color="k", lw=1.2)
    ax.plot(*TARGET[:2], "*", ms=14, color="#c0392b")
    ax.set(aspect="equal", xlabel="x [m]", ylabel="y [m]", title="Path with the body attitude every 0.2 s")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    savefig(fig, "flight_nominal_attitude.png")

    # ------------------------------------------------------------------ 2 gust of the tutorial during the flight
    g = step_gust(**GUST)
    tr_g = run(nmpc, X0, TARGET, T=5.0, wind=g, noise=SENSOR)
    tr_ge = run(nmpc, X0, TARGET, T=5.0, wind=g, noise=SENSOR, estimator=True)
    k_end = int(round(GUST["t_off"] / DT))
    S["gust_flight"] = {
        "NMPC": {**tr_g.metrics, "offset_end_of_gust_m": float(tr_g.X[k_end, 0] - TARGET[0])},
        "NMPC + disturbance EKF": {**tr_ge.metrics, "offset_end_of_gust_m": float(tr_ge.X[k_end, 0] - TARGET[0]),
                                   "w_hat_end_of_gust": tr_ge.W_hat[k_end].tolist()}}
    flight_figure({"NMPC": tr_g, "NMPC + disturbance EKF": tr_ge}, "Flight with a 1 N gust from 1.5 s to 2.5 s "
                  "(unknown to the controller)", "flight_gust.png", gust=(GUST["t_on"], GUST["t_off"]))

    # ------------------------------------------------------------------ 3 hover in a gust: all controllers
    hover = TARGET.copy()
    hov = {}
    for lab, ctrl, est in (("LQR", lqr, False), ("NMPC", nmpc, False), ("NMPC + disturbance EKF", nmpc, True)):
        hov[lab] = run(ctrl, hover, hover, T=4.0, wind=step_gust(1.0, 0.5, 2.5), noise=SENSOR, estimator=est)
    k1 = int(round(2.5 / DT))
    S["hover_gust"] = {lab: {"max_deviation_m": float(np.linalg.norm(tr.X[:, :2] - hover[:2], axis=1).max()),
                             "offset_end_of_gust_m": float(np.linalg.norm(tr.X[k1, :2] - hover[:2])),
                             "final_error_m": tr.metrics["final_error"]} for lab, tr in hov.items()}
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for lab, tr in hov.items():
        axs[0].plot(tr.t, 100 * (tr.X[:, 0] - hover[0]), color=C[lab], lw=1.8, label=lab)
        axs[1].plot(tr.t, np.degrees(tr.X[:, 2]), color=C[lab], lw=1.8)
        if lab.endswith("EKF"):
            axs[2].plot(tr.t, tr.W_hat[:, 0], color=C[lab], lw=1.8, label="estimate x")
            axs[2].plot(tr.t, tr.W_hat[:, 1], color=C[lab], lw=1.2, ls="--", label="estimate y")
    axs[2].plot(hov["LQR"].t, hov["LQR"].W[:, 0], "k", lw=1.2, label="true x")
    for a, t in zip(axs, ("x deviation [cm]", "pitch [deg]", "wind force [N]")):
        a.axvspan(0.5, 2.5, color="#e74c3c", alpha=0.08)
        a.set(xlabel="t [s]", ylabel=t)
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    axs[0].set_title("Hovering in a 1 N gust (0.5–2.5 s)")
    axs[2].set_title("Force estimated by the EKF")
    fig.tight_layout()
    savefig(fig, "hover_gust.png")
    # gust strength envelope
    Fs = (0.5, 1.0, 2.0) if quick else (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5)
    env = {lab: [] for lab in hov}
    for F in Fs:
        for lab, ctrl, est in (("LQR", lqr, False), ("NMPC", nmpc, False), ("NMPC + disturbance EKF", nmpc, True)):
            tr = run(ctrl, hover, hover, T=4.0, wind=step_gust(F, 0.5, 2.5), noise=SENSOR, estimator=est)
            env[lab].append((F, float(np.linalg.norm(tr.X[k1, :2] - hover[:2])),
                             float(np.linalg.norm(tr.X[:, :2] - hover[:2], axis=1).max()),
                             float(np.degrees(np.abs(tr.X[:, 2]).max()))))
    S["gust_envelope"] = env
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for lab, rows in env.items():
        r = np.array(rows)
        axs[0].plot(r[:, 0], 100 * r[:, 1], "o-", color=C[lab], label=lab)
        axs[1].plot(r[:, 0], 100 * r[:, 2], "o-", color=C[lab], label=lab)
    axs[0].axhline(2, color="g", ls=":", lw=1)
    axs[0].set(xlabel="gust force [N] (vehicle weight 4.77 N)", ylabel="offset at the end of the gust [cm]",
               yscale="log", title="Steady offset")
    axs[1].set(xlabel="gust force [N]", ylabel="largest deviation [cm]", title="Peak deviation")
    for a in axs:
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "gust_envelope.png")

    # ------------------------------------------------------------------ 4 turbulence and model errors
    wt = turbulent(mean=(0.6, -0.2), sigma=0.3, tau=0.5, T=6.0, seed=3)
    tr_t = run(nmpc, X0, TARGET, T=5.0, pp=MISMATCH, wind=wt, noise=SENSOR)
    tr_te = run(nmpc, X0, TARGET, T=5.0, pp=MISMATCH, wind=wt, noise=SENSOR, estimator=True)
    S["turbulence_mismatch"] = {"NMPC": tr_t.metrics, "NMPC + disturbance EKF": tr_te.metrics,
                                "plant": MISMATCH.__dict__}
    flight_figure({"NMPC": tr_t, "NMPC + disturbance EKF": tr_te},
                  "Turbulent wind (0.6 N mean) and model errors: mass +10 %, inertia +15 %, rotor lag 30 ms, "
                  "thrust −3 %, drag", "flight_turbulence.png")

    # ------------------------------------------------------------------ 5 obstacle
    nmpc_o = NMPC(MPCSettings(obstacle=OBSTACLE, margin=VEH_R + 0.05))
    tr_o = run(nmpc_o, X0, TARGET, T=4.0, noise=SENSOR, estimator=True, wind=step_gust(**GUST), keep_pred=True)
    tr_o.metrics = {**tr_o.metrics, **metrics(tr_o, TARGET, obstacle=OBSTACLE)}
    tr_o.metrics["min_vehicle_clearance"] = tr_o.metrics["min_obstacle_clearance"] - VEH_R
    S["obstacle"] = tr_o.metrics
    flight_figure({"NMPC + disturbance EKF": tr_o}, "Around a pole (dashed: keep-out circle for the vehicle "
                  "centre) with the 1 N gust", "flight_obstacle.png", obstacle=OBSTACLE,
                  gust=(GUST["t_on"], GUST["t_off"]))

    # ------------------------------------------------------------------ 6 horizon and solver study
    Ns = (10, 20, 40, 60) if quick else (10, 15, 20, 30, 45, 60, 90)
    hz = []
    for N in Ns:
        for rti in (True, False):
            if not rti and N not in (20, 60):
                continue
            c = nmpc if (N == 60 and rti) else NMPC(MPCSettings(N=N, rti=rti))
            tr = run(c, X0, TARGET, T=4.0, noise=SENSOR)
            hz.append({"N": N, "horizon_s": N * DT, "rti": rti, "J": J(tr, TARGET), **tr.metrics})
            print("horizon", hz[-1]["N"], rti, round(hz[-1]["J"], 3), hz[-1]["t_reach"],
                  round(hz[-1]["solve_time_p99_ms"], 2), flush=True)
    S["horizon"] = hz
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    r = [h for h in hz if h["rti"]]
    q = [h for h in hz if not h["rti"]]
    axs[0].plot([h["horizon_s"] for h in r], [h["J"] for h in r], "o-", color=C["NMPC"], label="RTI")
    axs[0].plot([h["horizon_s"] for h in q], [h["J"] for h in q], "s", color=C["NMPC (SQP)"], ms=9, label="SQP")
    axs[1].plot([h["horizon_s"] for h in r], [h["t_reach"] or np.nan for h in r], "o-", color=C["NMPC"])
    axs[2].plot([h["horizon_s"] for h in r], [h["solve_time_median_ms"] for h in r], "o-", color=C["NMPC"],
                label="RTI median")
    axs[2].plot([h["horizon_s"] for h in r], [h["solve_time_p99_ms"] for h in r], "o--", color=C["NMPC"],
                label="RTI 99th percentile")
    axs[2].plot([h["horizon_s"] for h in q], [h["solve_time_p99_ms"] for h in q], "s", color=C["NMPC (SQP)"],
                ms=9, label="SQP 99th percentile")
    axs[2].axhline(1000 * DT, color="r", ls=":", label="control interval")
    axs[2].set_yscale("log")
    for a, t in zip(axs, ("closed-loop cost", "time to target [s]", "solve time [ms]")):
        a.set(xlabel="prediction horizon [s]", ylabel=t)
        a.grid(alpha=0.3, which="both")
    axs[0].legend(fontsize=8)
    axs[2].legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "horizon_study.png")

    # ------------------------------------------------------------------ 7 LQR vs NMPC over the step size
    ds = (0.25, 0.75, 1.5, 2.5) if quick else (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0)
    dirn = TARGET[:2] / np.linalg.norm(TARGET[:2])
    sw = {"LQR": [], "NMPC": []}
    for d in ds:
        ref = np.concatenate([d * dirn, np.zeros(4)])
        for lab, c in (("LQR", lqr), ("NMPC", nmpc)):
            tr = run(c, X0, ref, T=5.0, noise=SENSOR)
            ok = tr.metrics["t_reach"] is not None and not tr.metrics["diverged"] and tr.metrics["max_tilt_deg"] <= TILT_REQ
            sw[lab].append({"d": d, "max_tilt_deg": min(tr.metrics["max_tilt_deg"], 999.0),
                            "t_reach": tr.metrics["t_reach"], "ok": bool(ok)})
    S["step_sweep"] = sw
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for lab, rows in sw.items():
        axs[0].plot([r["d"] for r in rows], [min(r["max_tilt_deg"], 180) for r in rows], "o-", color=C[lab], label=lab)
        axs[1].plot([r["d"] for r in rows], [r["t_reach"] if r["ok"] else np.nan for r in rows], "o-", color=C[lab],
                    label=lab)
        bad = [r for r in rows if not r["ok"]]
        axs[0].plot([r["d"] for r in bad], [min(r["max_tilt_deg"], 180) for r in bad], "x", color="r", ms=10, mew=2)
    axs[0].axhline(TILT_REQ, color="r", ls=":", lw=1)
    axs[0].set(xlabel="distance to the target [m]", ylabel="largest pitch [deg] (capped at 180)",
               title="Pitch limit (x: requirement not met)")
    axs[1].set(xlabel="distance to the target [m]", ylabel="time to target [s]", title="Time to target")
    for a in axs:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "lqr_vs_nmpc_step.png")

    # ------------------------------------------------------------------ 8 Monte Carlo
    n_mc = 40 if quick else 150
    rng = np.random.default_rng(11)
    draws = []
    for i in range(n_mc):
        pp = PlantParams(m=NOMINAL.m * rng.uniform(0.85, 1.15), I=NOMINAL.I * rng.uniform(0.8, 1.2),
                         tau_motor=rng.uniform(0.01, 0.04), thrust_gain=rng.uniform(0.95, 1.05),
                         drag=rng.uniform(0, 0.15), rot_drag=rng.uniform(0, 4e-4))
        a = rng.uniform(0, 2 * np.pi)
        wind = (turbulent(mean=rng.uniform(0, 0.8) * np.array([np.cos(a), np.sin(a)]), sigma=0.2,
                          tau=0.5, T=6.0, seed=int(rng.integers(1e9))),
                one_minus_cos(F=rng.uniform(0, 1.5), t_on=rng.uniform(0.5, 3.0), dur=rng.uniform(0.5, 1.5),
                              angle=rng.uniform(0, 2 * np.pi)))
        draws.append(dict(pp=pp, wind=(lambda w1, w2: (lambda t: w1(t) + w2(t)))(*wind),
                          noise=Noise(SENSOR.pos, SENSOR.th, SENSOR.vel, SENSOR.om, int(rng.integers(0, 2))),
                          x0=np.concatenate([rng.uniform(-0.1, 0.1, 2), rng.uniform(-0.05, 0.05, 1), np.zeros(3)]),
                          seed=int(rng.integers(1e9))))
    mc, rows = {}, []
    for lab, est in (("NMPC", False), ("NMPC + disturbance EKF", True)):
        res = []
        for i, d in enumerate(draws):
            tr = run(nmpc, d["x0"], TARGET, T=5.0, pp=d["pp"], wind=d["wind"], noise=d["noise"], estimator=est,
                     seed=d["seed"])
            m = tr.metrics
            ok = (m["t_reach"] is not None and m["t_reach"] <= 3.0 and m["final_error"] <= 0.05
                  and m["max_tilt_deg"] <= TILT_REQ + 3 and not m["diverged"])
            res.append({**m, "ok": bool(ok)})
            rows.append([int(est), d["pp"].m, d["pp"].I, d["pp"].tau_motor, d["pp"].thrust_gain, d["pp"].drag,
                         d["noise"].delay_steps, m["t_reach"] if m["t_reach"] is not None else np.nan,
                         m["final_error"], m["max_tilt_deg"], int(ok)])
        mc[lab] = res
        print("MC", lab, np.mean([r["ok"] for r in res]), flush=True)
    np.savetxt(os.path.join(DATA, "monte_carlo.csv"), np.array(rows, float), delimiter=",", fmt="%.6g",
               header="estimator,mass_kg,inertia,tau_motor_s,thrust_gain,drag,delay_steps,t_reach_s,final_error_m,"
                      "max_tilt_deg,success", comments="")
    S["monte_carlo"] = {lab: {"success": float(np.mean([r["ok"] for r in res])),
                              "final_error_median_mm": float(1000 * np.median([r["final_error"] for r in res])),
                              "final_error_p95_mm": float(1000 * np.percentile([r["final_error"] for r in res], 95)),
                              "t_reach_median_s": float(np.nanmedian([r["t_reach"] or np.nan for r in res])),
                              "max_tilt_deg": float(max(r["max_tilt_deg"] for r in res)),
                              "solve_time_p99_ms": float(np.percentile([r["solve_time_p99_ms"] for r in res], 99)),
                              "max_thrust": float(max(r["max_thrust"] for r in res)),
                              "min_thrust": float(min(r["min_thrust"] for r in res))} for lab, res in mc.items()}
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    masses = np.array([d["pp"].m for d in draws]) / NOMINAL.m - 1
    for lab, res in mc.items():
        axs[0].semilogy(100 * masses, [100 * max(r["final_error"], 1e-4) for r in res], "o", ms=3.5, color=C[lab],
                        label=f"{lab}: {100 * S['monte_carlo'][lab]['success']:.0f} % success")
        axs[1].hist([r["t_reach"] for r in res if r["t_reach"] is not None], bins=20, alpha=0.6, color=C[lab],
                    label=lab)
    axs[0].axhline(5, color="g", ls=":", lw=1)
    axs[0].set(xlabel="mass error [%]", ylabel="final position error [cm]",
               title=f"{n_mc} flights: model errors, wind, gusts, noise, delay")
    axs[1].set(xlabel="time to target [s]", ylabel="flights", title="Time to target")
    for a in axs:
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "monte_carlo.png")

    # ------------------------------------------------------------------ 9 there and back with gusts (animation)
    def ref_fn(t):
        return TARGET if t < 3.5 else X0

    wb = (lambda a, b: (lambda t: a(t) + b(t)))(step_gust(1.0, 1.5, 2.5),
                                                  one_minus_cos(F=1.5, t_on=4.8, dur=1.0, angle=np.pi))
    tr_hero = run(nmpc, X0, TARGET, T=7.0, wind=wb, noise=SENSOR, estimator=True, keep_pred=True, ref_fn=ref_fn)
    tr_hero_n = run(nmpc, X0, TARGET, T=7.0, wind=wb, noise=SENSOR, estimator=False, keep_pred=True, ref_fn=ref_fn)
    S["there_and_back"] = {"NMPC + disturbance EKF": metrics(tr_hero, X0), "NMPC": metrics(tr_hero_n, X0)}
    np.savez(os.path.join(DATA, "flights.npz"),
             **{f"{k}_{f}": getattr(v, f) for k, v in (("nominal", tr_n), ("gust", tr_g), ("gust_ekf", tr_ge),
                                                      ("turb", tr_t), ("turb_ekf", tr_te), ("obstacle", tr_o),
                                                      ("hero", tr_hero), ("hero_nmpc", tr_hero_n))
                for f in ("t", "X", "U", "W", "W_hat")})

    # ------------------------------------------------------------------ requirements
    reqs = []

    def add(rid, text, res):
        reqs.append({"id": rid, "requirement": text, "results": res})
    mcm = S["monte_carlo"]
    add("REQ-01", "Design model equals the independent plant without model errors (< 1e-6 over one interval)",
        {"50 random states and inputs": (S["model_check_max_diff"] < 1e-6, f"{S['model_check_max_diff']:.1e}")})
    allU = [tr_n.U, tr_g.U, tr_ge.U, tr_t.U, tr_te.U, tr_o.U, tr_hero.U]
    umin, umax = min(u.min() for u in allU), max(u.max() for u in allU)
    add("REQ-02", "Rotor thrust 0 ≤ u ≤ 4.77 N at all times",
        {"NMPC, all scenarios": (umin >= -1e-9 and umax <= U_MAX + 1e-9, f"{umin:.2f} … {umax:.2f} N"),
         "Monte Carlo": (mcm["NMPC + disturbance EKF"]["min_thrust"] >= -1e-9
                         and mcm["NMPC + disturbance EKF"]["max_thrust"] <= U_MAX + 1e-9, "within limits")})
    add("REQ-03", f"Pitch |θ| ≤ {TILT_REQ:.0f}° in closed loop (30° in the controller)",
        {"NMPC, nominal flight": (tr_n.metrics["max_tilt_deg"] <= TILT_REQ, f"{tr_n.metrics['max_tilt_deg']:.1f}°"),
         "LQR, nominal flight": (tr_l.metrics["max_tilt_deg"] <= TILT_REQ, f"{min(tr_l.metrics['max_tilt_deg'], 999):.0f}°")})
    add("REQ-04", "Reach a target 2.24 m away within 2 s (within 5 cm, held 0.5 s)",
        {"NMPC": (tr_n.metrics["t_reach"] is not None and tr_n.metrics["t_reach"] <= 2.0, f"{tr_n.metrics['t_reach']:.2f} s"),
         "LQR": (tr_l.metrics["t_reach"] is not None and tr_l.metrics["t_reach"] <= 2.0, "not reached (diverged)" if tr_l.metrics["t_reach"] is None else f"{tr_l.metrics['t_reach']:.2f} s")})
    rt = [h for h in hz if h["N"] == 60]
    add("REQ-05", "Real time: 99 % of the solves within the 20 ms control interval",
        {f"{'RTI' if h['rti'] else 'SQP'}, N = 60": (h["solve_time_p99_ms"] < 20, f"{h['solve_time_p99_ms']:.1f} ms")
         for h in rt})
    add("REQ-06", "1 N gust in hover: offset ≤ 2 cm at the end of the gust and deviation ≤ 10 cm",
        {lab: (v["offset_end_of_gust_m"] <= 0.02 and v["max_deviation_m"] <= 0.10,
               f"{100 * v['offset_end_of_gust_m']:.1f} / {100 * v['max_deviation_m']:.1f} cm")
         for lab, v in S["hover_gust"].items()})
    add("REQ-07", "Obstacle: the vehicle (0.30 m disc) never touches the pole",
        {"NMPC + EKF, with gust": (S["obstacle"]["min_vehicle_clearance"] > 0,
                                   f"{100 * S['obstacle']['min_vehicle_clearance']:.1f} cm")})
    add("REQ-08", "≥ 95 % success with model errors, turbulence, gusts, noise and delay (target within 3 s, "
                  "within 5 cm at the end)",
        {lab: (v["success"] >= 0.95, f"{100 * v['success']:.0f} %") for lab, v in mcm.items()})
    S["requirements"] = reqs
    S["run_time_s"] = time.time() - t_all
    with open(os.path.join(DATA, "summary.json"), "w") as f:
        json.dump(S, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    lines = ["# Requirements and verification", "",
             "Written by `scripts/run_all.py` from `results/data/summary.json`. Every result is a closed-loop "
             "simulation on the independent plant (variable-step RK45) with sensor noise; the controller runs "
             "at 50 Hz.", "", "| ID | Requirement | Case | Result | Status |", "|---|---|---|---|---|"]
    for r in reqs:
        for k, (ok, val) in r["results"].items():
            lines.append(f"| {r['id']} | {r['requirement']} | {k} | {val} | {'✅ pass' if ok else '❌ fail'} |")
    open(os.path.join(ROOT, "REQUIREMENTS.md"), "w").write("\n".join(lines) + "\n")
    print(json.dumps({k: S[k] for k in ("nominal", "gust_flight", "hover_gust", "obstacle", "monte_carlo")},
                     indent=1, default=str))
    if video:
        import make_media
        make_media.main(tr_hero, tr_hero_n, tr_o, tr_g, tr_ge, OBSTACLE, TARGET)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv, video="--no-video" not in sys.argv)
