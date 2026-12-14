"""First flights: NMPC to a target 2.24 m away with and without a 1 N gust, and LQR on the same task.
Usage: python scripts/fly.py"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from quadrotor.lqr import LQR                                     # noqa: E402
from quadrotor.mpc import MPCSettings, NMPC                       # noqa: E402
from quadrotor.params import TILT_MAX, U_MAX                      # noqa: E402
from quadrotor.simulate import SENSOR, run, step_gust             # noqa: E402
import matplotlib                                                 # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402

TARGET = np.array([2.0, 1.0, 0, 0, 0, 0])


def main():
    nmpc = NMPC(MPCSettings())
    tr = {"NMPC": run(nmpc, np.zeros(6), TARGET, T=5.0, noise=SENSOR),
          "NMPC, 1 N gust 1.5–2.5 s": run(nmpc, np.zeros(6), TARGET, T=5.0, noise=SENSOR, wind=step_gust(1.0, 1.5, 2.5)),
          "LQR": run(LQR(), np.zeros(6), TARGET, T=5.0, noise=SENSOR)}
    for k, v in tr.items():
        m = v.metrics
        print(f"{k:28s} reached {m['t_reach']} s, final error {100 * m['final_error']:.1f} cm, "
              f"max pitch {m['max_tilt_deg']:.1f}°, solve p99 {m['solve_time_p99_ms']:.1f} ms")
    cols = {"NMPC": "#e67e22", "NMPC, 1 N gust 1.5–2.5 s": "#c0392b", "LQR": "#7f8c8d"}
    fig, axs = plt.subplots(1, 4, figsize=(17, 4))
    for k, v in tr.items():
        ok = np.abs(v.X[:, :2]).max() < 4
        if ok:
            axs[0].plot(v.X[:, 0], v.X[:, 1], color=cols[k], lw=2, label=k)
            axs[1].plot(v.t, v.X[:, 0], color=cols[k], lw=1.8)
        axs[2].plot(v.t, np.clip(np.degrees(v.X[:, 2]), -90, 90), color=cols[k], lw=1.6, label=k)
        axs[3].step(v.t[:-1], v.U[:, 0], where="post", color=cols[k], lw=1.1)
    axs[0].plot(*TARGET[:2], "*", ms=15, color="k")
    axs[0].set(aspect="equal", xlabel="x [m]", ylabel="y [m]", title="Path (LQR diverges, not shown)")
    axs[1].axvspan(1.5, 2.5, color="#e74c3c", alpha=0.1)
    axs[1].set(xlabel="t [s]", ylabel="x [m]", title="Offset while the gust blows")
    axs[2].axhline(np.degrees(TILT_MAX), color="r", ls=":")
    axs[2].axhline(-np.degrees(TILT_MAX), color="r", ls=":")
    axs[2].set(xlabel="t [s]", ylabel="pitch [deg] (clipped at ±90)", title="Pitch")
    axs[3].axhline(U_MAX, color="r", ls=":")
    axs[3].set(xlabel="t [s]", ylabel="right rotor thrust [N]", title="Thrust")
    for a in axs:
        a.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.join(ROOT, "results", "figures"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "results", "figures", "first_flights.png"), dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    main()
