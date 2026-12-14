"""Animations rendered from the simulated flights (MP4 + GIF), with the data behind each one (CSV).
Called by run_all.py at the end."""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from quadrotor.params import DT                                          # noqa: E402
from quadrotor.viz import Scene, panel, spin_angles, write_video         # noqa: E402

MEDIA = os.path.join(ROOT, "media")
FPS = 25
STRIDE = int(round(1 / (FPS * DT)))                                      # 2: every second control step


def save_csv(tr, name):
    np.savetxt(os.path.join(MEDIA, name + "_data.csv"),
               np.column_stack([tr.t[:-1], tr.X[:-1], tr.U, tr.W[:-1], tr.W_hat[:-1]]), delimiter=",",
               fmt="%.6g", header="t_s,x_m,y_m,theta_rad,vx_m_s,vy_m_s,omega_rad_s,u_right_N,u_left_N,"
                                  "wind_x_N,wind_y_N,wind_x_est_N,wind_y_est_N", comments="")


def label(tr, k, title):
    w, wh = tr.W[k], tr.W_hat[k]
    s = f"{title}\nt = {tr.t[k]:4.2f} s   pitch {np.degrees(tr.X[k, 2]):+5.1f}°"
    if np.abs(tr.W).max() > 0:
        s += f"\nwind {w[0]:+.2f} N" + (f"   estimated {wh[0]:+.2f} N" if np.abs(tr.W_hat).max() > 0 else "")
    return s


def hero(tr, target):
    sc = Scene(size=(960, 720), target=target)
    sp = spin_angles(tr.U)
    frames = []
    ref_fn = (lambda t: target if t < 3.5 else np.zeros(6))
    for k in range(0, len(tr.U), STRIDE):
        img3 = sc.frame(tr.X[k], tr.U[k], sp[k], trail=tr.X[max(0, k - 150):k + 1], pred=tr.pred[k], wind=tr.W[k],
                        label=label(tr, k, "Nonlinear MPC with disturbance estimation"))
        img2 = panel(tr, k, ref_fn, (620, 720), "there and back, gust each way", ((1.5, 2.5), (4.8, 5.8)))
        frames.append(np.concatenate([img3, img2], axis=1))
    frames += [frames[-1]] * FPS
    write_video(frames, os.path.join(MEDIA, "flight_there_and_back"), FPS)
    save_csv(tr, "flight_there_and_back")


def side_by_side(tr_a, tr_b, target, la, lb, name):
    sc = Scene(size=(760, 560), target=target)
    sa, sb = spin_angles(tr_a.U), spin_angles(tr_b.U)
    frames = []
    for k in range(0, len(tr_a.U), STRIDE):
        a = sc.frame(tr_a.X[k], tr_a.U[k], sa[k], trail=tr_a.X[max(0, k - 150):k + 1], wind=tr_a.W[k],
                     label=label(tr_a, k, la))
        b = sc.frame(tr_b.X[k], tr_b.U[k], sb[k], trail=tr_b.X[max(0, k - 150):k + 1], wind=tr_b.W[k],
                     label=label(tr_b, k, lb))
        frames.append(np.concatenate([a, b], axis=1))
    frames += [frames[-1]] * FPS
    write_video(frames, os.path.join(MEDIA, name), FPS)
    save_csv(tr_a, name + "_left")
    save_csv(tr_b, name + "_right")


def obstacle(tr, obst, target):
    sc = Scene(size=(960, 640), target=target, obstacle=obst)
    sp = spin_angles(tr.U)
    frames = []
    for k in range(0, len(tr.U), STRIDE):
        frames.append(sc.frame(tr.X[k], tr.U[k], sp[k], trail=tr.X[:k + 1], pred=tr.pred[k], wind=tr.W[k],
                               label=label(tr, k, "Around a pole; purple: MPC prediction (1.2 s)")))
    frames += [frames[-1]] * FPS
    write_video(frames, os.path.join(MEDIA, "flight_obstacle"), FPS)
    save_csv(tr, "flight_obstacle")


def main(tr_hero, tr_hero_n, tr_o, tr_g, tr_ge, obst, target):
    os.makedirs(MEDIA, exist_ok=True)
    hero(tr_hero, target)
    side_by_side(tr_g, tr_ge, target, "NMPC: 1 N gust, no estimate", "NMPC with disturbance EKF",
                 "gust_nmpc_vs_offset_free")
    obstacle(tr_o, obst, target)


if __name__ == "__main__":
    # re-simulate the three flights exactly as run_all.py does (same seeds) and render them
    import run_all as R
    from quadrotor.mpc import MPCSettings, NMPC
    from quadrotor.simulate import SENSOR, one_minus_cos, run, step_gust
    nmpc = NMPC(MPCSettings())
    g = step_gust(**R.GUST)
    tr_g = run(nmpc, R.X0, R.TARGET, T=5.0, wind=g, noise=SENSOR)
    tr_ge = run(nmpc, R.X0, R.TARGET, T=5.0, wind=g, noise=SENSOR, estimator=True)
    nmpc_o = NMPC(MPCSettings(obstacle=R.OBSTACLE, margin=R.VEH_R + 0.05))
    tr_o = run(nmpc_o, R.X0, R.TARGET, T=4.0, noise=SENSOR, estimator=True, wind=step_gust(**R.GUST), keep_pred=True)
    wb = (lambda a, b: (lambda t: a(t) + b(t)))(step_gust(1.0, 1.5, 2.5),
                                                  one_minus_cos(F=1.5, t_on=4.8, dur=1.0, angle=np.pi))
    tr_h = run(nmpc, R.X0, R.TARGET, T=7.0, wind=wb, noise=SENSOR, estimator=True, keep_pred=True,
               ref_fn=lambda t: R.TARGET if t < 3.5 else R.X0)
    main(tr_h, None, tr_o, tr_g, tr_ge, R.OBSTACLE, R.TARGET)
