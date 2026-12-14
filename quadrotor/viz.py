"""3D rendering of simulated flights: a quadrotor model built from primitives, posed from the simulated
state; rotor thrust arrows from the commanded thrust; the MPC prediction; the wind force; the target and
obstacle. The motion is in the x–y plane (y up); the model has its two rotor pairs at ±L along x.
Every frame is a simulated state."""
import subprocess

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402

from .params import DT, NOMINAL, TILT_MAX, U_MAX    # noqa: E402

L = NOMINAL.L
DEPTH = 0.13                     # rotor offset across the plane of motion [m]
PROP_R = 0.095
CAM = [(1.0, -4.7, 1.3), (1.0, 0.0, 0.55), (0, 0, 1)]
ARROW_PER_N = 0.24 / NOMINAL.u_hover            # hover thrust draws a 0.24 m arrow


def _w(p):
    """World (x, y-up, depth) → render frame (X = x, Y = depth, Z = y)."""
    p = np.atleast_2d(p)
    return np.column_stack([p[:, 0], p[:, 2] if p.shape[1] > 2 else np.zeros(len(p)), p[:, 1]])


class QuadModel:
    def __init__(self, pv):
        self.pv = pv
        parts = []                                       # (mesh in body frame, colour, opacity, spins)
        hub = pv.Box(bounds=(-0.07, 0.07, -0.055, 0.055, -0.022, 0.022))
        parts.append((hub, "#2c3e50", 1.0, False))
        dome = pv.Sphere(radius=0.055, center=(0, 0, 0.02), theta_resolution=24, phi_resolution=12)
        dome = dome.clip("z", origin=(0, 0, 0.022), invert=False)
        parts.append((dome, "#e67e22", 1.0, False))
        cam = pv.Cylinder(center=(0.075, 0, -0.005), direction=(1, 0, 0), radius=0.012, height=0.02)
        parts.append((cam, "#111111", 1.0, False))
        self.rotors = []
        for sx in (1, -1):
            for sy in (1, -1):
                c = np.array([sx * L, sy * DEPTH, 0.0])
                arm = pv.Cylinder(center=c / 2, direction=c, radius=0.009, height=np.linalg.norm(c))
                parts.append((arm, "#34495e", 1.0, False))
                motor = pv.Cylinder(center=c + (0, 0, 0.015), direction=(0, 0, 1), radius=0.017, height=0.03)
                parts.append((motor, "#111111", 1.0, False))
                guard = pv.Disc(center=c + (0, 0, 0.034), inner=PROP_R, outer=PROP_R + 0.006, c_res=48)
                parts.append((guard, "#bdc3c7", 0.9, False))
                disc = pv.Disc(center=c + (0, 0, 0.034), inner=0.0, outer=PROP_R, c_res=48)
                parts.append((disc, "#95a5a6", 0.18, False))
                blade = pv.Box(bounds=(-PROP_R, PROP_R, -0.009, 0.009, -0.002, 0.002))
                self.rotors.append((c + (0, 0, 0.035), blade, sx * sy))
                leg = pv.Cylinder(center=c * 0.45 + (0, 0, -0.05), direction=(0, 0, 1), radius=0.004, height=0.06)
                parts.append((leg, "#7f8c8d", 1.0, False))
        self.parts = parts

    def add(self, pl, x, u, spin, opacity=1.0, thrust=True):
        """x: (x, y, θ, ...) world state; u: rotor thrusts (right, left) [N]; spin: blade angle [rad]."""
        pv = self.pv
        th = x[2]
        # body rotation in the render frame: pitch θ is a rotation about the render Y axis with sign −1
        c, s = np.cos(th), np.sin(th)
        R = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        p = _w([x[0], x[1], 0.0])[0]
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, p
        for mesh, col, op, _ in self.parts:
            pl.add_mesh(mesh.transform(T, inplace=False), color=col, opacity=op * opacity, smooth_shading=True,
                        specular=0.3)
        for (cen, blade, sgn) in self.rotors:
            a = sgn * spin
            Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            Tb = np.eye(4)
            Tb[:3, :3], Tb[:3, 3] = R @ Rz, R @ cen + p
            pl.add_mesh(blade.transform(Tb, inplace=False), color="#ecf0f1", opacity=opacity, smooth_shading=True)
        if thrust:
            up = R @ np.array([0, 0, 1.0])
            for side, ui in ((1, u[0]), (-1, u[1])):
                base = R @ np.array([side * L, 0, 0.04]) + p
                ln = max(ui * ARROW_PER_N, 1e-3)
                pl.add_mesh(pv.Arrow(start=base, direction=up, scale=ln, tip_length=0.25 / max(ln, 0.25) * 0.25,
                                     tip_radius=0.04, shaft_radius=0.015), color="#2f7fd4", opacity=0.9 * opacity)


class Scene:
    def __init__(self, size=(960, 640), xlim=(-0.9, 2.9), ylim=(-0.45, 1.6), obstacle=None, target=None,
                 start=(0.0, 0.0)):
        import pyvista as pv
        self.pv, self.size = pv, size
        self.quad = QuadModel(pv)
        self.xlim, self.ylim = xlim, ylim
        self.obstacle, self.target, self.start = obstacle, target, start

    def static(self, pl):
        pv = self.pv
        pl.set_background("#eef2f7", top="#c9d6e8")
        x0, x1 = self.xlim
        floor = pv.Plane(center=((x0 + x1) / 2, 0, self.ylim[0]), direction=(0, 0, 1), i_size=x1 - x0 + 1.5,
                         j_size=2.0, i_resolution=int((x1 - x0 + 1.5) / 0.25), j_resolution=8)
        pl.add_mesh(floor, color="#eef1f5", show_edges=True, edge_color="#c8d1dc", line_width=1, ambient=0.35)
        if self.target is not None:
            pl.add_mesh(pv.Sphere(radius=0.035, center=_w([self.target[0], self.target[1], 0])[0]),
                        color="#c0392b")
            pl.add_mesh(pv.Disc(center=_w([self.target[0], self.target[1], 0])[0], inner=0.05, outer=0.065,
                                normal=(0, 1, 0), c_res=40), color="#c0392b")
        pl.add_mesh(pv.Sphere(radius=0.03, center=_w([self.start[0], self.start[1], 0])[0]), color="#27ae60")
        if self.obstacle is not None:
            ox, oy, r = self.obstacle
            pl.add_mesh(pv.Cylinder(center=(ox, 0, (oy + self.ylim[0]) / 2), direction=(0, 0, 1), radius=r,
                                    height=oy - self.ylim[0] + 0.0), color="#7f8c8d", smooth_shading=True)
            pl.add_mesh(pv.Sphere(radius=r, center=(ox, 0, oy)), color="#7f8c8d", smooth_shading=True)

    def frame(self, x, u, spin, trail=None, pred=None, wind=None, w_hat=None, label=None, ghost=None):
        pv = self.pv
        pl = pv.Plotter(off_screen=True, window_size=self.size)
        self.static(pl)
        if trail is not None and len(trail) > 1:
            line = pv.lines_from_points(_w(np.column_stack([trail[:, 0], trail[:, 1], np.zeros(len(trail))])))
            line["age"] = np.linspace(0, 1, len(trail))
            pl.add_mesh(line, scalars="age", cmap="Oranges", clim=(-0.3, 1), line_width=4, show_scalar_bar=False)
        if pred is not None:
            pts = _w(np.column_stack([pred[:, 0], pred[:, 1], np.zeros(len(pred))]))
            pl.add_mesh(pv.lines_from_points(pts), color="#8e44ad", line_width=3)
            for q in pred[10::10]:
                pl.add_mesh(pv.Sphere(radius=0.014, center=_w([q[0], q[1], 0])[0]), color="#8e44ad")
        if ghost is not None:
            self.quad.add(pl, ghost, (0, 0), 0.0, opacity=0.18, thrust=False)
        self.quad.add(pl, x, u, spin)
        if wind is not None and np.linalg.norm(wind) > 0.02:
            F = np.asarray(wind)
            d = np.array([F[0], 0, F[1]]) / np.linalg.norm(F)
            ln = 0.35 * np.linalg.norm(F)
            for zz in np.linspace(self.ylim[0] + 0.3, self.ylim[1] - 0.15, 3):
                for xx in np.linspace(self.xlim[0] + 0.3, self.xlim[1] - 0.7, 4):
                    pl.add_mesh(pv.Arrow(start=(xx, 0.55, zz), direction=d, scale=ln, tip_radius=0.06,
                                         shaft_radius=0.02), color="#e74c3c", opacity=0.28)
        if label:
            pl.add_text(label, position="upper_left", font_size=10, color="#1b2a41")
        pl.camera_position = CAM
        pl.enable_anti_aliasing("ssaa")
        img = pl.screenshot(return_img=True)[:, :, :3]
        pl.close()
        return img


def spin_angles(U, dt=DT):
    """Blade angle from the thrust history (rotor speed ∝ sqrt(thrust)); slowed down for display."""
    w = 18.0 * np.sqrt(np.maximum(U.mean(axis=1), 0) / NOMINAL.u_hover)
    return np.concatenate([[0], np.cumsum(w * dt)])


def panel(tr, k, ref_fn, size, title, gust_spans=()):
    W, H = size
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    axs = [fig.add_axes([0.14, 0.77 - i * 0.235, 0.8, 0.18]) for i in range(4)]
    t = tr.t
    ref = np.array([ref_fn(tt)[:2] for tt in t])
    axs[0].plot(t, ref[:, 0], color="#1f4e89", ls=":", lw=1)
    axs[0].plot(t, ref[:, 1], color="#27ae60", ls=":", lw=1)
    axs[0].plot(t[:k + 1], tr.X[:k + 1, 0], color="#1f4e89", lw=1.6, label="x")
    axs[0].plot(t[:k + 1], tr.X[:k + 1, 1], color="#27ae60", lw=1.6, label="y")
    axs[0].set(ylabel="position [m]", title=title)
    axs[0].legend(fontsize=7, loc="center right", ncol=2)
    axs[1].plot(t[:k + 1], np.degrees(tr.X[:k + 1, 2]), color="#8e44ad", lw=1.6)
    axs[1].axhline(np.degrees(TILT_MAX), color="r", ls=":", lw=1)
    axs[1].axhline(-np.degrees(TILT_MAX), color="r", ls=":", lw=1)
    axs[1].set(ylabel="pitch [deg]", ylim=(-40, 40))
    kk = min(k, len(tr.U))
    axs[2].step(t[:kk], tr.U[:kk, 0], where="post", color="#e67e22", lw=1.2, label="right")
    axs[2].step(t[:kk], tr.U[:kk, 1], where="post", color="#1f4e89", lw=1.2, label="left")
    axs[2].axhline(U_MAX, color="r", ls=":", lw=1)
    axs[2].set(ylabel="thrust [N]", ylim=(-0.2, 5.1))
    axs[2].legend(fontsize=7, loc="upper right", ncol=2)
    axs[3].plot(t, tr.W[:, 0], color="0.6", lw=1, ls="--")
    axs[3].plot(t[:k + 1], tr.W[:k + 1, 0], color="k", lw=1.4, label="true")
    if np.abs(tr.W_hat).max() > 0:
        axs[3].plot(t[:k + 1], tr.W_hat[:k + 1, 0], color="#c0392b", lw=1.4, label="estimated")
    axs[3].set(ylabel="wind force x [N]", xlabel="t [s]", ylim=(-1.8, 1.8))
    axs[3].legend(fontsize=7, loc="upper right", ncol=2)
    for a in axs:
        a.set_xlim(0, t[-1])
        a.grid(alpha=0.3)
        for s0, s1 in gust_spans:
            a.axvspan(s0, s1, color="#e74c3c", alpha=0.08)
        a.axvline(t[k], color="0.4", lw=0.8)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    plt.close(fig)
    return img


def write_video(frames, out_base, fps):
    import imageio.v2 as imageio
    imageio.mimsave(out_base + ".mp4", frames, fps=fps, codec="libx264", quality=8, macro_block_size=1)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", out_base + ".mp4", "-vf",
                    f"fps={min(fps, 12)},scale=900:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160[p];"
                    "[b][p]paletteuse=dither=bayer:bayer_scale=4", out_base + ".gif"], check=True)
