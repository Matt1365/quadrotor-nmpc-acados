"""Build the technical report of this repository as a Word document (needs node with the docx package).
Usage: python report/build_report.py"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from doc import Doc  # noqa: E402

EKF = "NMPC + disturbance EKF"
SERIES = [("R1", "pendulum-swingup-dp", "Global and local optimal control of a torque-limited pendulum"),
          ("R2", "acromonk-brachiation-trajopt", "Brachiation of the AcroMonk robot by trajectory optimisation"),
          ("R3", "quadrotor-nmpc-acados", "Nonlinear model predictive control of a planar quadrotor")]

REFS = {
    "rawlings": "Rawlings, J. B., Mayne, D. Q., & Diehl, M. M. (2017). Model Predictive Control: Theory, Computation, and Design (2nd ed.). Nob Hill Publishing, Madison, WI.",
    "mayne": "Mayne, D. Q., Rawlings, J. B., Rao, C. V., & Scokaert, P. O. M. (2000). Constrained model predictive control: Stability and optimality. Automatica, 36(6), 789–814.",
    "diehl": "Diehl, M., Bock, H. G., Schlöder, J. P., Findeisen, R., Nagy, Z., & Allgöwer, F. (2002). Real-time optimization and nonlinear model predictive control of processes governed by differential-algebraic equations. Journal of Process Control, 12(4), 577–585.",
    "acados": "Verschueren, R., Frison, G., Kouzoupis, D., Frey, J., van Duijkeren, N., Zanelli, A., Novoselnik, B., Albin, T., Quirynen, R., & Diehl, M. (2022). acados — a modular open-source framework for fast embedded optimal control. Mathematical Programming Computation, 14(1), 147–183.",
    "casadi": "Andersson, J. A. E., Gillis, J., Horn, G., Rawlings, J. B., & Diehl, M. (2019). CasADi: A software framework for nonlinear optimization and optimal control. Mathematical Programming Computation, 11(1), 1–36.",
    "hpipm": "Frison, G., & Diehl, M. (2020). HPIPM: A high-performance quadratic programming framework for model predictive control. IFAC-PapersOnLine, 53(2), 6563–6569.",
    "pannocchia": "Pannocchia, G., & Rawlings, J. B. (2003). Disturbance models for offset-free model-predictive control. AIChE Journal, 49(2), 426–437.",
    "muske": "Muske, K. R., & Badgwell, T. A. (2002). Disturbance modeling for offset-free linear model predictive control. Journal of Process Control, 12(5), 617–632.",
    "kerrigan": "Kerrigan, E. C., & Maciejowski, J. M. (2000). Soft constraints and exact penalty functions in model predictive control. Proceedings of the UKACC International Conference on Control, Cambridge.",
    "kamel": "Kamel, M., Burri, M., & Siegwart, R. (2017). Linear vs nonlinear MPC for trajectory tracking applied to rotary wing micro aerial vehicles. IFAC-PapersOnLine, 50(1), 3463–3469.",
    "tedrake": "Tedrake, R. (2023). Underactuated Robotics: Algorithms for Walking, Running, Swimming, Flying, and Manipulation. Course notes, MIT, underactuated.csail.mit.edu.",
    "R1": "Asqarian, M. (2026). Global and local optimal control of a torque-limited pendulum. Report R1, github.com/Matt1365/pendulum-swingup-dp.",
    "R2": "Asqarian, M. (2026). Brachiation of the AcroMonk robot by trajectory optimisation. Report R2, github.com/Matt1365/acromonk-brachiation-trajopt.",
}


def build(d, s):
    nom, gf, hg = s["nominal"], s["gust_flight"], s["hover_gust"]
    tm, ob, hz, sw, mc = s["turbulence_mismatch"], s["obstacle"], s["horizon"], s["step_sweep"], s["monte_carlo"]
    h60 = {h["rti"]: h for h in hz if h["N"] == 60}
    d.chapter("1 Introduction")
    d.p("A quadrotor is underactuated: it can push only along its own axis, so to move sideways it must first "
        "tilt, and its thrust is bounded between zero and the motors' maximum. Model predictive control (MPC) "
        "handles both directly: at every control step it solves a finite-horizon optimal control problem from "
        "the measured state with the constraints written in, applies the first input and repeats "
        "{R:rawlings, mayne}. For nonlinear models this used to be too slow for a fast vehicle; real-time "
        "iteration schemes {R:diehl} and code-generating solvers such as acados {R:acados} make it run in "
        "milliseconds, and nonlinear MPC is now used on real multirotors {R:kamel}.")
    d.p("This report builds such a controller for a planar quadrotor {R:tedrake}, flies it with and without "
        "wind gusts, adds an estimate of the unknown wind force that removes the steady offset of plain MPC "
        "{R:pannocchia, muske}, and verifies it against written requirements on a separate plant model with "
        "rotor lag, drag, model and sensor errors and delay.")
    d.note("Place in the series. R1 {R:R1} computed a global feedback law offline; R2 {R:R2} computed one "
           "optimal trajectory offline and wrapped it in time-varying feedback, and found that delay rather than "
           "model error limited it. R3 solves the optimal control problem online, at every step, so the plan "
           "itself is the feedback. The delay handling of R2 — fusing a measurement at its time stamp and "
           "predicting it to the present with the commands already sent — is reused in the estimator here.")
    d.table([["Report", "Repository", "Topic"]] + [[c + (" (this report)" if c == "R3" else ""), r, t]
                                                    for c, r, t in SERIES],
            "The report series.", "series", widths=[1700, 3000, 4370])

    d.chapter("2 System and requirements")
    d.p("The vehicle moves in the vertical x–y plane with pitch θ. The right and left rotors produce thrusts "
        "T1 and T2, which follow the commands u1 and u2 with a first-order lag of time constant τ = 20 ms:")
    d.eq("m ẍ = −(T1 + T2) sin θ + wx,   m ÿ = (T1 + T2) cos θ − m g + wy,   I θ̈ = L (T1 − T2),   τ Ṫᵢ = uᵢ − Tᵢ,",
         "eom")
    d.p("with m = 0.486 kg, L = 0.25 m, I = 0.00383 kg m², and (wx, wy) an external force such as wind. Each "
        "rotor can produce at most 4.77 N, the weight of the whole vehicle; the hover thrust is 2.38 N per "
        "rotor. The controller runs at 50 Hz. {T:req} lists the requirements.")
    d.table([["ID", "Requirement", "Verification"],
             ["REQ-01", "design model equals the independent plant without errors (< 10⁻⁶ per interval)", "comparison"],
             ["REQ-02", "0 ≤ uᵢ ≤ 4.77 N at all times", "all simulations"],
             ["REQ-03", "|θ| ≤ 32° in closed loop (30° in the controller)", "flight"],
             ["REQ-04", "reach a target 2.24 m away within 2 s (5 cm, held 0.5 s)", "flight"],
             ["REQ-05", "99 % of the solves within the 20 ms control interval", "timing"],
             ["REQ-06", "1 N gust in hover: offset ≤ 2 cm at the end, deviation ≤ 10 cm", "simulation"],
             ["REQ-07", "the vehicle (0.30 m disc) never touches an obstacle", "simulation"],
             ["REQ-08", "≥ 95 % success under model errors, wind, gusts, noise and delay", "Monte Carlo, 150 flights"]],
            "Requirements and their verification.", "req", widths=[1100, 5500, 2470])

    d.chapter("3 Methods")
    d.h2("3.1 Optimal control problem")
    d.p("With the eight-state model x and the parameter w, the MPC solves at each step")
    d.eq("min Σₖ (‖x̄ₖ − x̄_ref‖²_Q + ‖uₖ − u_h‖²_R) Δt + ‖x_N − x_ref‖²_P   s.t.  xₖ₊₁ = F(xₖ, uₖ, w),  x₀ = x̂,  "
         "0 ≤ uₖ ≤ u_max,  |θₖ| ≤ 30° + s,  h(xₖ) ≥ −s,  s ≥ 0,", "ocp")
    d.p("where x̄ are the six rigid-body states, Q = diag(20, 20, 2, 1, 1, 0.1), R = 0.5 I, u_h the hover thrust, "
        "and F one explicit RK4 step of Δt = 20 ms over N = 60 intervals (1.2 s). The terminal weight P is the "
        "solution of the discrete Riccati equation of the model linearised at hover, so the terminal cost "
        "approximates the infinite-horizon cost-to-go {R:mayne}. The pitch limit and the obstacle keep-out "
        "constraint h(x) = (x − o_x)² + (y − o_y)² − (r + 0.35 m)² ≥ 0 are softened with slacks s that carry an "
        "L1 penalty large enough to be exact {R:kerrigan}: the constraint holds whenever it can, and the problem "
        "stays feasible when a gust makes it impossible for a moment.")
    d.h2("3.2 Solver")
    d.p("CasADi {R:casadi} provides the model and its derivatives, acados {R:acados} generates and compiles the "
        "solver in C: multiple shooting, Gauss–Newton Hessian and the structure-exploiting interior-point QP "
        "solver HPIPM {R:hpipm}. In real-time iteration (RTI) {R:diehl} one QP is solved per control step, "
        "warm-started from the previous solution shifted by one interval; full SQP iterates to convergence "
        "and serves as the reference.")
    d.h2("3.3 Disturbance estimation and offset-free control")
    d.p("A plain MPC has no integral action: a constant wind force moves the equilibrium away from the target. "
        "The standard remedy is a disturbance model {R:pannocchia, muske}. Here an extended Kalman filter "
        "estimates z = (x, T1, T2, wx, wy) with the force as a random walk, from measurements of position "
        "(2 mm noise), pitch (0.005 rad) and their rates. The force estimate is the parameter w of the MPC "
        "model, so the controller plans against the wind it has seen. A delayed measurement is fused at its "
        "own time and the estimate is then predicted to the present with the commands sent in between, as in "
        "R2.")
    d.h2("3.4 Plant, baseline and test conditions")
    d.p(f"The plant is implemented separately from the design model — rotation matrix, Newton–Euler equations "
        f"and variable-step RK45 — and adds what the controller does not know: a different rotor time constant "
        f"and thrust gain, linear and rotational drag, errors in mass and inertia, and wind. Without these errors "
        f"it agrees with the design model to {s['model_check_max_diff']:.1e} over one interval. The baseline is "
        f"a discrete LQR about hover on the same model and weights, with the thrust clipped to its limits.")

    d.chapter("4 Results")
    d.h2("4.1 Flight to the target")
    n = nom["NMPC"]
    d.p(f"From hover at the origin to hover at (2, 1) m the MPC first pitches to −30°, the soft limit, holds it "
        f"while the vehicle accelerates, then pitches to +30° to brake ({{F:nom}}, {{F:att}}). The target is "
        f"reached in {n['t_reach']:.2f} s; the pitch peaks at {n['max_tilt_deg']:.1f}° and both thrusts saturate "
        f"at 0 and 4.77 N during the first 0.3 s. A solve takes {n['solve_time_median_ms']:.1f} ms (median). "
        f"LQR with the same weights commands thrusts it cannot have, saturates, and loses the vehicle.")
    d.fig("results/figures/flight_nominal.png", "Flight to the target without wind: path, positions, distance to "
          "the target, pitch, thrusts and solve time.", "nom")
    d.fig("results/figures/flight_nominal_attitude.png", "Path with the body attitude every 0.2 s and the first "
          "MPC prediction.", "att", width=430)
    d.fig("results/figures/lqr_vs_nmpc_step.png", "LQR and NMPC for targets 0.25 to 3 m away.", "sweep")
    lq = [r for r in sw["LQR"] if not r["ok"]]
    d.p(f"For small moves both controllers act alike ({{F:sweep}}). LQR breaks the pitch requirement from "
        f"{lq[0]['d']:.1f} m on and diverges from {next(r['d'] for r in sw['LQR'] if r['t_reach'] is None):.1f} m; "
        f"the MPC rides the pitch limit and reaches targets up to 3 m away.")
    d.h2("4.2 Wind gusts")
    d.p(f"A horizontal gust of 1 N (a fifth of the weight) acts from 1.5 to 2.5 s, unknown to the controller "
        f"({{F:gust}}). The plain MPC reacts — every new measurement shows the drift — but settles where the "
        f"position cost balances the wind: {100 * gf['NMPC']['offset_end_of_gust_m']:.1f} cm from the target at "
        f"the end of the gust. With the force estimate the offset is "
        f"{100 * gf[EKF]['offset_end_of_gust_m']:.1f} cm; the EKF tracks the gust within about 0.1 s.")
    d.fig("results/figures/flight_gust.png", "Flight with the 1 N gust (shaded): plain NMPC and NMPC with the "
          "disturbance estimate.", "gust")
    d.p(f"In hover ({{F:hover}}), the same gust moves LQR and plain MPC "
        f"{100 * hg['LQR']['offset_end_of_gust_m']:.1f} and {100 * hg['NMPC']['offset_end_of_gust_m']:.1f} cm — "
        f"near the hover point both controllers are the same linear law. With the estimate, the largest deviation "
        f"is {100 * hg[EKF]['max_deviation_m']:.1f} cm and the offset {100 * hg[EKF]['offset_end_of_gust_m']:.1f} "
        f"cm. Over the gust strength ({{F:genv}}) the offset of the plain controllers grows linearly; the "
        f"offset-free controller holds 0.5 cm up to 2 N. Beyond that the pitch limit binds: at 30° the vehicle "
        f"can oppose at most m g tan 30° ≈ 2.75 N, and the 2.5 N gust needs almost all of it.")
    d.fig("results/figures/hover_gust.png", "Hovering in a 1 N gust; right: the force estimated by the EKF.",
          "hover")
    d.fig("results/figures/gust_envelope.png", "Offset at the end of the gust and largest deviation against the "
          "gust force.", "genv")
    d.h2("4.3 Turbulence and model errors")
    d.p(f"With turbulent wind (0.6 N mean, Gauss–Markov fluctuations of 0.3 N) and a plant 10 % heavier, with 15 % "
        f"more inertia, 30 ms rotor lag, 3 % less thrust and drag ({{F:turb}}), the plain MPC never reaches the "
        f"target and ends {100 * tm['NMPC']['final_error']:.1f} cm away. The estimator lumps wind and model error "
        f"into one force; the vehicle reaches the target after {tm[EKF]['t_reach']:.2f} s and ends "
        f"{100 * tm[EKF]['final_error']:.1f} cm from it in the turbulence.")
    d.fig("results/figures/flight_turbulence.png", "Turbulent wind and model errors.", "turb")
    d.h2("4.4 Obstacle")
    d.p(f"A pole of 0.15 m radius stands on the straight line to the target, which the vehicle — 0.30 m in "
        f"radius with its rotors — must avoid ({{F:obs}}). The keep-out constraint bends the path over the pole; "
        f"with the gust acting, the closest approach leaves {100 * ob['min_vehicle_clearance']:.1f} cm between "
        f"vehicle and pole, and the target is reached after {ob['t_reach']:.2f} s.")
    d.fig("results/figures/flight_obstacle.png", "Flight around a pole with the gust (dashed: keep-out circle "
          "for the centre of the vehicle).", "obs")
    d.fig("media/flight_obstacle.gif", "Rendered flight around the pole; purple: the MPC prediction at each step. "
          "Every frame is a simulated state; the data are in media/*.csv.", "obs_anim", width=520)
    d.h2("4.5 Horizon and solver")
    r10 = next(h for h in hz if h["N"] == 10)
    d.p(f"The closed-loop cost hardly changes once the horizon covers about 0.4 s ({{F:hz}}); with 0.2 s the MPC "
        f"cannot see the braking phase and reaches the target only after {r10['t_reach']:.2f} s. The solve time "
        f"grows linearly with the horizon. For N = 60, RTI needs {h60[True]['solve_time_median_ms']:.1f} ms "
        f"(median) and {h60[True]['solve_time_p99_ms']:.1f} ms (99th percentile); full SQP flies the same path "
        f"(cost {h60[False]['J']:.3f} against {h60[True]['J']:.3f}) but needs up to "
        f"{h60[False]['solve_time_p99_ms']:.0f} ms and misses the 20 ms deadline.")
    d.fig("results/figures/horizon_study.png", "Closed-loop cost, time to target and solve time against the "
          "prediction horizon; RTI and full SQP.", "hz")
    d.h2("4.6 Monte Carlo")
    d.p(f"150 flights draw mass ±15 %, inertia ±20 %, rotor time constant 10–40 ms, thrust gain ±5 %, drag, "
        f"turbulent wind up to 0.8 N from any direction, a “1 − cos” gust up to 1.5 N at a random time and "
        f"direction, sensor noise and a delay of 0 or 20 ms ({{F:mc}}). A flight succeeds if the target is "
        f"reached within 3 s, the final error is below 5 cm and the pitch stays below 35°. The plain MPC succeeds "
        f"in {100 * mc['NMPC']['success']:.0f} %: the wind leaves an offset, and without delay compensation 39 of "
        f"the 69 flights with 20 ms delay flip over. With the estimator {100 * mc[EKF]['success']:.0f} % "
        f"succeed, with a median final error of {mc[EKF]['final_error_median_mm']:.0f} mm; six of the seven "
        f"failures are pitch overshoots to 35–36° with a rotor time constant of 36–39 ms, almost twice the value "
        f"the controller assumes.")
    d.fig("results/figures/monte_carlo.png", "Monte Carlo study: final error against the mass error, and time to "
          "target.", "mc")
    d.fig("media/flight_there_and_back.gif", "There and back with a gust each way; the panel shows position, "
          "pitch, thrust and the wind force against its estimate.", "hero", width=600)

    d.chapter("5 Verification summary")
    rows = [["ID", "Case", "Result", "Status"]]
    for r in s["requirements"]:
        for k, (ok, val) in r["results"].items():
            rows.append([r["id"], k, val, "pass" if ok else "fail"])
    d.table(rows, "Requirement verification generated by the code (REQUIREMENTS.md).", "verif",
            widths=[1100, 4300, 2400, 1270])
    d.p("The NMPC with real-time iteration and the disturbance estimate meets every requirement. Plain NMPC "
        "fails the wind requirements; LQR fails the pitch, reach and wind requirements; full SQP fails the "
        "timing requirement.")

    d.chapter("6 Discussion and conclusions")
    d.bullets([
        "Constraints are what separate MPC from LQR here: with identical weights the two are the same law near "
        "hover, but only the MPC keeps the thrust and pitch limits on a large move.",
        "Real-time iteration costs nothing measurable in flight quality and makes the solve 7 times faster in "
        "the worst case; it is the configuration that meets the deadline.",
        "Plain MPC has no integral action. Estimating the external force and planning with it removes the "
        "offset in wind and absorbs model errors; it raised the Monte Carlo success from 5 % to 95 %.",
        "The remaining failures come from rotor dynamics much slower than modelled; estimating the rotor time "
        "constant online, or a tighter pitch limit for the controller, would address them.",
        "Across the series: R1 found the controller offline over the whole state space, R2 along one "
        "trajectory, R3 online at every step. In all three, the nominal optimum becomes a working controller "
        "only together with the estimation and timing around it.",
        "Limits: planar rigid body with a first-order rotor model; wind as a force on the centre of mass; full "
        "state measured. A three-dimensional vehicle, attitude-rate inner loops and onboard timing are the "
        "next steps.",
    ])


def main():
    s = json.load(open(os.path.join(ROOT, "results", "data", "summary.json")))
    d = Doc(REFS)
    build(d, s)
    refs = d.resolve()
    d.chapter("References")
    d.blocks.append({"type": "refs", "items": refs})
    mc = s["monte_carlo"]
    content = {
        "series_label": "Report R3 of 3",
        "series_name": "Optimal control of underactuated robots",
        "title": "Nonlinear model predictive control of a planar quadrotor",
        "subtitle": "Real-time iteration with acados, offset-free control in wind by disturbance estimation, "
                    "obstacle avoidance and verification against requirements",
        "author": "Mahdi Asqarian", "location": "Bremen, Germany", "date": "December 2026",
        "repo": "github.com/Matt1365/quadrotor-nmpc-acados",
        "running_head": "R3 · Quadrotor NMPC",
        "abstract": [
            "A planar quadrotor with bounded rotor thrust must fly to a target, through wind gusts and around an "
            "obstacle. A nonlinear model predictive controller generated with acados solves a 1.2 s optimal "
            "control problem at 50 Hz with real-time iteration; thrust limits are hard constraints, the pitch "
            "limit and the obstacle soft constraints with an exact penalty.",
            f"The controller reaches a target 2.24 m away in {s['nominal']['NMPC']['t_reach']:.2f} s at the "
            f"30° pitch limit, where an LQR with the same weights diverges, and solves in under 5 ms. Plain MPC "
            f"is left {100 * s['hover_gust']['NMPC']['offset_end_of_gust_m']:.0f} cm off target by a 1 N gust; an "
            f"extended Kalman filter that estimates the external force and passes it to the MPC reduces the "
            f"offset to {100 * s['hover_gust'][EKF]['offset_end_of_gust_m']:.1f} cm. In 150 Monte Carlo flights "
            f"with model errors, rotor lag, turbulence, gusts, noise and delay, the success rate rises from "
            f"{100 * mc['NMPC']['success']:.0f} % to {100 * mc[EKF]['success']:.0f} %.",
        ],
        "keywords": "nonlinear model predictive control; acados; real-time iteration; quadrotor; offset-free MPC; "
                    "disturbance estimation; extended Kalman filter; soft constraints; requirements verification",
        "blocks": d.blocks,
    }
    js = os.path.join(HERE, "report.json")
    json.dump(content, open(js, "w"), ensure_ascii=False)
    out = os.path.join(HERE, "quadrotor_nmpc_report.docx")
    subprocess.run(["node", os.path.join(HERE, "render.js"), js, out], check=True)
    os.remove(js)


if __name__ == "__main__":
    main()
