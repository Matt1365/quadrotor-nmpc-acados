# Nonlinear MPC of a planar quadrotor with acados

[![tests](https://github.com/Matt1365/quadrotor-nmpc-acados/actions/workflows/tests.yml/badge.svg)](https://github.com/Matt1365/quadrotor-nmpc-acados/actions/workflows/tests.yml)

A planar quadrotor flies to a target 2.24 m away, through wind gusts and around a pole, under thrust and
pitch limits. The controller is a nonlinear model predictive controller generated with acados (real-time
iteration, 50 Hz, 1.2 s horizon). An extended Kalman filter estimates the unknown wind force and passes it to
the MPC, which removes the steady offset that plain MPC shows in wind. Every result is a closed-loop
simulation on a separate plant model with rotor lag, drag, model errors, sensor noise and delay, checked
against written requirements.

<p align="center"><img src="media/flight_there_and_back.gif" width="920"></p>

*There and back with a gust each way (1 N step out, 1.5 N “1 − cos” gust back). Left: the vehicle posed from
the simulated state, blue arrows are the rotor thrusts, red arrows the wind, purple the MPC prediction.
Right: position and reference, pitch, thrust, and the wind force against its estimate.*

## Results

| | LQR | NMPC | **NMPC + disturbance EKF** |
|---|---|---|---|
| Flight to the target 2.24 m away | diverges (pitch > 500°) | 1.14 s, pitch ≤ 30.2° | **1.14 s, pitch ≤ 30.3°** |
| 1 N gust in hover: offset at the end / largest deviation | 23.4 / 23.4 cm | 23.3 / 23.3 cm | **0.5 / 6.6 cm** |
| 1 N gust during the flight: offset at the end of the gust | – | 22.8 cm | **1.2 cm** |
| Turbulence + model errors: error after 5 s | – | 23.6 cm | **3.3 cm** |
| Monte Carlo, 150 flights: success | – | 5 % | **95 %** |

- **Real time:** with real-time iteration a solve takes 1.6 ms (median) and 4.3 ms (99th percentile)
  for a 60-step horizon, well inside the 20 ms control interval. Full SQP gives practically the same flight
  but needs up to 29 ms.
- **Constraints:** the thrusts stay within 0 to 4.77 N, and the pitch stays within 30° in the controller
  (soft constraint, 30.2° in closed loop). LQR, with the same weights, holds the pitch limit only for moves
  up to 0.75 m and loses the vehicle beyond 2 m. The MPC stays at the limit for any distance up to 3 m.
- **Obstacle:** with a soft keep-out constraint, the vehicle passes a pole with 4.9 cm to spare, even with
  the gust.
- **Wind limit:** the pitch limit caps the side force the vehicle can oppose at m g tan 30° ≈ 2.75 N.
  With the estimator the offset stays at 0.5 cm up to 2 N of gust; at 2.5 N it grows to 16 cm.
- **Monte Carlo:** mass ±15 %, inertia ±20 %, rotor time constant 10–40 ms (the controller assumes 20),
  thrust gain ±5 %, drag, turbulent wind up to 0.8 N, a gust up to 1.5 N in any direction, sensor noise and
  0 or 20 ms delay. Six of the seven failures with the estimator are pitch overshoots to 35–36° with rotor
  time constants of 36–39 ms. Without the estimator, the wind leaves a steady offset, and the 20 ms delay makes
  the vehicle flip in 39 of the 69 flights that have it.

| Gust: NMPC (left) and NMPC with disturbance estimate (right) | Around a pole with the MPC prediction |
|---|---|
| <img src="media/gust_nmpc_vs_offset_free.gif" width="520"> | <img src="media/flight_obstacle.gif" width="380"> |

| | |
|---|---|
| ![gust](results/figures/flight_gust.png) | ![hover gust](results/figures/hover_gust.png) |
| ![turbulence](results/figures/flight_turbulence.png) | ![obstacle](results/figures/flight_obstacle.png) |
| ![LQR vs NMPC](results/figures/lqr_vs_nmpc_step.png) | ![horizon](results/figures/horizon_study.png) |
| ![gust envelope](results/figures/gust_envelope.png) | ![monte carlo](results/figures/monte_carlo.png) |

The full requirement list is in [REQUIREMENTS.md](REQUIREMENTS.md) and is written by the code.

## Method

- **Model.** State (x, y, θ, ẋ, ẏ, θ̇, T1, T2): the rotors follow the thrust command with a 20 ms first-order
  lag. Parameter (wx, wy): an external force, zero unless estimated. Vehicle: m = 0.486 kg, L = 0.25 m,
  I = 0.00383 kg m². Each rotor can lift the whole vehicle (4.77 N).
- **NMPC (acados).** Multiple shooting with 60 intervals of 20 ms, explicit RK4, Gauss–Newton Hessian,
  HPIPM. Quadratic tracking cost. Terminal cost: the discrete LQR cost-to-go at hover. Thrust limits are
  hard bounds; pitch ≤ 30° and the obstacle keep-out circle are soft constraints with an exact L1 penalty.
  One SQP iteration per control step (real-time iteration), warm-started from the shifted previous solution.
- **Offset-free control.** An extended Kalman filter estimates the state, the rotor thrusts and the
  external force (a random walk) from noisy measurements. The force estimate is the MPC parameter.
  Delayed measurements are fused at their own time stamp and predicted to the present with the commands
  already sent.
- **Plant.** Written separately from the design model (rotation matrix, Newton–Euler, variable-step
  RK45). It adds what the controller does not know: rotor lag and thrust gain errors, drag, errors in mass
  and inertia, and wind. Without these errors it matches the design model to 6.5·10⁻⁹.
- **Baseline.** Discrete LQR about hover on the same model and weights, with thrust clipping.

## Repository

```
quadrotor/        params.py, model.py (CasADi and NumPy), plant.py, mpc.py (acados), estimator.py (EKF),
                  lqr.py, simulate.py (closed loop, wind models), viz.py (3D rendering)
scripts/          run_all.py (every result), make_media.py (animations)
results/          figures/ and data/ (summary.json, monte_carlo.csv, flights.npz)
media/            animations (MP4 and GIF) with the simulated data behind them (CSV)
report/           technical report (Word) and the script that builds it
tests/            unit tests (pytest); the acados tests are skipped when acados is not installed
```

```bash
# acados: build from source and install its Python interface
git clone https://github.com/acados/acados.git && cd acados && git submodule update --init --recursive
mkdir build && cd build && cmake .. && make install -j4 && cd .. && pip install -e interfaces/acados_template
export ACADOS_SOURCE_DIR=$PWD LD_LIBRARY_PATH=$PWD/lib      # DYLD_LIBRARY_PATH on macOS
cd /path/to/quadrotor-nmpc-acados
pip install -r requirements.txt
python scripts/run_all.py         # about 20 min with the animations; --quick, --no-video
pytest -q
```

## Report series

| Report | Repository | Topic |
|---|---|---|
| R1 | [pendulum-swingup-dp](https://github.com/Matt1365/pendulum-swingup-dp) | Global and local optimal control of a torque-limited pendulum |
| R2 | [acromonk-brachiation-trajopt](https://github.com/Matt1365/acromonk-brachiation-trajopt) | Brachiation of a two-link robot by trajectory optimisation |
| **R3** | quadrotor-nmpc-acados (this repository) | Nonlinear MPC of a planar quadrotor |

The technical report is [report/quadrotor_nmpc_report.docx](report/quadrotor_nmpc_report.docx).

## License

MIT, © 2026 Mahdi Asqarian. acados (BSD 2-Clause) and CasADi (LGPL) are used as installed libraries.
