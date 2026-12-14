# Nonlinear MPC of a planar quadrotor with acados

A planar quadrotor flies from hover to a target 2.24 m away under thrust and pitch limits. The controller is
a nonlinear model predictive controller generated with acados (real-time iteration, 50 Hz, 1.2 s horizon),
tested on a separate plant model with rotor lag and sensor noise, with and without a wind gust.

![first flights](results/figures/first_flights.png)

## First results

- **Flight to the target:** reached in 1.14 s. The pitch rides the 30° limit (soft constraint) and the
  rotor thrusts stay within 0 to 4.77 N. A solve takes under 4 ms (99th percentile), inside the 20 ms
  control interval.
- **LQR on the same task:** with the same weights it commands thrusts it cannot have, saturates and
  loses the vehicle.
- **1 N gust from 1.5 to 2.5 s, unknown to the controller:** the MPC reacts at once but settles about
  22 cm off the target while the gust blows. It has no integral action, so a steady force shifts its
  equilibrium.

## Method

- **Model.** State (x, y, θ, ẋ, ẏ, θ̇, T1, T2): the rotors follow the thrust command with a 20 ms first-order
  lag. Parameter (wx, wy): an external force. Vehicle: m = 0.486 kg, L = 0.25 m, I = 0.00383 kg m².
- **NMPC.** Built with acados: multiple shooting, 60 × 20 ms, explicit RK4, Gauss–Newton Hessian,
  HPIPM, one SQP iteration per step. Terminal cost: the LQR cost-to-go at hover. Thrust limits are hard
  bounds; the pitch limit is a soft constraint with an exact L1 penalty.
- **Plant.** Written separately from the design model (Newton–Euler, variable-step RK45), with rotor
  lag, drag, model errors and wind as an external force.

```bash
# acados: build from source and install its Python interface
git clone https://github.com/acados/acados.git && cd acados && git submodule update --init --recursive
mkdir build && cd build && cmake .. && make install -j4 && cd .. && pip install -e interfaces/acados_template
export ACADOS_SOURCE_DIR=$PWD LD_LIBRARY_PATH=$PWD/lib      # DYLD_LIBRARY_PATH on macOS
cd /path/to/quadrotor-nmpc-acados
pip install -r requirements.txt
python scripts/fly.py
pytest -q
```

Next: remove the offset in wind by estimating the force, then add an obstacle, robustness studies and
animations.

## License

MIT, © 2026 Mahdi Asqarian. acados (BSD 2-Clause) and CasADi (LGPL) are used as installed libraries.
