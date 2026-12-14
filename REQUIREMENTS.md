# Requirements and verification

Written by `scripts/run_all.py` from `results/data/summary.json`. Every result is a closed-loop simulation on the independent plant (variable-step RK45) with sensor noise; the controller runs at 50 Hz.

| ID | Requirement | Case | Result | Status |
|---|---|---|---|---|
| REQ-01 | Design model equals the independent plant without model errors (< 1e-6 over one interval) | 50 random states and inputs | 6.5e-09 | ✅ pass |
| REQ-02 | Rotor thrust 0 ≤ u ≤ 4.77 N at all times | NMPC, all scenarios | 0.00 … 4.77 N | ✅ pass |
| REQ-02 | Rotor thrust 0 ≤ u ≤ 4.77 N at all times | Monte Carlo | within limits | ✅ pass |
| REQ-03 | Pitch |θ| ≤ 32° in closed loop (30° in the controller) | NMPC, nominal flight | 30.2° | ✅ pass |
| REQ-03 | Pitch |θ| ≤ 32° in closed loop (30° in the controller) | LQR, nominal flight | 523° | ❌ fail |
| REQ-04 | Reach a target 2.24 m away within 2 s (within 5 cm, held 0.5 s) | NMPC | 1.14 s | ✅ pass |
| REQ-04 | Reach a target 2.24 m away within 2 s (within 5 cm, held 0.5 s) | LQR | not reached (diverged) | ❌ fail |
| REQ-05 | Real time: 99 % of the solves within the 20 ms control interval | RTI, N = 60 | 4.3 ms | ✅ pass |
| REQ-05 | Real time: 99 % of the solves within the 20 ms control interval | SQP, N = 60 | 29.0 ms | ❌ fail |
| REQ-06 | 1 N gust in hover: offset ≤ 2 cm at the end of the gust and deviation ≤ 10 cm | LQR | 23.4 / 23.4 cm | ❌ fail |
| REQ-06 | 1 N gust in hover: offset ≤ 2 cm at the end of the gust and deviation ≤ 10 cm | NMPC | 23.3 / 23.3 cm | ❌ fail |
| REQ-06 | 1 N gust in hover: offset ≤ 2 cm at the end of the gust and deviation ≤ 10 cm | NMPC + disturbance EKF | 0.5 / 6.6 cm | ✅ pass |
| REQ-07 | Obstacle: the vehicle (0.30 m disc) never touches the pole | NMPC + EKF, with gust | 4.9 cm | ✅ pass |
| REQ-08 | ≥ 95 % success with model errors, turbulence, gusts, noise and delay (target within 3 s, within 5 cm at the end) | NMPC | 5 % | ❌ fail |
| REQ-08 | ≥ 95 % success with model errors, turbulence, gusts, noise and delay (target within 3 s, within 5 cm at the end) | NMPC + disturbance EKF | 95 % | ✅ pass |
