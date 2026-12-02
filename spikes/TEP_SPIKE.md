# Tennessee Eastman Process (TEP) Feasibility Spike

Repository: `third_party/tennessee-eastman-profbraatz` (`https://github.com/jkitchin/tennessee-eastman-profbraatz`, BSD-3-Clause)
Backend tested: pure-Python (`backend="python"`)
Spike script: `spikes/tep_spike.py`

## Verdict Summary

| # | Check | Verdict | Measured Result | Runtime (s) |
|---|-------|---------|-----------------|-------------|
| 1 | Closed-loop run (2 simulated hours) | **PASS** | 7201 steps x 41 sensors, no shutdown | 3.720 |
| 2 | Controlled intervention at t=1.0h | **PASS** | Reactor temp shifted `-2.411 °C` (`120.4 -> 118.0` setpoint) | 3.924 |
| 3 | Disturbance injection (`IDV(4)` at t=0.5h) | **PASS** | Reactor CW valve `XMV(10)` shifted `7.112 %` | 3.949 |
| 4 | Seed reproducibility | **PASS** | Max measurement diff `0.0` across identical seeds | — |

**Overall Verdict**: **PASS** — TEP pure-Python backend is viable as a realism demo in later batches (no simulator internals modified; ~3.7s per 2-hour rollout).

## Exact API Calls Verified

```python
from tep import ControlMode, TEPSimulator

# 1. Closed-loop 2h run
sim = TEPSimulator(random_seed=42, control_mode=ControlMode.CLOSED_LOOP, backend="python")
sim.initialize()
res = sim.simulate(duration_hours=2.0)

# 2. Controlled intervention at t = 1.0h (3600s)
sim.step(3600)
sim.controller.ctrl18.setpoint = 118.0  # Reactor temperature cascade setpoint
sim.step(3600)

# 3. Disturbance injection
sim.simulate(duration_hours=2.0, disturbances={4: (0.5, 1)})
```
