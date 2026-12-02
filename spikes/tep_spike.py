"""Feasibility spike for the Tennessee Eastman Process (pure-Python backend)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

TEP_SRC = (
    Path(__file__).resolve().parents[1] / "third_party" / "tennessee-eastman-profbraatz" / "src"
)


def run_tep_spike() -> dict[str, object]:
    """Run the 4 TEP feasibility checks and return structured verdicts."""
    if not TEP_SRC.exists():
        return {"overall": "FAIL", "reason": f"Missing {TEP_SRC}"}
    sys.path.insert(0, str(TEP_SRC))
    from tep import ControlMode, TEPSimulator  # type: ignore[import-not-found]

    # 1. Closed-loop run for 2 simulated hours
    t0 = time.perf_counter()
    sim1 = TEPSimulator(random_seed=42, control_mode=ControlMode.CLOSED_LOOP, backend="python")
    sim1.initialize()
    res_base = sim1.simulate(duration_hours=2.0)
    wall_2h_s = time.perf_counter() - t0
    item1_pass = (not res_base.shutdown) and res_base.measurements.shape == (7201, 41)

    # 2. Controlled intervention at t=1.0h (Reactor temp controller setpoint 120.4 -> 118.0 C)
    t1 = time.perf_counter()
    sim_iv = TEPSimulator(random_seed=42, control_mode=ControlMode.CLOSED_LOOP, backend="python")
    sim_iv.initialize()
    sim_iv.step(3600)  # 1.0 hour baseline
    sim_iv.controller.ctrl18.setpoint = 118.0
    sim_iv.step(3600)  # 1.0 hour post-intervention
    wall_iv_s = time.perf_counter() - t1
    temp_base_end = float(res_base.measurements[-1, 8])
    temp_iv_end = float(sim_iv.get_measurements()[8])
    iv_delta_c = temp_iv_end - temp_base_end
    item2_pass = abs(iv_delta_c) > 0.5 and (not sim_iv.is_shutdown())

    # 3. Disturbance injection: IDV(4) cooling water step at t=0.5h
    t2 = time.perf_counter()
    sim_dist = TEPSimulator(random_seed=42, control_mode=ControlMode.CLOSED_LOOP, backend="python")
    sim_dist.initialize()
    res_dist = sim_dist.simulate(duration_hours=2.0, disturbances={4: (0.5, 1)})
    wall_dist_s = time.perf_counter() - t2
    # Reactor CW valve XMV(10) index 9 responds to IDV(4)
    cw_valve_diff = float(
        np.max(np.abs(res_dist.manipulated_vars[:, 9] - res_base.manipulated_vars[:, 9]))
    )
    item3_pass = cw_valve_diff > 1.0

    # 4. Reproducibility by seed
    sim_rep = TEPSimulator(random_seed=42, control_mode=ControlMode.CLOSED_LOOP, backend="python")
    sim_rep.initialize()
    res_rep = sim_rep.simulate(duration_hours=2.0)
    max_diff = float(np.max(np.abs(res_rep.measurements - res_base.measurements)))
    item4_pass = max_diff == 0.0

    overall = "PASS" if all((item1_pass, item2_pass, item3_pass, item4_pass)) else "FAIL"
    return {
        "overall": overall,
        "item1_closed_loop_2h": "PASS" if item1_pass else "FAIL",
        "wall_2h_s": round(wall_2h_s, 3),
        "item2_intervention": "PASS" if item2_pass else "FAIL",
        "iv_delta_c": round(iv_delta_c, 3),
        "wall_iv_s": round(wall_iv_s, 3),
        "item3_disturbance": "PASS" if item3_pass else "FAIL",
        "cw_valve_diff_pct": round(cw_valve_diff, 3),
        "wall_dist_s": round(wall_dist_s, 3),
        "item4_reproducible": "PASS" if item4_pass else "FAIL",
        "seed_max_diff": max_diff,
    }


if __name__ == "__main__":
    report = run_tep_spike()
    for k, v in report.items():
        print(f"{k}: {v}")
