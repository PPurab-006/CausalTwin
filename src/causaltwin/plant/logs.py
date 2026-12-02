"""Heterogeneous multi-rate SCADA/HMI/event log emitter for CausalTwin plants."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from causaltwin.plant.base import Plant
from causaltwin.plant.scm_plant import HIDDEN_VARS, OBSERVED_VARS
from causaltwin.types import PlantEvent

SAMPLING_PERIODS: dict[str, int] = {
    "temp_sp": 1,
    "coolant_flow": 1,
    "temp_core": 1,
    "pressure": 1,
    "motor_current": 1,
    "inlet_temp": 5,
    "outlet_flow": 5,
    "vibration": 5,
    "feed_rate": 5,
    "aux_fan": 5,
    "fouling_idx": 15,
}

VARIABLE_SOURCES: dict[str, str] = {
    "temp_sp": "plc_setpoint",
    "coolant_flow": "plc_loop",
    "feed_rate": "operator_hmi",
    "aux_fan": "operator_hmi",
    "inlet_temp": "scada_fast",
    "temp_core": "scada_fast",
    "pressure": "scada_fast",
    "motor_current": "scada_fast",
    "outlet_flow": "scada_med",
    "vibration": "condition_mon",
    "fouling_idx": "lab_slow",
}


def logs_from_run(
    run_df: pd.DataFrame,
    events: Sequence[PlantEvent],
    seed: int = 123,
    missing_rate: float = 0.04,
    jitter_std: float = 0.08,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert an observed plant trajectory and events into heterogeneous plant logs.

    Causal semantics:
    - Emits only observed variables with sensor-specific sampling periods (1, 5, 15 min),
      timestamp jitter, and missing values (NaN) to reflect real plant historians.
    - Emits discrete plant events (maintenance, alarm_high_temp, operator_action, failure)
      arising from the plant's own policies and dynamics; hidden states are excluded.
    """
    for hidden in HIDDEN_VARS:
        if hidden in run_df.columns:
            raise ValueError(f"Hidden variable '{hidden}' leaked into run DataFrame")

    rng = np.random.default_rng(seed)
    t_vals = run_df["t"].to_numpy(dtype=np.float64)
    rows: list[dict[str, float | str]] = []

    for var in OBSERVED_VARS:
        if var not in run_df.columns:
            continue
        period = SAMPLING_PERIODS[var]
        source = VARIABLE_SOURCES[var]
        mask = (t_vals.astype(int) % period) == 0
        sampled_t = t_vals[mask]
        sampled_v = run_df[var].to_numpy(dtype=np.float64)[mask]

        n = sampled_t.size
        if n == 0:
            continue
        jitter = rng.normal(0.0, jitter_std, size=n) if jitter_std > 0 else np.zeros(n)
        t_jittered = np.maximum(0.0, np.round(sampled_t + jitter, 3))
        miss_mask = rng.random(n) < missing_rate
        vals_out = np.where(miss_mask, np.nan, sampled_v)

        for tj, vo in zip(t_jittered, vals_out):
            rows.append(
                {
                    "t": float(tj),
                    "var": var,
                    "value": float(vo) if not np.isnan(vo) else np.nan,
                    "source": source,
                }
            )

    sensors_df = pd.DataFrame(rows, columns=["t", "var", "value", "source"])
    if not sensors_df.empty:
        sensors_df = sensors_df.sort_values(["t", "var"]).reset_index(drop=True)

    event_rows: list[dict[str, object]] = []
    for ev in events:
        for hidden in HIDDEN_VARS:
            if hidden in ev.payload:
                raise ValueError(f"Hidden variable '{hidden}' leaked into event payload")
        event_rows.append(
            {
                "t": int(ev.t),
                "event_type": ev.event_type,
                "payload": dict(ev.payload),
            }
        )
    events_df = pd.DataFrame(event_rows, columns=["t", "event_type", "payload"])
    return sensors_df, events_df


def emit_heterogeneous_logs(
    plant: Plant,
    n_steps: int,
    seed: int = 123,
    missing_rate: float = 0.04,
    jitter_std: float = 0.08,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run plant for n_steps without external interventions and emit heterogeneous logs."""
    run_df = plant.run(n_steps=n_steps, interventions=None)
    return logs_from_run(
        run_df=run_df,
        events=plant.get_events(),
        seed=seed,
        missing_rate=missing_rate,
        jitter_std=jitter_std,
    )
