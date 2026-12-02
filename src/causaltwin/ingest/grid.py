"""Causal-only time-grid alignment from heterogeneous multi-rate logs."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from causaltwin.plant.logs import SAMPLING_PERIODS
from causaltwin.plant.scm_kernel import HIDDEN_VARS, KNOB_VARS, SENSOR_VARS
from causaltwin.types import COMMAND_LOG_COLUMNS, CommandLog

VarKind = Literal["sensor", "knob", "event"]
FAST_CARRY_LIMIT = 3
MAINT_CAP = 60

EVENT_COLUMNS: tuple[str, ...] = (
    "maint_recent",
    "alarm_flag",
    "failure_event",
    "op_action_feed_rate",
    "op_action_aux_fan",
)


class VarMeta(BaseModel):
    """Per-variable metadata on the aligned TwinFrame grid."""

    name: str
    cadence: int
    kind: VarKind
    min_resolvable_lag: int


class TwinFrame(BaseModel):
    """Aligned discrete-time observation matrix with causal validity & age tracking.

    Causal semantics:
    - Knob series (`temp_sp`, `coolant_flow`, `feed_rate`, `aux_fan`) and sensor
      series come from `long_df`; discrete operational indicators come from `events_df`.
    - No backward fill or future interpolation is ever applied. Slow variables
      (`cadence > 1`) use last-observation-carried-forward (LOCF); fast variables
      (`cadence == 1`) carry forward at most 3 steps, then become NaN.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    columns: list[str]
    values: np.ndarray
    valid: np.ndarray
    age: np.ndarray
    meta: dict[str, VarMeta]
    min_resolvable_lag: dict[str, int]
    events: pd.DataFrame
    t0: int
    step: int = 1
    commands: pd.DataFrame = Field(
        default_factory=lambda: pd.DataFrame(columns=list(COMMAND_LOG_COLUMNS))
    )

    def __len__(self) -> int:
        """Return number of discrete time steps T."""
        return int(self.values.shape[0])

    def col_index(self, name: str) -> int:
        """Return integer column index for variable name."""
        return self.columns.index(name)

    def commanded(self, knob: str, *, source: str | None = None) -> np.ndarray:
        """Return per-step exogenous commanded value for `knob` (NaN where not commanded)."""
        out = np.full(len(self), np.nan, dtype=np.float64)
        if self.commands.empty or "knob" not in self.commands.columns:
            return out
        sub = self.commands[self.commands["knob"] == knob]
        if source is not None and "source" in sub.columns:
            sub = sub[sub["source"] == source]
        for row in sub.itertuples(index=False):
            idx = (int(row.t) - self.t0) // self.step
            if 0 <= idx < out.size:
                out[idx] = float(row.value)
        return out

    def to_dataframe(self, include_events: bool = True) -> pd.DataFrame:
        """Convert aligned grid values into a pandas DataFrame indexed by step t."""
        cols = (
            self.columns if include_events
            else [c for c in self.columns if self.meta[c].kind != "event"]
        )
        idxs = [self.col_index(c) for c in cols]
        t_axis = self.t0 + np.arange(self.values.shape[0]) * self.step
        df = pd.DataFrame(self.values[:, idxs], columns=cols)
        df.insert(0, "t", t_axis)
        return df


def _snap_step(t_val: float, step: int) -> int:
    """Snap jittered timestamp to nearest grid multiple using round-half-up."""
    return int(np.floor(t_val / step + 0.5)) * step


def _infer_kind(var: str) -> VarKind:
    return "knob" if var in KNOB_VARS else "sensor"


def _infer_cadence(var: str, snapped_steps: np.ndarray, step: int) -> int:
    if var in SAMPLING_PERIODS:
        return int(SAMPLING_PERIODS[var])
    uniq = np.unique(snapped_steps)
    if uniq.size >= 2:
        diffs = np.diff(uniq)
        pos = diffs[diffs > 0]
        if pos.size > 0:
            return max(step, int(np.min(pos)))
    return step


def _apply_causal_carry_forward(
    raw_vals: np.ndarray,
    valid_mask: np.ndarray,
    cadence: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal forward fill: slow vars LOCF, fast vars <= 3 steps."""
    n_steps = raw_vals.shape[0]
    out_vals = np.full(n_steps, np.nan, dtype=np.float64)
    age = np.full(n_steps, -1, dtype=np.int32)
    last_val = np.nan
    last_seen_idx = -1
    max_carry = None if cadence > 1 else FAST_CARRY_LIMIT

    for idx in range(n_steps):
        if valid_mask[idx]:
            last_val = raw_vals[idx]
            last_seen_idx = idx
            out_vals[idx] = last_val
            age[idx] = 0
        elif last_seen_idx >= 0:
            steps_since = idx - last_seen_idx
            age[idx] = steps_since
            if max_carry is None or steps_since <= max_carry:
                out_vals[idx] = last_val
    return out_vals, age


def _encode_events(
    events_df: pd.DataFrame, t0: int, n_steps: int, step: int
) -> dict[str, np.ndarray]:
    """Build causal event series (maint_recent, alarm, failure, operator impulses)."""
    maint_recent = np.full(n_steps, float(MAINT_CAP), dtype=np.float64)
    alarm_flag = np.zeros(n_steps, dtype=np.float64)
    failure_ev = np.zeros(n_steps, dtype=np.float64)
    op_feed = np.zeros(n_steps, dtype=np.float64)
    op_fan = np.zeros(n_steps, dtype=np.float64)

    maint_indices: set[int] = set()
    if not events_df.empty:
        for row in events_df.itertuples(index=False):
            ev_t = int(row.t)
            payload = row.payload if isinstance(row.payload, dict) else {}
            for h in HIDDEN_VARS:
                if h in payload:
                    raise ValueError(f"Hidden variable '{h}' leaked into events_df")
            idx = (ev_t - t0) // step
            if not (0 <= idx < n_steps):
                continue
            ev_type = str(row.event_type)
            if ev_type == "maintenance":
                maint_indices.add(idx)
            elif ev_type == "alarm_high_temp":
                alarm_flag[idx] = 1.0
            elif ev_type == "failure":
                failure_ev[idx] = 1.0
            elif ev_type == "operator_action":
                var_name = str(payload.get("var", ""))
                if var_name == "feed_rate":
                    op_feed[idx] = 1.0
                elif var_name == "aux_fan":
                    op_fan[idx] = 1.0

    last_maint = -1
    for idx in range(n_steps):
        if idx in maint_indices:
            last_maint = idx
            maint_recent[idx] = 0.0
        elif last_maint >= 0:
            maint_recent[idx] = float(min(MAINT_CAP, (idx - last_maint) * step))

    return {
        "maint_recent": maint_recent,
        "alarm_flag": alarm_flag,
        "failure_event": failure_ev,
        "op_action_feed_rate": op_feed,
        "op_action_aux_fan": op_fan,
    }


def _normalize_commands(
    commands_df: pd.DataFrame | CommandLog | None,
) -> pd.DataFrame:
    if commands_df is None:
        return pd.DataFrame(columns=list(COMMAND_LOG_COLUMNS))
    df = commands_df.to_dataframe() if isinstance(commands_df, CommandLog) else commands_df.copy()
    if df.empty:
        return pd.DataFrame(columns=list(COMMAND_LOG_COLUMNS))
    for h in HIDDEN_VARS:
        if np.any(df["knob"].astype(str) == h):
            raise ValueError(f"Hidden variable '{h}' must not enter TwinFrame.commands")
    return df[list(COMMAND_LOG_COLUMNS)].reset_index(drop=True)


def build_frame(
    long_df: pd.DataFrame,
    events_df: pd.DataFrame,
    step: int = 1,
    commands_df: pd.DataFrame | CommandLog | None = None,
) -> TwinFrame:
    """Align heterogeneous long-format logs and events onto a causal discrete grid.

    Timestamp snapping uses round-half-up: `floor(t / step + 0.5) * step`.
    Duplicate measurements within a step are averaged (ignoring NaNs).
    """
    if step <= 0:
        raise ValueError("step must be positive")
    if long_df.empty:
        raise ValueError("long_df must not be empty")
    cmd_df = _normalize_commands(commands_df)

    present_vars = list(dict.fromkeys(long_df["var"].astype(str).tolist()))
    for h in HIDDEN_VARS:
        if h in present_vars:
            raise ValueError(f"Hidden variable '{h}' must not enter build_frame")

    snapped_all = np.array(
        [_snap_step(float(tv), step) for tv in long_df["t"].to_numpy()], dtype=int
    )
    t_min_obs = int(np.min(snapped_all))
    t_max_obs = int(np.max(snapped_all))
    if not events_df.empty:
        ev_ts = events_df["t"].to_numpy(dtype=int)
        t_max_obs = max(t_max_obs, int(np.max(ev_ts)))
    t0 = 1 if t_min_obs <= 1 else t_min_obs
    n_steps = (t_max_obs - t0) // step + 1

    ordered_obs = [v for v in (*KNOB_VARS, *SENSOR_VARS) if v in present_vars]
    extra_obs = [v for v in present_vars if v not in ordered_obs]
    obs_cols = ordered_obs + extra_obs
    all_cols = obs_cols + list(EVENT_COLUMNS)
    n_cols = len(all_cols)

    values = np.full((n_steps, n_cols), np.nan, dtype=np.float64)
    valid = np.zeros((n_steps, n_cols), dtype=bool)
    age = np.full((n_steps, n_cols), -1, dtype=np.int32)
    meta: dict[str, VarMeta] = {}

    work_df = long_df.copy()
    work_df["_grid_t"] = snapped_all

    for j, var in enumerate(obs_cols):
        sub = work_df[work_df["var"] == var]
        cadence = _infer_cadence(var, sub["_grid_t"].to_numpy(dtype=int), step)
        kind = _infer_kind(var)
        meta[var] = VarMeta(name=var, cadence=cadence, kind=kind, min_resolvable_lag=cadence)

        raw = np.full(n_steps, np.nan, dtype=np.float64)
        v_mask = np.zeros(n_steps, dtype=bool)
        grouped = sub.groupby("_grid_t")["value"].mean()
        for gt, mean_val in grouped.items():
            idx = (int(gt) - t0) // step
            if 0 <= idx < n_steps and np.isfinite(mean_val):
                raw[idx] = float(mean_val)
                v_mask[idx] = True

        filled, col_age = _apply_causal_carry_forward(raw, v_mask, cadence)
        values[:, j] = filled
        valid[:, j] = v_mask
        age[:, j] = col_age

    ev_series = _encode_events(events_df, t0=t0, n_steps=n_steps, step=step)
    for offset, ev_col in enumerate(EVENT_COLUMNS):
        j = len(obs_cols) + offset
        values[:, j] = ev_series[ev_col]
        valid[:, j] = True
        age[:, j] = 0
        meta[ev_col] = VarMeta(name=ev_col, cadence=step, kind="event", min_resolvable_lag=step)

    return TwinFrame(
        columns=all_cols, values=values, valid=valid, age=age, meta=meta,
        min_resolvable_lag={k: m.min_resolvable_lag for k, m in meta.items()},
        events=events_df.copy().reset_index(drop=True), t0=t0, step=step, commands=cmd_df,
    )
