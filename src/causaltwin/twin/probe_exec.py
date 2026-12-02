"""Safe closed-loop probe execution with observable-only abort safeguards."""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from causaltwin.ingest.grid import TwinFrame
from causaltwin.telemetry import telemetry_span
from causaltwin.twin.probe_plan import ProbePlan
from causaltwin.types import CommandEntry, Intervention


class AbortConfig(BaseModel):
    """Safety abort thresholds checked exclusively from observed logs/events."""

    abort_margin: float = 0.5
    fallback_alarm_limit: float = 78.0


class ProbeResult(BaseModel):
    """Execution record of a live PRBS probe run."""

    knob: str
    amplitude: float
    duration_planned: int
    steps_run: int
    aborted: bool
    reason: str
    pre_probe_value: float
    alarm_limit_used: float
    t_start: int
    t_end: int
    commands: list[CommandEntry] = Field(default_factory=list)


def infer_alarm_limit(frame: TwinFrame, default_limit: float = 78.0) -> float:
    """Infer observable high-temperature alarm limit using `alarm_high_temp` onsets.

    Uses the 10th percentile of measured (valid == True) `temp_core` at alarm onsets
    to avoid NaN carry-forward outliers while rejecting spurious upward spikes.
    """
    if "alarm_flag" not in frame.columns or "temp_core" not in frame.columns:
        return float(default_limit)
    al_idx = frame.col_index("alarm_flag")
    tc_idx = frame.col_index("temp_core")
    al = frame.values[:, al_idx] > 0.5
    onsets = al.copy()
    if al.size > 1:
        onsets[1:] &= ~al[:-1]
    tc = frame.values[:, tc_idx]
    tc_v = frame.valid[:, tc_idx]
    onset_vals = tc[onsets & tc_v & np.isfinite(tc)]
    if onset_vals.size >= 5:
        return float(np.percentile(onset_vals, 10))
    if onset_vals.size > 0:
        return float(np.min(onset_vals))
    all_vals = tc[al & tc_v & np.isfinite(tc)]
    if all_vals.size > 0:
        return float(np.percentile(all_vals, 10))
    return float(default_limit)


def _latest_valid_value(frame: TwinFrame, var: str, fallback: float) -> float:
    if var not in frame.columns:
        return float(fallback)
    col = frame.values[:, frame.col_index(var)]
    fin = col[np.isfinite(col)]
    return float(fin[-1]) if fin.size > 0 else float(fallback)


def execute_probe(
    session: Any,
    plan: ProbePlan,
    abort_cfg: AbortConfig | None = None,
) -> ProbeResult:
    """Execute PRBS probe segment-by-step on `session` with observable-only abort."""
    cfg = abort_cfg if abort_cfg is not None else AbortConfig()
    with telemetry_span(
        "probe_exec", "execute_probe", extra={"knob": plan.knob, "D": plan.duration}
    ):
        init_frame = session.frame()
        alarm_limit = infer_alarm_limit(init_frame, default_limit=cfg.fallback_alarm_limit)
        specs = session.knob_specs()
        spec = specs[plan.knob]
        mid = 0.5 * (spec.safe_min + spec.safe_max)
        pre_val = float(
            np.clip(_latest_valid_value(init_frame, plan.knob, mid), spec.safe_min, spec.safe_max)
        )
        last_tc = _latest_valid_value(init_frame, "temp_core", 72.0)

        t_start = int(session.t) + 1
        cmd_start_idx = len(session.command_log.entries)
        steps_run = 0
        aborted = False
        reason = "completed full PRBS probe"

        for k, lvl in enumerate(plan.schedule):
            iv = Intervention(
                target=plan.knob, kind="override", value=float(lvl), start=0, duration=1
            )
            obs_df, new_evs = session.advance(1, commands=[iv], source="probe")
            steps_run = k + 1

            tc_rows = obs_df[obs_df["var"] == "temp_core"]
            if not tc_rows.empty:
                val = float(tc_rows["value"].iloc[-1])
                if np.isfinite(val):
                    last_tc = val

            has_fail = any(ev.event_type == "failure" for ev in new_evs)
            has_alarm = any(ev.event_type == "alarm_high_temp" for ev in new_evs)
            too_hot = last_tc >= (alarm_limit - cfg.abort_margin)
            if has_fail or has_alarm or too_hot:
                aborted = True
                trig = (
                    "failure_event"
                    if has_fail
                    else ("alarm_high_temp" if has_alarm else "temp_margin")
                )
                reason = (
                    f"aborted at step {steps_run}/{plan.duration} ({trig}: "
                    f"temp_core={last_tc:.2f} vs limit-margin={alarm_limit - cfg.abort_margin:.2f})"
                )
                rev_iv = Intervention(
                    target=plan.knob, kind="override", value=pre_val, start=0, duration=1
                )
                session.advance(1, commands=[rev_iv], source="probe")
                break

        if not aborted:
            # Return knob cleanly to pre-probe operating setpoint before next Decide step
            rev_iv = Intervention(
                target=plan.knob, kind="override", value=pre_val, start=0, duration=1
            )
            session.advance(1, commands=[rev_iv], source="probe")

        t_end = int(session.t)
        cmds = list(session.command_log.entries[cmd_start_idx:])
        return ProbeResult(
            knob=plan.knob,
            amplitude=plan.amplitude,
            duration_planned=plan.duration,
            steps_run=steps_run,
            aborted=aborted,
            reason=reason,
            pre_probe_value=pre_val,
            alarm_limit_used=alarm_limit,
            t_start=t_start,
            t_end=t_end,
            commands=cmds,
        )
