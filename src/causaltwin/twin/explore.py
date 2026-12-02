"""Calm-window active exploration phase run between passive discovery and evaluation."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from causaltwin.discovery.ensemble import GraphEnsemble
from causaltwin.ingest.grid import TwinFrame
from causaltwin.telemetry import telemetry_span
from causaltwin.twin.baselines import _baseline_risk_no_sim
from causaltwin.twin.effects import EffectTable
from causaltwin.twin.episode import EpisodeEvent
from causaltwin.twin.policy import Decision, PolicyConfig
from causaltwin.twin.probe_eval import calm_contested_edge_split
from causaltwin.twin.probe_exec import AbortConfig, execute_probe, infer_alarm_limit
from causaltwin.twin.probe_plan import ProbePlannerConfig, plan_probe
from causaltwin.twin.probe_update import ProbeUpdateConfig, update_ensemble
from causaltwin.twin.risk import RiskHead
from causaltwin.twin.simulate import calibrate_graph_for_simulation, knob_ident_status
from causaltwin.types import KnobSpec, PlantEvent


class ExploreConfig(BaseModel):
    """Hyperparameters governing calm-window exploration between passive log & evaluation."""

    horizon: int = 900
    check_every: int = 10
    r_calm: float = 0.05
    cooldown: int = 60
    max_probes: int = 3
    amplitudes: tuple[float, ...] = (0.15, 0.20)
    durations: tuple[int, ...] = (20, 30)
    abort_margin: float = 0.5
    fallback_alarm_limit: float = 78.0
    seed: int = 42


class TwinState(BaseModel):
    """Mutable wrapper carrying the twin's current ensemble, risk head, and specs."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    ensemble: GraphEnsemble
    risk_head: RiskHead
    knob_specs: dict[str, KnobSpec]
    policy_cfg: PolicyConfig = Field(default_factory=PolicyConfig)


class ExploreRecord(BaseModel):
    """Summary of one executed calm-window probe and post-probe update."""

    t_start: int
    t_end: int
    knob: str
    priority: str
    amplitude: float
    duration_planned: int
    steps_run: int
    aborted: bool
    reason: str
    ess_after: float
    knob_status_after: dict[str, str] = Field(default_factory=dict)


class ExploreReport(BaseModel):
    """Full record returned by `ExplorationPhase.run()`."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    t_start: int
    t_end: int
    steps_run: int
    probes_attempted: int
    probes_completed: int
    probes_aborted: int
    records: list[ExploreRecord] = Field(default_factory=list)
    knob_status: dict[str, str] = Field(default_factory=dict)
    events: list[EpisodeEvent] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    frame: TwinFrame
    ensemble: GraphEnsemble


def _is_calm_observable(
    frame_cur: TwinFrame,
    recent_events: list[PlantEvent],
    risk_head: RiskHead,
    cfg: ExploreConfig,
) -> tuple[bool, float, str]:
    """Verify observable calm criteria: risk < r_calm, no alarm/failure, core below limit."""
    for ev in recent_events:
        if ev.event_type in ("alarm_high_temp", "failure"):
            return False, 1.0, f"recent {ev.event_type} event at t={ev.t}"
    if "alarm_flag" in frame_cur.columns:
        if float(frame_cur.values[-1, frame_cur.col_index("alarm_flag")]) > 0.5:
            return False, 1.0, "active alarm_flag"
    if "failure_event" in frame_cur.columns:
        tail_f = frame_cur.values[-max(1, cfg.check_every) :, frame_cur.col_index("failure_event")]
        if np.any(tail_f > 0.5):
            return False, 1.0, "recent failure_event"
    alarm_lim = infer_alarm_limit(frame_cur, default_limit=cfg.fallback_alarm_limit)
    if "temp_core" in frame_cur.columns:
        tc_col = frame_cur.values[:, frame_cur.col_index("temp_core")]
        tc_fin = tc_col[np.isfinite(tc_col)]
        if tc_fin.size > 0 and float(tc_fin[-1]) >= alarm_lim - cfg.abort_margin:
            return (
                False,
                1.0,
                f"temp_core={float(tc_fin[-1]):.2f} >= limit-{cfg.abort_margin:.2f}",
            )
    r_ep = _baseline_risk_no_sim(risk_head, frame_cur)
    if r_ep >= cfg.r_calm:
        return False, r_ep, f"episode risk {r_ep:.3f} >= r_calm={cfg.r_calm:.2f}"
    return True, r_ep, "calm"


class ExplorationPhase:
    """Monitors calm plant windows for up to `E` steps to run safe PRBS probes."""

    def __init__(
        self,
        session: Any,
        twin_state: Any,
        cfg: ExploreConfig | None = None,
        planner_cfg: ProbePlannerConfig | None = None,
        update_cfg: ProbeUpdateConfig | None = None,
    ) -> None:
        self.session = session
        self.twin_state = twin_state
        self.cfg = cfg if cfg is not None else ExploreConfig()
        self.planner_cfg = (
            planner_cfg
            if planner_cfg is not None
            else ProbePlannerConfig(
                calm_amplitudes=self.cfg.amplitudes,
                calm_durations=self.cfg.durations,
                seed=self.cfg.seed,
            )
        )
        self.update_cfg = update_cfg if update_cfg is not None else ProbeUpdateConfig()

    def _has_open_target(self, frame_cur: TwinFrame, completed_knobs: set[str]) -> bool:
        k_specs = self.twin_state.knob_specs
        st_map = knob_ident_status(frame_cur, graph=None, knob_specs=k_specs)
        if any(spec.actionable and st_map.get(k) == "unidentified" for k, spec in k_specs.items()):
            return True
        use_cal = len(frame_cur) >= 500
        graphs = [
            calibrate_graph_for_simulation(m.graph, frame_cur) if use_cal else m.graph
            for m in self.twin_state.ensemble.members
        ]
        return calm_contested_edge_split(graphs, k_specs, exclude_knobs=completed_knobs) is not None

    def run(self) -> ExploreReport:
        """Advance live session `E` steps, probing safely during calm windows."""
        t_wall0 = time.perf_counter()
        ecfg = self.cfg
        with telemetry_span("explore", "ExplorationPhase.run", extra={"E": ecfg.horizon}):
            t_start = int(self.session.t)
            t_limit = t_start + int(ecfg.horizon)
            min_dur = min(ecfg.durations) if ecfg.durations else 20
            abort_cfg = AbortConfig(
                abort_margin=ecfg.abort_margin,
                fallback_alarm_limit=ecfg.fallback_alarm_limit,
            )
            records: list[ExploreRecord] = []
            events: list[EpisodeEvent] = []
            recent_events: list[PlantEvent] = []
            completed_knobs: set[str] = set()
            last_probe_end: int | None = None
            probes_attempted = 0
            probes_completed = 0
            probes_aborted = 0
            timings: dict[str, float] = {
                "ingest_ms": 0.0,
                "plan_ms": 0.0,
                "exec_ms": 0.0,
                "update_ms": 0.0,
            }

            while int(self.session.t) < t_limit:
                rem = t_limit - int(self.session.t)
                if probes_attempted >= ecfg.max_probes or rem < min_dur:
                    if rem > 0:
                        self.session.advance(rem, source="action")
                    break
                if last_probe_end is not None:
                    since = int(self.session.t) - last_probe_end
                    if since < ecfg.cooldown:
                        step_n = min(ecfg.check_every, ecfg.cooldown - since, rem)
                        _, recent_events = self.session.advance(step_n, source="action")
                        continue

                t0 = time.perf_counter()
                frame_cur = self.session.frame()
                timings["ingest_ms"] += (time.perf_counter() - t0) * 1000.0
                calm, r_ep, reason = _is_calm_observable(
                    frame_cur, recent_events, self.twin_state.risk_head, ecfg
                )
                if calm and self._has_open_target(frame_cur, completed_knobs):
                    t_p0 = time.perf_counter()
                    eff_empty = EffectTable(
                        baseline_risk_mean=r_ep,
                        member_baseline_risks=[r_ep] * len(self.twin_state.ensemble.members),
                        identifiability={},
                        unidentified_knobs=[],
                        candidates=[],
                    )
                    dec_stub = Decision(
                        status="REFUSE_UNIDENTIFIED",
                        action=None,
                        expected_risk_before=r_ep,
                        expected_risk_after=r_ep,
                        risk_after_q80=r_ep,
                        agreement=0.0,
                        cost=0.0,
                    )
                    plan, p_reason = plan_probe(
                        self.twin_state.ensemble,
                        self.twin_state.risk_head,
                        frame_cur,
                        self.twin_state.knob_specs,
                        eff_empty,
                        dec_stub,
                        cfg=self.planner_cfg,
                        calm=True,
                        exclude_knobs=completed_knobs,
                    )
                    timings["plan_ms"] += (time.perf_counter() - t_p0) * 1000.0
                    if plan is not None and plan.duration <= rem:
                        probes_attempted += 1
                        t_e0 = time.perf_counter()
                        res = execute_probe(self.session, plan, abort_cfg=abort_cfg)
                        timings["exec_ms"] += (time.perf_counter() - t_e0) * 1000.0
                        last_probe_end = int(self.session.t)
                        t_i2 = time.perf_counter()
                        frame_after = self.session.frame()
                        timings["ingest_ms"] += (time.perf_counter() - t_i2) * 1000.0
                        t_u0 = time.perf_counter()
                        upd = update_ensemble(
                            self.twin_state.ensemble, frame_after, res, cfg=self.update_cfg
                        )
                        timings["update_ms"] += (time.perf_counter() - t_u0) * 1000.0
                        self.twin_state.ensemble = upd.ensemble
                        if res.aborted:
                            probes_aborted += 1
                        else:
                            probes_completed += 1
                        if res.steps_run >= self.update_cfg.min_probe_steps:
                            completed_knobs.add(plan.knob)
                        rec = ExploreRecord(
                            t_start=res.t_start, t_end=res.t_end, knob=res.knob,
                            priority=plan.priority, amplitude=res.amplitude,
                            duration_planned=res.duration_planned, steps_run=res.steps_run,
                            aborted=res.aborted, reason=res.reason, ess_after=upd.ess,
                            knob_status_after=upd.knob_status,
                        )
                        records.append(rec)
                        ev_sum = (
                            f"Explore Priority {plan.priority} probe {res.knob}: "
                            f"{res.steps_run}/{res.duration_planned}m, "
                            f"aborted={res.aborted}, ESS={upd.ess:.1f}."
                        )
                        events.append(
                            EpisodeEvent(
                                step_index=len(events), t=res.t_end, kind="probe_exec",
                                summary=ev_sum, reasons=[p_reason, res.reason, *upd.summary_lines],
                                details={"knob": res.knob, "aborted": res.aborted},
                            )
                        )
                        recent_events = []
                        continue

                step_n = min(ecfg.check_every, rem)
                _, recent_events = self.session.advance(step_n, source="action")

            t_f0 = time.perf_counter()
            final_frame = self.session.frame()
            timings["ingest_ms"] += (time.perf_counter() - t_f0) * 1000.0
            timings["total_ms"] = (time.perf_counter() - t_wall0) * 1000.0
            k_stat = knob_ident_status(
                final_frame, graph=None, knob_specs=self.twin_state.knob_specs
            )
            return ExploreReport(
                t_start=t_start, t_end=int(self.session.t),
                steps_run=int(self.session.t) - t_start,
                probes_attempted=probes_attempted, probes_completed=probes_completed,
                probes_aborted=probes_aborted, records=records, knob_status=k_stat,
                events=events, timings_ms=timings, frame=final_frame,
                ensemble=self.twin_state.ensemble,
            )
