"""Closed-loop ProbeThenActTwin policy coordinating active probing and safe action."""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel

from causaltwin.telemetry import telemetry_span
from causaltwin.twin.effects import evaluate_candidates
from causaltwin.twin.episode import EpisodeEvent, EpisodeFinalStatus, EpisodeTrace
from causaltwin.twin.policy import Decision, RobustTwin
from causaltwin.twin.probe_exec import AbortConfig, execute_probe
from causaltwin.twin.probe_plan import ProbePlannerConfig, plan_probe
from causaltwin.twin.probe_update import ProbeUpdateConfig, update_ensemble
from causaltwin.types import Intervention


class ProbeThenActConfig(BaseModel):
    """Configuration for closed-loop active probing + robust action."""

    max_probes: int = 2
    default_amplitude: float = 0.10
    default_duration: int = 20
    safety_margin: float = 0.05
    abort_margin: float = 0.5
    action_duration: int | None = None
    seed: int = 42


class ProbeThenActTwin:
    """Closed-loop causal twin: decide -> (if refuse) probe -> update -> decide again."""

    def __init__(
        self,
        robust_twin: RobustTwin,
        planner_cfg: ProbePlannerConfig | None = None,
        cfg: ProbeThenActConfig | None = None,
        update_cfg: ProbeUpdateConfig | None = None,
    ) -> None:
        self.base_twin = robust_twin
        self.cfg = cfg if cfg is not None else ProbeThenActConfig()
        self.planner_cfg = (
            planner_cfg
            if planner_cfg is not None
            else ProbePlannerConfig(
                default_amplitude=self.cfg.default_amplitude,
                default_duration=self.cfg.default_duration,
                safety_margin=self.cfg.safety_margin,
                seed=self.cfg.seed,
            )
        )
        self.update_cfg = update_cfg if update_cfg is not None else ProbeUpdateConfig()

    def _decide_with_table(self, twin: RobustTwin, frame_slice: Any) -> tuple[Decision, Any]:
        cfg = twin.config
        table = evaluate_candidates(
            ensemble=twin.ensemble,
            risk_head=twin.risk_head,
            frame_slice=frame_slice,
            knob_specs=twin.knob_specs,
            target_risk=cfg.target_risk,
            n_mc=cfg.n_mc,
            seed=cfg.seed,
        )
        # Re-use table via helper decision logic in RobustTwin
        dec = twin.decide_from_table(table)
        return dec, table

    def run_episode(self, session: Any) -> EpisodeTrace:
        """Execute decide -> probe -> ingest -> update -> decide loop on `session`."""
        t_ep0 = time.perf_counter()
        with telemetry_span("closedloop", "run_episode"):
            t0_step = int(session.t)
            cmd_start_idx = len(session.command_log.entries)
            twin = RobustTwin(
                self.base_twin.ensemble,
                self.base_twin.risk_head,
                self.base_twin.knob_specs,
                self.base_twin.config,
            )
            events: list[EpisodeEvent] = []
            timings: dict[str, float] = {
                "decide_ms": 0.0,
                "probe_plan_ms": 0.0,
                "probe_exec_ms": 0.0,
                "ingest_ms": 0.0,
                "update_ms": 0.0,
            }
            probes_executed = 0
            probes_aborted = 0
            stop_probing = False
            abort_cfg = AbortConfig(abort_margin=self.cfg.abort_margin)

            t_ing = time.perf_counter()
            frame_cur = session.frame()
            timings["ingest_ms"] += (time.perf_counter() - t_ing) * 1000.0

            dec: Decision
            final_status: EpisodeFinalStatus = "ESCALATED"
            for cycle in range(self.cfg.max_probes + 1):
                td = time.perf_counter()
                dec, table = self._decide_with_table(twin, frame_cur)
                timings["decide_ms"] += (time.perf_counter() - td) * 1000.0
                events.append(
                    EpisodeEvent(
                        step_index=len(events),
                        t=int(session.t),
                        kind="decide",
                        summary=(
                            f"Cycle {cycle}: status={dec.status}, "
                            f"before={dec.expected_risk_before:.3f}, agree={dec.agreement:.2f}"
                        ),
                        reasons=dec.reasons,
                        details={
                            "cycle": cycle,
                            "status": dec.status,
                            "unidentified": dec.unidentified_knobs,
                        },
                    )
                )
                if dec.status == "NO_ACTION_NEEDED":
                    final_status = "NO_ACTION_NEEDED"
                    break
                if dec.status == "RECOMMEND" and dec.action is not None:
                    final_status = "ACTED"
                    act_iv = dec.action
                    dur = (
                        self.cfg.action_duration
                        if self.cfg.action_duration is not None
                        else act_iv.duration
                    )
                    if dur > 0:
                        cmd_iv = Intervention(
                            target=act_iv.target,
                            kind=act_iv.kind,
                            value=act_iv.value,
                            start=0,
                            duration=dur,
                        )
                        session.advance(dur, commands=[cmd_iv], source="action")
                    events.append(
                        EpisodeEvent(
                            step_index=len(events),
                            t=int(session.t),
                            kind="action",
                            summary=f"Applied {act_iv.target}={act_iv.value:.2f} for {dur}m.",
                            reasons=dec.reasons,
                            details={
                                "target": act_iv.target,
                                "value": act_iv.value,
                                "duration": dur,
                            },
                        )
                    )
                    break

                if stop_probing or cycle >= self.cfg.max_probes:
                    final_status = "ESCALATED"
                    break

                tp = time.perf_counter()
                plan, plan_reason = plan_probe(
                    twin.ensemble,
                    twin.risk_head,
                    frame_cur,
                    twin.knob_specs,
                    table,
                    dec,
                    self.planner_cfg,
                )
                timings["probe_plan_ms"] += (time.perf_counter() - tp) * 1000.0
                if plan is None:
                    events.append(
                        EpisodeEvent(
                            step_index=len(events),
                            t=int(session.t),
                            kind="probe_plan",
                            summary=f"Probe skipped: {plan_reason}",
                            reasons=[plan_reason],
                            details={"planned": False},
                        )
                    )
                    final_status = "ESCALATED"
                    break
                events.append(
                    EpisodeEvent(
                        step_index=len(events),
                        t=int(session.t),
                        kind="probe_plan",
                        summary=(
                            f"Planned {plan.priority}-probe {plan.knob} "
                            f"(amp={plan.amplitude:.2f}, D={plan.duration}m)"
                        ),
                        reasons=plan.reasons,
                        details={
                            "knob": plan.knob,
                            "amplitude": plan.amplitude,
                            "duration": plan.duration,
                            "priority": plan.priority,
                        },
                    )
                )

                te = time.perf_counter()
                p_res = execute_probe(session, plan, abort_cfg=abort_cfg)
                timings["probe_exec_ms"] += (time.perf_counter() - te) * 1000.0
                probes_executed += 1
                if p_res.aborted:
                    probes_aborted += 1
                events.append(
                    EpisodeEvent(
                        step_index=len(events),
                        t=int(session.t),
                        kind="probe_exec",
                        summary=(
                            f"Probe {plan.knob}: steps={p_res.steps_run}/{plan.duration}, "
                            f"aborted={p_res.aborted}"
                        ),
                        reasons=[p_res.reason],
                        details={"aborted": p_res.aborted, "steps_run": p_res.steps_run},
                    )
                )

                t_ing2 = time.perf_counter()
                frame_cur = session.frame()
                timings["ingest_ms"] += (time.perf_counter() - t_ing2) * 1000.0

                tu = time.perf_counter()
                upd = update_ensemble(twin.ensemble, frame_cur, p_res, self.update_cfg)
                timings["update_ms"] += (time.perf_counter() - tu) * 1000.0
                events.append(
                    EpisodeEvent(
                        step_index=len(events),
                        t=int(session.t),
                        kind="update",
                        summary=f"Ensemble updated: ESS={upd.ess:.1f}, beta={upd.beta:.3f}",
                        reasons=upd.summary_lines,
                        details={"ess": upd.ess, "beta": upd.beta, "knob_status": upd.knob_status},
                    )
                )
                post_cfg = twin.config.model_copy(update={"r_low": min(twin.config.r_low, 0.05)})
                twin = RobustTwin(upd.ensemble, twin.risk_head, twin.knob_specs, post_cfg)
                if p_res.aborted:
                    stop_probing = True

            timings["total_ms"] = (time.perf_counter() - t_ep0) * 1000.0
            cmds = list(session.command_log.entries[cmd_start_idx:])
            preset_name = getattr(getattr(session, "_plant", None), "preset", "unknown")
            seed_val = int(getattr(getattr(session, "_plant", None), "seed", 0))
            return EpisodeTrace(
                t0=t0_step, t_end=int(session.t), preset=str(preset_name), seed=seed_val,
                events=events, commands=cmds, stage_timings_ms=timings,
                final_status=final_status, final_decision=dec,
                probes_executed=probes_executed, probes_aborted=probes_aborted,
                summary_reasons=list(dec.reasons),
            )
