"""Single-job live execution manager streaming stage events over SSE."""

from __future__ import annotations

import queue
import threading
import time
import uuid
from typing import Any

from pydantic import BaseModel, Field

from causaltwin.discovery import build_ensemble
from causaltwin.ingest import build_frame
from causaltwin.plant import LivePlantSession, SCMPlant
from causaltwin.plant.logs import logs_from_run
from causaltwin.service.charts import (
    build_chart_series,
    build_edge_snapshot,
    collect_exploration_snapshots,
)
from causaltwin.telemetry import telemetry_span
from causaltwin.twin import (
    EpisodeEvent,
    EpisodeTrace,
    ExplorationPhase,
    ExploreConfig,
    PolicyConfig,
    RobustTwin,
    TwinState,
    fit_risk_head,
)
from causaltwin.twin.baselines import _baseline_risk_no_sim
from causaltwin.types import PresetName

MAX_LIVE_MEMBERS = 40
JOB_TIMEOUT_S = 180.0


class RunRequest(BaseModel):
    """POST /api/run request body."""

    preset: PresetName = "medium"
    seed: int = 42
    n_members: int = Field(default=12, ge=2, le=MAX_LIVE_MEMBERS)
    n_train: int = Field(default=10000, ge=500, le=20000)
    explore_horizon: int = Field(default=900, ge=0, le=1800)


class LiveJobManager:
    """In-process single-job runner with SSE queue, cancel event, & 180s timeout."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_job_id: str | None = None
        self._jobs: dict[str, dict[str, Any]] = {}

    def active_job_id(self) -> str | None:
        """Return currently running job ID or None."""
        with self._lock:
            return self._active_job_id

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        """Return job record metadata & result if present."""
        with self._lock:
            return self._jobs.get(job_id)

    def cancel_job(self, job_id: str) -> bool:
        """Signal running job to abort cleanly."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            job["cancel"].set()
            return True

    def start_job(self, req: RunRequest) -> str:
        """Launch background live job if idle; raises RuntimeError on busy 429."""
        with self._lock:
            if self._active_job_id is not None:
                raise RuntimeError(self._active_job_id)
            job_id = f"live_{req.preset}_s{req.seed}_{uuid.uuid4().hex[:8]}"
            cancel_ev = threading.Event()
            q: queue.Queue[dict[str, Any]] = queue.Queue()
            job = {
                "job_id": job_id,
                "request": req.model_dump(),
                "status": "running",
                "cancel": cancel_ev,
                "queue": q,
                "result": None,
                "error": None,
                "started_at": time.monotonic(),
            }
            self._jobs[job_id] = job
            self._active_job_id = job_id

        th = threading.Thread(target=self._run_worker, args=(job_id, req), daemon=True)
        th.start()
        return job_id

    def _emit(self, q: queue.Queue[dict[str, Any]], event: str, data: dict[str, Any]) -> None:
        q.put({"event": event, "data": data})

    def _check_abort(self, cancel_ev: threading.Event, t0: float) -> None:
        if cancel_ev.is_set():
            raise InterruptedError("Cancelled by client")
        if (time.monotonic() - t0) > JOB_TIMEOUT_S:
            raise TimeoutError(f"Exceeded {JOB_TIMEOUT_S:.0f}s live job limit")

    def _run_worker(self, job_id: str, req: RunRequest) -> None:
        job = self._jobs[job_id]
        q: queue.Queue[dict[str, Any]] = job["queue"]
        cancel_ev: threading.Event = job["cancel"]
        t_start_wall = time.monotonic()
        timings_ms: dict[str, float] = {}
        try:
            with telemetry_span(
                "live_job", "run_live_episode", extra={"preset": req.preset, "seed": req.seed}
            ):
                self._emit(q, "stage", {"stage": "plant_logs", "message": "Simulating logs"})
                t_s = time.perf_counter()
                plant = SCMPlant(preset=req.preset, seed=req.seed)
                df_tr = plant.run(req.n_train)
                ldf_tr, edf_tr = logs_from_run(df_tr, plant.get_events(), seed=req.seed)
                frame_tr = build_frame(ldf_tr, edf_tr)
                timings_ms["logs_ingest_ms"] = round((time.perf_counter() - t_s) * 1000.0, 2)
                self._check_abort(cancel_ev, t_start_wall)

                self._emit(q, "stage", {"stage": "risk_head", "message": "Fitting causal RiskHead"})
                t_s = time.perf_counter()
                rh = fit_risk_head(frame_tr)
                timings_ms["risk_head_ms"] = round((time.perf_counter() - t_s) * 1000.0, 2)
                self._check_abort(cancel_ev, t_start_wall)

                self._emit(
                    q,
                    "stage",
                    {"stage": "discovery", "message": f"Discovering {req.n_members} members"},
                )
                t_s = time.perf_counter()
                ens0 = build_ensemble(frame_tr, n_members=req.n_members, seed=req.seed)
                timings_ms["discovery_ms"] = round((time.perf_counter() - t_s) * 1000.0, 2)
                self._check_abort(cancel_ev, t_start_wall)

                specs = plant.knob_specs()
                sess = LivePlantSession(
                    plant, plant.snapshot(), (ldf_tr, edf_tr), seed=9000 + req.seed
                )
                ens_cur = ens0.model_copy(deep=True)
                frame_cur = frame_tr
                probe_records: list[Any] = []
                explore_events: list[EpisodeEvent] = []
                t_exp0 = int(sess.t)

                if req.explore_horizon > 0:
                    self._emit(
                        q,
                        "stage",
                        {"stage": "exploration", "message": "Running calm-window ExplorationPhase"},
                    )
                    t_s = time.perf_counter()
                    ts = TwinState(
                        ensemble=ens_cur,
                        risk_head=rh,
                        knob_specs=specs,
                        policy_cfg=PolicyConfig(rule="v2", seed=req.seed),
                    )
                    rep = ExplorationPhase(
                        sess, ts, cfg=ExploreConfig(horizon=req.explore_horizon, seed=req.seed)
                    ).run()
                    timings_ms["explore_ms"] = round((time.perf_counter() - t_s) * 1000.0, 2)
                    ens_cur = rep.ensemble
                    frame_cur = rep.frame
                    probe_records = list(rep.records)
                    explore_events = list(rep.events)
                    self._check_abort(cancel_ev, t_start_wall)

                self._emit(
                    q, "stage", {"stage": "monitor", "message": "Monitoring twin risk >= 0.30"}
                )
                t_s = time.perf_counter()
                best_t, best_r = int(sess.t), _baseline_risk_no_sim(rh, frame_cur)
                if best_r < 0.30:
                    for _ in range(0, 3000, 20):
                        self._check_abort(cancel_ev, t_start_wall)
                        sess.advance(20, source="action")
                        f_chk = sess.frame()
                        r_chk = _baseline_risk_no_sim(rh, f_chk)
                        if r_chk > best_r:
                            best_r, best_t = r_chk, int(sess.t)
                        if r_chk >= 0.30:
                            frame_cur = f_chk
                            best_t = int(sess.t)
                            break
                    else:
                        frame_cur = sess.frame()
                timings_ms["monitor_ms"] = round((time.perf_counter() - t_s) * 1000.0, 2)
                dec_t = int(sess.t) if best_r >= 0.30 else best_t

                self._emit(
                    q, "stage", {"stage": "decision", "message": "Evaluating Twin-v2 robust policy"}
                )
                t_s = time.perf_counter()
                twin = RobustTwin(ens_cur, rh, specs, PolicyConfig(rule="v2", seed=req.seed))
                dec = twin.decide(frame_cur)
                timings_ms["decide_ms"] = round((time.perf_counter() - t_s) * 1000.0, 2)
                timings_ms["total_ms"] = round((time.monotonic() - t_start_wall) * 1000.0, 2)

                final_status = (
                    "ACTED"
                    if dec.status == "RECOMMEND"
                    else ("NO_ACTION_NEEDED" if dec.status == "NO_ACTION_NEEDED" else "ESCALATED")
                )
                ev_list = list(explore_events)
                dec_msg = (
                    f"Twin-v2 decision: {dec.status} "
                    f"(risk={dec.expected_risk_before:.3f}->{dec.expected_risk_after:.3f})"
                )
                ev_list.append(
                    EpisodeEvent(
                        step_index=len(ev_list), t=dec_t, kind="decide", summary=dec_msg,
                        reasons=dec.reasons, details={"status": dec.status, "partial": dec.partial},
                    )
                )
                act_cmd = None
                if dec.action is not None:
                    a = dec.action
                    act_cmd = {
                        "t": dec_t, "knob": a.target, "value": round(float(a.value), 3),
                        "kind": a.kind, "source": "action",
                    }
                    act_msg = f"Recommended {a.target}={a.value:.2f} for {a.duration}m."
                    ev_list.append(
                        EpisodeEvent(
                            step_index=len(ev_list), t=dec_t, kind="action",
                            summary=act_msg, reasons=dec.reasons,
                        )
                    )

                trace = EpisodeTrace(
                    t0=t_exp0,
                    t_end=dec_t,
                    preset=req.preset,
                    seed=req.seed,
                    events=ev_list,
                    commands=list(sess.command_log.entries),
                    stage_timings_ms=timings_ms,
                    final_status=final_status,
                    final_decision=dec,
                    probes_executed=len(probe_records),
                    probes_aborted=sum(1 for r in probe_records if r.aborted),
                    summary_reasons=dec.reasons,
                )
                if probe_records:
                    edge_snaps, knob_tl = collect_exploration_snapshots(
                        ens0, frame_cur, probe_records, specs, t_exp0
                    )
                else:
                    edge_snaps = [build_edge_snapshot(ens0, "passive_baseline", t_exp0)]
                    knob_tl = []
                charts = build_chart_series(
                    frame_cur, rh, dec_t, knob_specs=specs,
                    edge_snapshots=edge_snaps, knob_timeline=knob_tl,
                    probe_records=probe_records, action_cmd=act_cmd,
                )
                payload = {
                    "id": job_id,
                    "kind": "live",
                    "title": f"Live Run ({req.preset}, seed {req.seed})",
                    "trace": trace.model_dump(),
                    "charts": charts,
                }
                job["status"] = "completed"
                job["result"] = payload
                self._emit(q, "complete", payload)
        except Exception as exc:
            is_abort = isinstance(exc, (InterruptedError, TimeoutError))
            job["status"] = "cancelled" if is_abort else "error"
            job["error"] = str(exc)
            self._emit(q, "error", {"status": job["status"], "detail": str(exc)})
        finally:
            with self._lock:
                if self._active_job_id == job_id:
                    self._active_job_id = None
