"""FastAPI application serving CausalTwin API endpoints & offline control-room UI."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from causaltwin.narrate import LLMNarrator
from causaltwin.service.runner import LiveJobManager, RunRequest
from causaltwin.service.scoreboard import load_scoreboard
from causaltwin.telemetry import probe_hardware, summarize_telemetry

ROOT = Path(__file__).resolve().parents[3]
EPISODES_DIR = ROOT / "data" / "episodes"
SCOREBOARD_JSON = ROOT / "data" / "scoreboard.json"
GATE5_TXT = ROOT / "reports" / "gate5_full.txt"
LIMITATIONS_PATH = ROOT / "LIMITATIONS.md"
WEB_DIR = ROOT / "web"


class NarrateRequest(BaseModel):
    """POST /api/narrate request payload."""

    episode_id: str | None = None
    job_id: str | None = None
    refresh: bool = False


def _load_limitations(path: Path = LIMITATIONS_PATH) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _load_episode_files(episodes_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not episodes_dir.exists():
        return out
    for p in sorted(episodes_dir.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            ep_id = str(data.get("id") or p.stem)
            out[ep_id] = data
        except Exception:
            continue
    return out


def create_app(
    *,
    episodes_dir: Path = EPISODES_DIR,
    scoreboard_json: Path = SCOREBOARD_JSON,
    gate5_txt: Path = GATE5_TXT,
    limitations_path: Path = LIMITATIONS_PATH,
    web_dir: Path = WEB_DIR,
    narrator: LLMNarrator | None = None,
) -> FastAPI:
    """Create configured FastAPI app instance."""
    app = FastAPI(title="CausalTwin", version="0.1.0")
    manager = LiveJobManager()
    nar = narrator if narrator is not None else LLMNarrator()

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        eps = _load_episode_files(episodes_dir)
        hw = probe_hardware()
        return {
            "status": "ok",
            "active_job": manager.active_job_id(),
            "cached_scenarios": len(eps),
            "hardware": hw,
            "limitations_markdown": _load_limitations(limitations_path),
        }

    @app.get("/api/scenarios")
    def scenarios() -> dict[str, Any]:
        eps = _load_episode_files(episodes_dir)
        items = []
        for ep_id, data in eps.items():
            tr = data.get("trace") or {}
            dec = tr.get("final_decision") or {}
            items.append(
                {
                    "id": ep_id,
                    "story": data.get("story", ep_id),
                    "title": data.get("title", ep_id),
                    "subtitle": data.get("subtitle", ""),
                    "preset": tr.get("preset"),
                    "seed": tr.get("seed"),
                    "final_status": tr.get("final_status"),
                    "decision_status": dec.get("status"),
                    "no_matching_state": bool(data.get("no_matching_state", False)),
                    "has_evaluation_only": "evaluation_only" in data,
                }
            )
        return {
            "scenarios": items,
            "limitations_markdown": _load_limitations(limitations_path),
        }

    @app.get("/api/episode/{ep_id}")
    def get_episode(ep_id: str) -> dict[str, Any]:
        eps = _load_episode_files(episodes_dir)
        if ep_id in eps:
            return eps[ep_id]
        job = manager.get_job(ep_id)
        if job is not None and job.get("result") is not None:
            return dict(job["result"])
        raise HTTPException(status_code=404, detail=f"Episode '{ep_id}' not found")

    @app.get("/api/scoreboard")
    def scoreboard() -> dict[str, Any]:
        return load_scoreboard(scoreboard_json, gate5_txt).model_dump()

    @app.get("/api/telemetry")
    def telemetry() -> dict[str, Any]:
        return summarize_telemetry(print_summary=False)

    @app.post("/api/run")
    def run_live(req: RunRequest) -> dict[str, Any]:
        try:
            job_id = manager.start_job(req)
        except RuntimeError as active:
            return JSONResponse(
                status_code=429,
                content={"detail": f"Another live job is already running: {active}"},
            )  # type: ignore[return-value]
        return {"job_id": job_id, "status": "running"}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        if not manager.cancel_job(job_id):
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        return {"job_id": job_id, "status": "cancelling"}

    @app.get("/api/jobs/{job_id}/events")
    async def job_events(job_id: str, request: Request) -> StreamingResponse:
        job = manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")

        async def _stream() -> Any:
            q = job["queue"]
            while True:
                if await request.is_disconnected():
                    manager.cancel_job(job_id)
                    break
                try:
                    item = q.get_nowait()
                    ev = item["event"]
                    yield f"event: {ev}\ndata: {json.dumps(item['data'])}\n\n"
                    if ev in ("complete", "error"):
                        break
                except Exception:
                    if job["status"] != "running" and q.empty():
                        break
                    await asyncio.sleep(0.1)

        return StreamingResponse(_stream(), media_type="text/event-stream")

    @app.post("/api/narrate")
    def narrate(req: NarrateRequest) -> dict[str, Any]:
        target_id = req.episode_id or req.job_id
        if not target_id:
            raise HTTPException(status_code=422, detail="Provide episode_id or job_id")
        payload: dict[str, Any] | None = None
        eps = _load_episode_files(episodes_dir)
        if target_id in eps:
            payload = eps[target_id]
        else:
            job = manager.get_job(target_id)
            if job is not None and job.get("result") is not None:
                payload = job["result"]
        if payload is None:
            raise HTTPException(status_code=404, detail=f"Episode/job '{target_id}' not found")

        tr = payload.get("trace")
        if tr is None:
            raise HTTPException(status_code=422, detail="Episode has no trace (no matching state)")
        ev_only = payload.get("evaluation_only") or {}
        sb_row = ev_only.get("scenario_aggregate_twin_v2")
        res = nar.narrate(
            tr,
            decision=tr.get("final_decision"),
            scoreboard_row=sb_row,
            scenario_id=target_id,
            refresh=req.refresh,
        )
        return {
            "narration": res.text,
            "audit": res.audit.model_dump(),
            "mode": res.mode,
            "model": res.model,
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "latency_ms": res.latency_ms,
            "cached": res.cached,
            "facts": [f.model_dump() for f in res.facts],
        }

    if web_dir.exists():

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(web_dir / "index.html")

        app.mount("/", StaticFiles(directory=str(web_dir)), name="web")

    return app


app = create_app()
