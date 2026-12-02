"""Submission measurement runner (`--smoke` & full) tracing telemetry JSONL cleanly."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causaltwin.discovery import build_ensemble  # noqa: E402
from causaltwin.ingest import build_frame  # noqa: E402
from causaltwin.narrate import LLMNarrator  # noqa: E402
from causaltwin.narrate.narrator import _read_api_key_from_env  # noqa: E402
from causaltwin.plant import LivePlantSession, SCMPlant  # noqa: E402
from causaltwin.plant.logs import logs_from_run  # noqa: E402
from causaltwin.plant.variants import perturbed  # noqa: E402
from causaltwin.service.charts import build_chart_series, collect_exploration_snapshots  # noqa: E402
from causaltwin.telemetry import summarize_telemetry, telemetry_span  # noqa: E402
from causaltwin.twin import (  # noqa: E402
    EpisodeEvent,
    EpisodeTrace,
    ExplorationPhase,
    ExploreConfig,
    PolicyConfig,
    RobustTwin,
    TwinState,
    fit_risk_head,
)
from causaltwin.twin.baselines import _baseline_risk_no_sim  # noqa: E402


def _run_one_scenario(
    *,
    sid: str,
    preset: str,
    seed: int,
    use_perturbed: bool,
    perturb_seed: int,
    n_train: int,
    n_members: int,
    explore_horizon: int,
    narrator: LLMNarrator,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    with telemetry_span("e2e_scenario", sid, extra={"preset": preset, "seed": seed}):
        plant = (
            perturbed(preset=preset, seed=perturb_seed, scale=0.2, plant_seed=seed)  # type: ignore[arg-type]
            if use_perturbed
            else SCMPlant(preset=preset, seed=seed)  # type: ignore[arg-type]
        )
        with telemetry_span("logs_ingest", sid):
            df_tr = plant.run(n_train)
            ldf_tr, edf_tr = logs_from_run(df_tr, plant.get_events(), seed=seed)
            frame_tr = build_frame(ldf_tr, edf_tr)

        with telemetry_span("risk_head", sid):
            rh = fit_risk_head(frame_tr)

        with telemetry_span("discovery", sid):
            ens0 = build_ensemble(frame_tr, n_members=n_members, seed=seed)

        specs = plant.knob_specs()
        sess = LivePlantSession(plant, plant.snapshot(), (ldf_tr, edf_tr), seed=9000 + seed)
        t_exp0 = int(sess.t)
        ts = TwinState(
            ensemble=ens0.model_copy(deep=True),
            risk_head=rh,
            knob_specs=specs,
            policy_cfg=PolicyConfig(rule="v2", seed=seed),
        )
        with telemetry_span("explore_phase", sid):
            rep = ExplorationPhase(
                sess, ts, cfg=ExploreConfig(horizon=explore_horizon, seed=seed)
            ).run()

        frame_cur = rep.frame
        ens_cur = rep.ensemble
        with telemetry_span("monitor", sid):
            best_r = _baseline_risk_no_sim(rh, frame_cur)
            if best_r < 0.30:
                for _ in range(0, 1000, 20):
                    sess.advance(20, source="action")
                    f_chk = sess.frame()
                    r_chk = _baseline_risk_no_sim(rh, f_chk)
                    if r_chk >= 0.30:
                        frame_cur = f_chk
                        break
                else:
                    frame_cur = sess.frame()
        dec_t = int(sess.t)

        with telemetry_span("decision", sid):
            twin = RobustTwin(ens_cur, rh, specs, PolicyConfig(rule="v2", seed=seed))
            dec = twin.decide(frame_cur)

        final_st = (
            "ACTED"
            if dec.status == "RECOMMEND"
            else ("NO_ACTION_NEEDED" if dec.status == "NO_ACTION_NEEDED" else "ESCALATED")
        )
        ev_list = list(rep.events) + [
            EpisodeEvent(
                step_index=len(rep.events), t=dec_t, kind="decide",
                summary=f"Twin-v2 decision: {dec.status}", reasons=dec.reasons,
            )
        ]
        trace = EpisodeTrace(
            t0=t_exp0, t_end=dec_t, preset=preset, seed=seed, events=ev_list,
            commands=list(sess.command_log.entries), stage_timings_ms={},
            final_status=final_st, final_decision=dec,
            probes_executed=rep.probes_attempted, probes_aborted=rep.probes_aborted,
            summary_reasons=dec.reasons,
        )
        edge_snaps, knob_tl = collect_exploration_snapshots(
            ens0, frame_cur, rep.records, specs, t_exp0
        )
        _ = build_chart_series(
            frame_cur, rh, dec_t, knob_specs=specs,
            edge_snapshots=edge_snaps, knob_timeline=knob_tl, probe_records=rep.records,
        )
        nar = narrator.narrate(trace, decision=dec, scenario_id=sid, refresh=True)
    return {
        "scenario_id": sid,
        "preset": preset,
        "seed": seed,
        "use_perturbed": use_perturbed,
        "decision_status": dec.status,
        "narration_mode": nar.mode,
        "narration_audit": nar.audit.status,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def run_submission_measurement(*, smoke: bool = False, out_dir: Path = ROOT / "submission") -> int:
    """Execute 3 service scenarios, read telemetry JSONL, and write FIELDS.md & metrics.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    telem_dir = out_dir / ("telemetry_smoke" if smoke else "telemetry")
    for fn in ("spans.jsonl", "llm_usage.jsonl"):
        p = telem_dir / fn
        if p.exists():
            p.unlink()

    n_tr, n_mem, exp_h = (1500, 4, 150) if smoke else (10000, 30, 900)
    narrator = LLMNarrator(log_dir=telem_dir)
    has_key = _read_api_key_from_env() is not None
    sc_specs = [
        ("medium_s42", "medium", 42, False, 1001),
        ("hard_s42", "hard", 42, False, 1001),
        ("perturbed_s2001_11", "medium", 11, True, 2001),
    ]
    prev_env = os.environ.get("CAUSALTWIN_TELEMETRY_DIR")
    os.environ["CAUSALTWIN_TELEMETRY_DIR"] = str(telem_dir)
    try:
        sc_runs = [
            _run_one_scenario(
                sid=sid, preset=pre, seed=sd, use_perturbed=pert, perturb_seed=ps,
                n_train=n_tr, n_members=n_mem, explore_horizon=exp_h, narrator=narrator,
            )
            for sid, pre, sd, pert, ps in sc_specs
        ]
    finally:
        if prev_env is None:
            os.environ.pop("CAUSALTWIN_TELEMETRY_DIR", None)
        else:
            os.environ["CAUSALTWIN_TELEMETRY_DIR"] = prev_env

    telem = summarize_telemetry(log_dir=telem_dir, print_summary=False)
    spans_path = telem_dir / "spans.jsonl"
    span_rows = [
        json.loads(line)
        for line in spans_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    e2e_durs = [float(r["duration_ms"]) for r in span_rows if r.get("stage") == "e2e_scenario"]
    e2e_p50 = round(float(np.percentile(e2e_durs, 50)), 2) if e2e_durs else 0.0
    e2e_p95 = round(float(np.percentile(e2e_durs, 95)), 2) if e2e_durs else 0.0

    llm_path = telem_dir / "llm_usage.jsonl"
    llm_rows = (
        [
            json.loads(line)
            for line in llm_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if llm_path.exists()
        else []
    )
    tok_out: dict[str, Any] = {}
    for s in sc_runs:
        sid = s["scenario_id"]
        matches = [r for r in llm_rows if r.get("scenario_id") == sid]
        if matches and has_key:
            tok_out[sid] = {
                "prompt_tokens": sum(int(r["prompt_tokens"]) for r in matches),
                "completion_tokens": sum(int(r["completion_tokens"]) for r in matches),
                "latency_ms": round(sum(float(r["latency_ms"]) for r in matches), 2),
                "model": matches[-1].get("model"),
            }
        else:
            tok_out[sid] = "n/a (template narrator)"

    hw = telem["hardware"]
    metrics = {
        "mode": "smoke" if smoke else "full",
        "telemetry_dir": str(telem_dir),
        "models": {
            "causal_discovery": "In-house PCMCI-style PC + OLS ensemble (no external ML package)",
            "risk_head": (
                "In-house L2-regularized logistic regression with hinge splines + Platt scaling; "
                "no neural training"
            ),
            "narrator_llm": (
                f"{narrator.model} via Anthropic Messages API"
                if has_key
                else "TemplateNarrator (deterministic; no ANTHROPIC_API_KEY configured)"
            ),
        },
        "datasets": {
            "source": "Synthetic SCMPlant generator + perturbed cross-coupling variants",
            "scenarios": [
                {
                    "id": s["scenario_id"], "preset": s["preset"],
                    "seed": s["seed"], "perturbed": s["use_perturbed"],
                }
                for s in sc_runs
            ],
            "external_data": "None (HAI and TEP scoped only; not integrated)",
        },
        "hardware": {
            "gpu_name": hw["gpu_name"],
            "vram_total_mb": hw["vram_total_mb"],
            "vram_used_mb": hw["vram_used_mb"],
            "note": "GPU present, not used: the pipeline is CPU-only",
        },
        "stages_ms": telem["stages"],
        "e2e_latency_ms": {"p50": e2e_p50, "p95": e2e_p95, "per_scenario": e2e_durs},
        "tokens_per_scenario": tok_out,
        "scenarios": sc_runs,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    md = [
        "# CausalTwin Submission Technical Fields",
        "",
        f"- **Run mode**: `{metrics['mode']}` (traceable to `{telem_dir}` JSONL)",
        (
            f"- **Models & Providers**: RiskHead = {metrics['models']['risk_head']}; "
            f"Narrator = {metrics['models']['narrator_llm']}"
        ),
        (
            f"- **Datasets**: {metrics['models']['causal_discovery']}; "
            f"{metrics['datasets']['source']}; {metrics['datasets']['external_data']}"
        ),
        (
            f"- **Hardware**: `{hw['gpu_name']}` "
            f"(VRAM `{hw['vram_used_mb']:.0f}/{hw['vram_total_mb']:.0f} MB`) — "
            f"**GPU present, not used: the pipeline is CPU-only**."
        ),
        f"- **End-to-End Scenario Latency**: `p50={e2e_p50:.2f} ms`, `p95={e2e_p95:.2f} ms`",
        "",
        "## Per-Component Telemetry Latency (ms)",
        "| Stage | Count | Mean (ms) | p95 (ms) | Total (ms) |",
        "|---|---:|---:|---:|---:|",
        *[
            f"| `{st}` | {v['count']} | {v['mean_ms']:.2f} | "
            f"{v['p95_ms']:.2f} | {v['total_ms']:.2f} |"
            for st, v in sorted(telem["stages"].items())
        ],
        "",
        "## Token Usage Per Scenario",
        *[f"- `{k}`: `{v}`" for k, v in tok_out.items()],
    ]
    (out_dir / "FIELDS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'metrics.json'} and {out_dir / 'FIELDS.md'}")
    return 0


def main() -> int:
    """CLI supporting `--smoke` and full submission measurement."""
    parser = argparse.ArgumentParser(
        description="Measure CausalTwin service telemetry for submission."
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", default=str(ROOT / "submission"))
    args = parser.parse_args()
    return run_submission_measurement(smoke=args.smoke, out_dir=Path(args.out_dir))


if __name__ == "__main__":
    raise SystemExit(main())
