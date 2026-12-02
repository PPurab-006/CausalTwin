"""Build Condition X cached story episodes (A: decoy, B: blind spot, C: refusal)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causaltwin.eval import (  # noqa: E402
    ScenarioEvalResult,
    ScenarioSpec,
    evaluate_condition,
    prepare_condition,
    prepare_passive_base,
    slice_frame_causal,
)
from causaltwin.service.charts import (  # noqa: E402
    build_chart_series,
    collect_exploration_snapshots,
)
from causaltwin.twin import (  # noqa: E402
    EpisodeEvent,
    EpisodeTrace,
    ExploreConfig,
    PolicyConfig,
    RobustTwin,
    knob_ident_status,
)
from causaltwin.types import CommandEntry  # noqa: E402


def _build_story_payload(
    *,
    ep_id: str,
    story: str,
    title: str,
    subtitle: str,
    rule_text: str,
    cond: Any,
    ev_res: ScenarioEvalResult,
    passive_unid: set[str],
    state_idx: int | None,
    edge_snaps: list[dict[str, Any]],
    knob_tl: list[dict[str, Any]],
) -> dict[str, Any]:
    agg = {
        "n_states": ev_res.summaries["Twin-v2"].n_states,
        "summaries": {k: v.model_dump() for k, v in ev_res.summaries.items()},
        "paired_v2_vs_sgb": ev_res.paired_v2_vs_sgb.model_dump(),
    }
    agg_v2 = ev_res.summaries["Twin-v2"].model_dump()
    if state_idx is None:
        return {
            "id": ep_id, "story": story, "title": title, "subtitle": subtitle,
            "selection_rule": rule_text, "no_matching_state": True,
            "message": "no matching state", "trace": None, "charts": None,
            "exploration": {"edge_snapshots": edge_snaps, "knob_timeline": knob_tl},
            "evaluation_only": {
                "label": "EVALUATION-ONLY ORACLE DATA (precomputed benchmark; unseen by live twin)",
                "scenario_aggregate": agg, "scenario_aggregate_twin_v2": agg_v2,
            },
        }

    t_cur, _, p0 = cond.snaps[state_idx]
    f_sl = slice_frame_causal(cond.eval_frame_all, t_cur)
    twin = RobustTwin(
        cond.init_ensemble,
        cond.risk_head,
        cond.knob_specs,
        PolicyConfig(rule="v2", seed=cond.spec.seed),
    )
    dec = twin.decide(f_sl)
    final_status = (
        "ACTED"
        if dec.status == "RECOMMEND"
        else ("NO_ACTION_NEEDED" if dec.status == "NO_ACTION_NEEDED" else "ESCALATED")
    )

    er = cond.explore_report
    t0_exp = er.t_start if er is not None else int(cond.spec.n_train)
    events = list(er.events) if er is not None else []
    events.append(
        EpisodeEvent(
            step_index=len(events),
            t=t_cur,
            kind="decide",
            summary=(
                f"Twin-v2 decision: {dec.status} "
                f"(risk={dec.expected_risk_before:.3f}->{dec.expected_risk_after:.3f})"
            ),
            reasons=dec.reasons,
            details={"status": dec.status, "partial": dec.partial},
        )
    )
    act_cmd = None
    cmds = [
        CommandEntry(
            t=int(r.t), knob=str(r.knob), value=float(r.value),
            kind=str(r.kind), source=str(r.source),  # type: ignore[arg-type]
        )
        for r in f_sl.commands.itertuples(index=False)
    ]
    if dec.action is not None:
        a = dec.action
        act_cmd = {
            "t": t_cur, "knob": a.target, "value": round(float(a.value), 3),
            "kind": a.kind, "source": "action",
        }
        cmds.append(
            CommandEntry(t=t_cur, knob=a.target, value=float(a.value), kind=a.kind, source="action")
        )
        events.append(
            EpisodeEvent(
                step_index=len(events), t=t_cur, kind="action",
                summary=f"Recommended {a.target}={a.value:.2f} for {a.duration}m.",
                reasons=dec.reasons,
            )
        )

    trace = EpisodeTrace(
        t0=t0_exp, t_end=t_cur, preset=cond.spec.preset, seed=cond.spec.seed,
        events=events, commands=cmds,
        stage_timings_ms=dict(er.timings_ms) if er is not None else {},
        final_status=final_status, final_decision=dec,
        probes_executed=er.probes_attempted if er is not None else 0,
        probes_aborted=er.probes_aborted if er is not None else 0,
        summary_reasons=dec.reasons,
    )
    charts = build_chart_series(
        f_sl, cond.risk_head, t_cur, knob_specs=cond.knob_specs,
        edge_snapshots=edge_snaps, knob_timeline=knob_tl,
        probe_records=er.records if er is not None else None, action_cmd=act_cmd,
    )
    per_pol = {
        pname: ev_res.outcomes[pname][state_idx].model_dump()
        for pname in ev_res.outcomes
    }
    ob_out = ev_res.outcomes["OracleBest"][state_idx]
    return {
        "id": ep_id,
        "story": story,
        "title": title,
        "subtitle": subtitle,
        "selection_rule": rule_text,
        "no_matching_state": False,
        "passive_unidentified_knobs": sorted(passive_unid),
        "trace": trace.model_dump(),
        "charts": charts,
        "evaluation_only": {
            "label": "EVALUATION-ONLY ORACLE DATA (precomputed benchmark; unseen by live twin)",
            "p0_oracle": round(float(p0), 4),
            "oracle_best_benefit": round(float(ob_out.benefit), 4),
            "oracle_best_action": (
                f"{ob_out.action_knob}={ob_out.action_value:.2f}"
                if ob_out.action_knob and ob_out.action_value is not None
                else "none"
            ),
            "policies": per_pol,
            "scenario_aggregate": agg,
            "scenario_aggregate_twin_v2": agg_v2,
        },
    }


def _story_definitions() -> list[tuple[str, str, str, str, str, str, int]]:
    return [
        (
            "story_a_decoy", "A", "Decoy Rejected (medium, seed 42)",
            "CorrelationBot chooses aux_fan while Twin-v2 prevents failure on another lever",
            "First state (medium seed 42) where CorrelationBot acts on aux_fan and "
            "Twin-v2 acts on another knob with oracle benefit >= 0.20.",
            "medium", 42,
        ),
        (
            "story_b_experiment", "B", "Blind Spot Found by Experiment (medium, seed 7)",
            "Calm-window probe resolves unidentified temp_sp and unlocks intervention",
            "Exploration timeline (medium seed 7) plus first state where Twin-v2 acts on "
            "a knob that was unidentified before exploration.",
            "medium", 7,
        ),
        (
            "story_c_refusal", "C", "Principled Refusal (hard, seed 42)",
            "Twin-v2 abstains when uncertainty or harm bounds forbid safe action",
            "First state (hard seed 42) where Twin-v2 refuses; includes OracleBest benefit.",
            "hard", 42,
        ),
    ]


def build_stories(
    *, smoke: bool = False, out_dir: Path = ROOT / "data" / "episodes"
) -> dict[str, Any]:
    """Generate cached DEV stories A, B, and C cleanly under `out_dir`."""
    n_tr, n_mem, n_ev, n_or, exp_h, max_search = (
        (3000, 6, 8, 60, 300, 3500) if smoke else (10000, 30, 12, 200, 900, 5000)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    for ep_id, story_k, title, sub, rule_txt, preset, seed in _story_definitions():
        sp = ScenarioSpec(
            preset=preset,  # type: ignore[arg-type]
            seed=seed,
            n_train=n_tr,
            n_eval=n_ev,
            n_members=n_mem,
            explore_horizon=exp_h,
            oracle_n_seeds=n_or,
            max_search_steps=max_search,
        )
        base = prepare_passive_base(sp)
        st_passive = knob_ident_status(base.frame_tr, graph=None, knob_specs=base.knob_specs)
        passive_unid = {k for k, v in st_passive.items() if v == "unidentified"}
        cond = prepare_condition(base, "X", ExploreConfig(horizon=exp_h, seed=seed))
        ev_res = evaluate_condition(cond)
        er = cond.explore_report
        edge_snaps, knob_tl = collect_exploration_snapshots(
            base.ensemble,
            er.frame if er is not None else cond.init_frame,
            er.records if er is not None else [],
            cond.knob_specs,
            er.t_start if er is not None else n_tr,
        )

        cb_outs = ev_res.outcomes["CorrelationBot"]
        v2_outs = ev_res.outcomes["Twin-v2"]
        idx_match: int | None = None
        for i in range(len(v2_outs)):
            cb_o, v2_o = cb_outs[i], v2_outs[i]
            if story_k == "A":
                if (
                    cb_o.acted
                    and cb_o.action_knob == "aux_fan"
                    and v2_o.acted
                    and v2_o.action_knob != "aux_fan"
                    and v2_o.benefit >= 0.20
                ):
                    idx_match = i
                    break
            elif story_k == "B":
                if v2_o.acted and v2_o.action_knob in passive_unid:
                    idx_match = i
                    break
            elif story_k == "C":
                if not v2_o.acted or v2_o.status.startswith("REFUSE"):
                    idx_match = i
                    break

        payload = _build_story_payload(
            ep_id=ep_id,
            story=story_k,
            title=title,
            subtitle=sub,
            rule_text=rule_txt,
            cond=cond,
            ev_res=ev_res,
            passive_unid=passive_unid,
            state_idx=idx_match,
            edge_snaps=edge_snaps,
            knob_tl=knob_tl,
        )
        out_file = out_dir / f"{ep_id}.json"
        out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        summary[ep_id] = {
            "matched_idx": idx_match,
            "no_matching_state": payload["no_matching_state"],
            "n_states": len(v2_outs),
        }
        print(
            f"[{ep_id}] matched_idx={idx_match} / {len(v2_outs)} states "
            f"(no_match={payload['no_matching_state']}) -> {out_file}",
            flush=True,
        )
    return summary


def main() -> int:
    """CLI entrypoint supporting `--smoke` and full cache generation."""
    parser = argparse.ArgumentParser(description="Build cached CausalTwin story episodes.")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke build (< 3 min).")
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "episodes"))
    args = parser.parse_args()
    build_stories(smoke=args.smoke, out_dir=Path(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
