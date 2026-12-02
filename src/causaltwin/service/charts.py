"""Chart series, edge-table snapshots, and knob-status timeline helpers (zero oracle)."""

from __future__ import annotations

from typing import Any

import numpy as np

from causaltwin.discovery.ensemble import GraphEnsemble
from causaltwin.eval import slice_frame_causal
from causaltwin.ingest.grid import TwinFrame
from causaltwin.twin import (
    ProbeResult,
    RiskHead,
    infer_alarm_limit,
    knob_ident_status,
    update_ensemble,
)
from causaltwin.twin.baselines import _baseline_risk_no_sim
from causaltwin.twin.explore import ExploreRecord
from causaltwin.types import KnobSpec


def build_edge_snapshot(
    ensemble: GraphEnsemble,
    label: str,
    t: int,
    max_edges: int = 40,
) -> dict[str, Any]:
    """Summarize ensemble edges cleanly for UI visualization & before/after diffs."""
    df = ensemble.edge_table()
    rows: list[dict[str, Any]] = []
    if not df.empty:
        for r in df.itertuples(index=False):
            src = str(r.source)
            tgt = str(r.target)
            rows.append(
                {
                    "source": src,
                    "target": tgt,
                    "lag": int(r.lag),
                    "stability": round(float(r.stability), 4),
                    "sign": int(r.sign),
                    "coef_mean": round(float(r.mean_coef), 4),
                    "coef_std": round(float(r.std_coef), 4),
                    "low_resolution": bool(r.low_resolution),
                    "decoy": (src == "aux_fan" and tgt == "temp_core"),
                }
            )
    rows.sort(key=lambda x: (-x["stability"], -abs(x["coef_mean"]), x["source"], x["target"]))
    decoy_rows = [e for e in rows if e["decoy"]]
    decoy_stab = max((e["stability"] for e in decoy_rows), default=0.0)
    cross_rows = [e for e in rows if e["source"] != e["target"]]
    kept = list(cross_rows[:max_edges])
    seen = {(e["source"], e["target"], e["lag"]) for e in kept}
    knobs = ("temp_sp", "coolant_flow", "feed_rate", "aux_fan")
    must_keep = [
        e
        for e in cross_rows
        if e["decoy"] or (e["source"] in knobs and e["target"] == "temp_core")
    ]
    for e in must_keep:
        key = (e["source"], e["target"], e["lag"])
        if key not in seen:
            kept.append(e)
            seen.add(key)
    return {
        "label": label,
        "t": int(t),
        "n_members": len(ensemble.members),
        "decoy_stability": round(decoy_stab, 4),
        "edges": kept,
    }


def collect_exploration_snapshots(
    init_ensemble: GraphEnsemble,
    frame_after_explore: TwinFrame,
    records: list[ExploreRecord],
    knob_specs: dict[str, KnobSpec],
    t_explore_start: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reconstruct exact before/after `update_ensemble` snapshots and knob timelines."""
    cur_ens = init_ensemble.model_copy(deep=True)
    f_before = slice_frame_causal(frame_after_explore, t_explore_start)
    edge_snaps = [build_edge_snapshot(cur_ens, "passive_baseline", t_explore_start)]
    knob_tl = [
        {
            "label": "passive_baseline",
            "t": int(t_explore_start),
            "statuses": knob_ident_status(f_before, graph=None, knob_specs=knob_specs),
        }
    ]
    for i, rec in enumerate(records, start=1):
        f_sub = slice_frame_causal(frame_after_explore, rec.t_end)
        cmd = f_sub.commanded(rec.knob, source="probe")
        idx_pre = max(0, rec.t_start - f_sub.t0 - 1)
        col_k = f_sub.values[:, f_sub.col_index(rec.knob)]
        pre_val = float(col_k[idx_pre]) if np.isfinite(col_k[idx_pre]) else 0.0
        if not np.isfinite(pre_val):
            fin_k = cmd[np.isfinite(cmd)]
            pre_val = float(fin_k[0]) if fin_k.size > 0 else 0.0
        pr = ProbeResult(
            knob=rec.knob,
            amplitude=rec.amplitude,
            duration_planned=rec.duration_planned,
            steps_run=rec.steps_run,
            aborted=rec.aborted,
            reason=rec.reason,
            pre_probe_value=pre_val,
            alarm_limit_used=infer_alarm_limit(f_sub),
            t_start=rec.t_start,
            t_end=rec.t_end,
            commands=[],
        )
        upd = update_ensemble(cur_ens, f_sub, pr)
        cur_ens = upd.ensemble
        lbl = f"probe_{i}_{rec.knob}"
        edge_snaps.append(build_edge_snapshot(cur_ens, lbl, rec.t_end))
        knob_tl.append(
            {
                "label": lbl,
                "t": int(rec.t_end),
                "statuses": dict(upd.knob_status),
            }
        )
    return edge_snaps, knob_tl


def build_chart_series(
    frame: TwinFrame,
    risk_head: RiskHead,
    dec_t: int,
    *,
    knob_specs: dict[str, KnobSpec],
    edge_snapshots: list[dict[str, Any]] | None = None,
    knob_timeline: list[dict[str, Any]] | None = None,
    probe_records: list[ExploreRecord] | None = None,
    action_cmd: dict[str, Any] | None = None,
    window_before: int = 240,
) -> dict[str, Any]:
    """Compute chart time-series cleanly from TwinFrame + RiskHead without oracle calls."""
    t_min_win = max(frame.t0 + 60, dec_t - window_before)
    if probe_records:
        t_min_win = max(frame.t0 + 60, min(t_min_win, probe_records[0].t_start - 30))
    t_max_win = min(frame.t0 + len(frame) - 1, dec_t)

    # Sample uniformly (every 2 steps near decision, every 10 steps far away) to keep payload light
    ts_grid: list[int] = []
    for t_val in range(t_min_win, t_max_win + 1):
        near_dec = (dec_t - t_val) <= 90
        near_probe = any(r.t_start - 10 <= t_val <= r.t_end + 10 for r in (probe_records or ()))
        if t_val == dec_t or near_dec or near_probe or (t_val % 10 == 0):
            ts_grid.append(t_val)

    tc_idx = frame.col_index("temp_core")
    cf_idx = frame.col_index("coolant_flow")
    fr_idx = frame.col_index("feed_rate")
    tsp_idx = frame.col_index("temp_sp")
    fan_idx = frame.col_index("aux_fan")

    series_t: list[int] = []
    temp_core: list[float] = []
    coolant_flow: list[float] = []
    feed_rate: list[float] = []
    temp_sp: list[float] = []
    aux_fan: list[float] = []
    twin_risk: list[float] = []

    for t_val in ts_grid:
        row_i = int(t_val - frame.t0)
        sl = slice_frame_causal(frame, t_val)
        series_t.append(t_val)
        temp_core.append(round(float(frame.values[row_i, tc_idx]), 3))
        coolant_flow.append(round(float(frame.values[row_i, cf_idx]), 3))
        feed_rate.append(round(float(frame.values[row_i, fr_idx]), 3))
        temp_sp.append(round(float(frame.values[row_i, tsp_idx]), 3))
        aux_fan.append(round(float(frame.values[row_i, fan_idx]), 3))
        twin_risk.append(round(float(_baseline_risk_no_sim(risk_head, sl)), 4))

    cmds_out: list[dict[str, Any]] = []
    if not frame.commands.empty:
        sub_c = frame.commands[
            (frame.commands["t"] >= t_min_win) & (frame.commands["t"] <= t_max_win)
        ]
        for r in sub_c.itertuples(index=False):
            cmds_out.append(
                {
                    "t": int(r.t),
                    "knob": str(r.knob),
                    "value": round(float(r.value), 3),
                    "kind": str(r.kind),
                    "source": str(r.source),
                }
            )
    if action_cmd:
        cmds_out.append(action_cmd)

    evs_out: list[dict[str, Any]] = []
    if not frame.events.empty:
        sub_e = frame.events[(frame.events["t"] >= t_min_win) & (frame.events["t"] <= t_max_win)]
        for r in sub_e.itertuples(index=False):
            evs_out.append({"t": int(r.t), "event_type": str(r.event_type)})

    final_st = knob_ident_status(slice_frame_causal(frame, dec_t), knob_specs=knob_specs)
    tl = list(knob_timeline or [])
    tl.append({"label": "at_decision", "t": int(dec_t), "statuses": final_st})

    return {
        "t_min": int(t_min_win),
        "t_max": int(t_max_win),
        "t_decision": int(dec_t),
        "alarm_limit": round(float(infer_alarm_limit(frame)), 3),
        "t": series_t,
        "temp_core": temp_core,
        "coolant_flow": coolant_flow,
        "feed_rate": feed_rate,
        "temp_sp": temp_sp,
        "aux_fan": aux_fan,
        "twin_risk": twin_risk,
        "commands": cmds_out,
        "events": evs_out,
        "knob_status_timeline": tl,
        "edge_snapshots": list(edge_snapshots or []),
    }
