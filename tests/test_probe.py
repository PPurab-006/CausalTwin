"""Unit and integration tests for Batch 4 active probing and closed-loop execution."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from causaltwin.discovery import GraphEnsemble, LaggedEdge, LaggedGraph
from causaltwin.discovery.ensemble import EnsembleMember
from causaltwin.ingest import TwinFrame, build_frame
from causaltwin.plant import LivePlantSession, SCMPlant
from causaltwin.plant.logs import logs_from_run
from causaltwin.twin.closedloop import ProbeThenActConfig, ProbeThenActTwin
from causaltwin.twin.effects import evaluate_candidates
from causaltwin.twin.policy import Decision, PolicyConfig, RobustTwin
from causaltwin.twin.probe_exec import AbortConfig, ProbeResult, execute_probe
from causaltwin.twin.probe_plan import (
    ProbePlan,
    ProbePlannerConfig,
    generate_prbs_schedule,
    plan_probe,
)
from causaltwin.twin.probe_update import ProbeUpdateConfig, update_ensemble
from causaltwin.twin.risk import fit_risk_head
from causaltwin.twin.simulate import is_value_supported, knob_ident_status
from causaltwin.types import CommandEntry, CommandLog


def _toy_confounded(
    *, probe_knob: str, seed: int = 11
) -> tuple[TwinFrame, GraphEnsemble, ProbeResult]:
    """Toy confounded system where passive OLS > 2x biased and PRBS recovers true slope."""
    rng = np.random.default_rng(seed)
    n_obs, n_probe = 240, 24
    total = n_obs + n_probe
    u, k, z, y = (np.zeros(total, dtype=np.float64) for _ in range(4))
    for t in range(1, total):
        u[t] = 0.6 * u[t - 1] + 0.5 * rng.normal()
        if t < n_obs:
            k[t] = 1.5 * u[t - 1] + 0.15 * rng.normal()
        z[t] = 0.2 * z[t - 1] + 0.3 * rng.normal()

    sched = generate_prbs_schedule(0.0, 2.5, n_probe, -3.0, 3.0, min_dwell=4, seed=seed)
    cmd_log = CommandLog()
    if probe_knob == "temp_sp":
        k[n_obs:] = np.asarray(sched, dtype=np.float64)
    elif probe_knob == "aux_fan":
        z[n_obs:] = np.asarray(sched, dtype=np.float64)
    for step_idx, val in enumerate(sched):
        cmd_log.append(
            CommandEntry(
                t=n_obs + step_idx, knob=probe_knob, value=float(val),
                kind="override", source="probe",
            )
        )
    for t in range(1, total):
        y[t] = 0.4 * y[t - 1] + 0.5 * k[t - 1] + 2.0 * u[t - 1] + 0.2 * rng.normal()

    x_pas = np.column_stack([np.ones(n_obs - 1), y[: n_obs - 1], k[: n_obs - 1]])
    b_pas, _, _, _ = np.linalg.lstsq(x_pas, y[1:n_obs], rcond=None)
    assert abs(float(b_pas[2])) > 2.0 * 0.5

    rows = [
        row
        for t in range(total)
        for row in (
            {"t": float(t), "var": "temp_sp", "value": float(k[t]), "source": "plc"},
            {"t": float(t), "var": "aux_fan", "value": float(z[t]), "source": "hmi"},
            {"t": float(t), "var": "temp_core", "value": float(y[t]), "source": "scada"},
        )
    ]
    ev_df = pd.DataFrame(columns=["t", "event_type", "payload"])
    frame = build_frame(pd.DataFrame(rows), ev_df, step=1, commands_df=cmd_log)
    vars_toy = ["temp_sp", "aux_fan", "temp_core"]
    cad = {v: 1 for v in vars_toy}
    e_self = LaggedEdge(source="temp_core", target="temp_core", lag=1, coef=0.4, pvalue=0.0, sign=1)
    e_fan = LaggedEdge(source="aux_fan", target="temp_core", lag=1, coef=0.6, pvalue=0.01, sign=1)
    e_sp = LaggedEdge(source="temp_sp", target="temp_core", lag=1, coef=0.5, pvalue=0.01, sign=1)
    g0 = LaggedGraph(
        variables=vars_toy, max_lag=2, edges=[e_self, e_fan],
        intercepts={v: 0.0 for v in vars_toy},
        sigmas={"temp_sp": 0.5, "aux_fan": 0.5, "temp_core": 0.6}, cadences=cad,
    )
    g1 = g0.model_copy(update={"edges": [e_self, e_sp]})
    ens = GraphEnsemble(
        members=[
            EnsembleMember(
                member_id=0, seed=0, config={"alpha": 0.05}, graph=g0, oob_loglik=-10.0
            ),
            EnsembleMember(
                member_id=1, seed=1, config={"alpha": 0.10}, graph=g1, oob_loglik=-10.0
            ),
        ],
        variables=vars_toy, seed=0, cadences=cad,
    )
    p_res = ProbeResult(
        knob=probe_knob, amplitude=2.5, duration_planned=n_probe, steps_run=n_probe,
        aborted=False, reason="completed", pre_probe_value=0.0, alarm_limit_used=78.0,
        t_start=n_obs, t_end=total - 1, commands=cmd_log.entries,
    )
    return frame, ens, p_res


def test_toy_confounded_recovery_and_null_knob_rejection() -> None:
    """PRBS update recovers confounded k->y within 20% and removes false null knob edges."""
    frame_k, ens_k, p_res_k = _toy_confounded(probe_knob="temp_sp", seed=17)
    rep_k = update_ensemble(
        ens_k, frame_k, p_res_k, ProbeUpdateConfig(recalibrate=False, bh_q=0.10)
    )
    for m in rep_k.ensemble.members:
        slopes = [
            e.coef for e in m.graph.edges if e.source == "temp_sp" and e.target == "temp_core"
        ]
        assert abs(sum(slopes) - 0.50) <= 0.20 * 0.50
    frame_z, ens_z, p_res_z = _toy_confounded(probe_knob="aux_fan", seed=17)
    rep_z = update_ensemble(ens_z, frame_z, p_res_z, ProbeUpdateConfig(recalibrate=False))
    for m in rep_z.ensemble.members:
        assert not [e for e in m.graph.edges if e.source == "aux_fan" and e.target == "temp_core"]


def test_prbs_schedule_bounds_dwell_levels_determinism() -> None:
    """PRBS schedule respects bounds, minimum dwell, binary levels, and seed determinism."""
    s1 = generate_prbs_schedule(68.0, 2.0, 20, 62.0, 74.0, min_dwell=4, seed=42)
    s2 = generate_prbs_schedule(68.0, 2.0, 20, 62.0, 74.0, min_dwell=4, seed=42)
    assert s1 == s2 and len(s1) == 20 and len(set(s1)) == 2
    assert all(62.0 <= v <= 74.0 for v in s1)
    run_len = 1
    for a, b in zip(s1[:-1], s1[1:]):
        if a == b:
            run_len += 1
        else:
            assert run_len >= 4
            run_len = 1
    assert run_len >= 4


def test_reweight_ess_floor_and_immutability() -> None:
    """Bayesian update bounds ESS >= 0.5*n_members, keeps weights normalized, no mutation."""
    frame, ens, p_res = _toy_confounded(probe_knob="aux_fan", seed=23)
    w_before = [m.weight for m in ens.members]
    g0_edges_before = list(ens.members[0].graph.edges)
    rep = update_ensemble(
        ens, frame, p_res, ProbeUpdateConfig(ess_ratio_min=0.5, recalibrate=False)
    )
    assert np.isclose(sum(rep.weights), 1.0)
    assert min(rep.weights) >= (0.01 / len(ens.members)) - 1e-6
    assert rep.ess >= 0.5 * len(ens.members) - 1e-6
    assert rep.weights[1] > rep.weights[0]
    assert [m.weight for m in ens.members] == w_before
    assert list(ens.members[0].graph.edges) == g0_edges_before


def test_probe_abort_observable_only_and_static_leakage_guard() -> None:
    """Abort triggers only on observable temp_core/events; no oracle or hidden imports."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "causaltwin"
    forbidden = (
        "oracle_failure_prob", "true_graph", "plant.variants", "ambient_load", "wear", "stress"
    )
    for sub in ("twin", "ingest", "discovery"):
        for py_path in (src_root / sub).glob("*.py"):
            txt = py_path.read_text(encoding="utf-8")
            tree = ast.parse(txt)
            doc_ids = {
                id(n.body[0].value) for n in ast.walk(tree)
                if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef))
                and n.body and isinstance(n.body[0], ast.Expr)
                and isinstance(n.body[0].value, ast.Constant)
            }
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    mod = ast.unparse(node)
                    assert "plant.variants" not in mod and "oracle" not in mod
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if id(node) not in doc_ids:
                        for tok in forbidden:
                            assert tok not in node.value, f"{tok} in {py_path}"
                elif isinstance(node, ast.Attribute) and node.attr in forbidden:
                    raise AssertionError(f"{node.attr} in {py_path}")
    plant = SCMPlant(preset="medium", seed=42)
    df = plant.run(300)
    snap, (long_df, ev_df) = plant.snapshot(), logs_from_run(df, plant.get_events(), seed=42)
    sess = LivePlantSession(plant, snap, long_df, seed=91, base_events=ev_df)
    plan = ProbePlan(
        knob="temp_sp", amplitude=1.0, duration=15, schedule=[72.0] * 15, cost=1.0,
        predicted_safety=0.1, expected_information=1.0, power_mde=0.5,
        power_se=0.1, power_ok=True, priority="A",
    )
    tc_lim = float(df["temp_core"].iloc[-1])
    res = execute_probe(
        sess, plan, abort_cfg=AbortConfig(abort_margin=80.0, fallback_alarm_limit=tc_lim)
    )
    assert res.aborted and res.steps_run == 1 and res.commands[-1].value == res.pre_probe_value


def test_knob_ident_status_and_range_extension() -> None:
    """Zero-variance knob stays unidentified; probe marks identified_interventional + +50%."""
    plant = SCMPlant(preset="medium", seed=42)
    df = plant.run(300)
    long_df, ev_df = logs_from_run(df, plant.get_events(), seed=42)
    frame_pre = build_frame(long_df, ev_df)
    assert knob_ident_status(frame_pre)["temp_sp"] == "unidentified"
    assert not is_value_supported(frame_pre, "temp_sp", 66.0)
    cmds = CommandLog(entries=[
        CommandEntry(
            t=280 + i, knob="temp_sp", value=(66.0 if i < 6 else 70.0),
            kind="override", source="probe",
        ) for i in range(12)
    ])
    frame_post = build_frame(long_df, ev_df, commands_df=cmds)
    assert knob_ident_status(frame_post)["temp_sp"] == "identified_interventional"
    assert is_value_supported(frame_post, "temp_sp", 65.2)
    assert not is_value_supported(frame_post, "temp_sp", 64.5)


def _make_2member_ens(frame: TwinFrame, g: LaggedGraph) -> GraphEnsemble:
    m0 = EnsembleMember(member_id=0, seed=0, config={"alpha": 0.05}, graph=g, oob_loglik=-10.0)
    m1 = EnsembleMember(member_id=1, seed=1, config={"alpha": 0.10}, graph=g, oob_loglik=-10.0)
    return GraphEnsemble(
        members=[m0, m1], variables=list(frame.columns), seed=0, cadences=g.cadences
    )


def test_episode_determinism_and_command_log() -> None:
    """Closed-loop ProbeThenActTwin produces deterministic trace and matching CommandLog."""
    plant = SCMPlant(preset="medium", seed=42)
    df = plant.run(600)
    snap = plant.snapshot()
    long_df, ev_df = logs_from_run(df, plant.get_events(), seed=42)
    frame = build_frame(long_df, ev_df)
    g = LaggedGraph(
        variables=list(frame.columns), max_lag=2,
        edges=[
            LaggedEdge(source="temp_core", target="temp_core", lag=1, coef=0.6, pvalue=0.0, sign=1),
            LaggedEdge(
                source="feed_rate", target="temp_core", lag=1, coef=0.05, pvalue=0.01, sign=1
            ),
        ],
        intercepts={
            v: float(np.nanmean(frame.values[:, frame.col_index(v)])) for v in frame.columns
        },
        sigmas={v: 0.3 for v in frame.columns},
        cadences={v: frame.meta[v].cadence for v in frame.columns},
    )
    ens = _make_2member_ens(frame, g)
    rh = fit_risk_head(frame)
    twin = RobustTwin(ens, rh, plant.knob_specs(), PolicyConfig(r_low=0.01, seed=42))
    agent = ProbeThenActTwin(
        twin, ProbePlannerConfig(seed=42, n_mc=16), ProbeThenActConfig(seed=42)
    )
    s1 = LivePlantSession(SCMPlant("medium", 42), snap, long_df, seed=99, base_events=ev_df)
    s2 = LivePlantSession(SCMPlant("medium", 42), snap, long_df, seed=99, base_events=ev_df)
    t1, t2 = agent.run_episode(s1), agent.run_episode(s2)
    assert t1.final_status == t2.final_status and t1.commands == t2.commands
    assert t1.commands == s1.command_log.entries


def test_planner_priority_a_and_no_time_to_probe() -> None:
    """Planner chooses Priority A unidentified knob and rejects when risk rises > 0.10."""
    plant = SCMPlant(preset="medium", seed=42)
    df = plant.run(400)
    long_df, ev_df = logs_from_run(df, plant.get_events(), seed=42)
    frame = build_frame(long_df, ev_df)
    specs = plant.knob_specs()
    e0 = LaggedEdge(source="temp_core", target="temp_core", lag=1, coef=0.95, pvalue=0.0, sign=1)
    g = LaggedGraph(
        variables=list(frame.columns), max_lag=2, edges=[e0],
        intercepts={v: 0.0 for v in frame.columns}, sigmas={v: 0.3 for v in frame.columns},
        cadences={v: frame.meta[v].cadence for v in frame.columns},
    )
    ens = _make_2member_ens(frame, g)
    rh_safe = fit_risk_head(frame)
    tab = evaluate_candidates(ens, rh_safe, frame, specs, n_mc=16, seed=42)
    dec = Decision(
        status="REFUSE_UNIDENTIFIED", expected_risk_before=tab.baseline_risk_mean,
        expected_risk_after=tab.baseline_risk_mean, risk_after_q80=tab.baseline_risk_mean,
        agreement=0.5, cost=0.0, unidentified_knobs=["temp_sp"],
    )
    plan, _ = plan_probe(
        ens, rh_safe, frame, specs, tab, dec,
        ProbePlannerConfig(n_mc=16, probe_vs_wait_max_growth=1.0),
    )
    assert plan is not None and plan.priority == "A" and plan.knob == "temp_sp"
    sp = specs["temp_sp"]
    assert plan.power_ok and sp.safe_min <= min(plan.schedule) <= max(plan.schedule) <= sp.safe_max
    w_hot = np.zeros_like(rh_safe.weights)
    w_hot[0] = 5.0
    rh_hot = rh_safe.model_copy(update={"weights": w_hot, "bias": 2.0})
    g_hot = g.model_copy(update={"intercepts": {**g.intercepts, "temp_core": 8.0}})
    ens_hot = ens.model_copy(
        update={"members": [m.model_copy(update={"graph": g_hot}) for m in ens.members]}
    )
    plan_none, reason = plan_probe(
        ens_hot, rh_hot, frame, specs, tab, dec.model_copy(update={"expected_risk_before": 0.0}),
        ProbePlannerConfig(n_mc=16, probe_vs_wait_max_growth=0.10),
    )
    assert plan_none is None and "no time to probe" in reason
