"""Unit and invariant tests for Batch 5 (policy_v2, ExplorationPhase, and leakage check)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from causaltwin.discovery.ensemble import EnsembleMember, GraphEnsemble
from causaltwin.discovery.graph import LaggedEdge, LaggedGraph
from causaltwin.ingest import build_frame
from causaltwin.plant import LivePlantSession, SCMPlant
from causaltwin.plant.logs import logs_from_run
from causaltwin.twin import (
    ExplorationPhase,
    ExploreConfig,
    PolicyConfig,
    TwinState,
    decide_v2,
    fit_risk_head,
    knob_ident_status,
)
from causaltwin.twin.effects import CandidateEffect, EffectTable
from causaltwin.twin.explore import _is_calm_observable
from causaltwin.twin.simulate import is_value_supported
from causaltwin.types import Intervention, PlantEvent


def _make_cand(
    knob: str,
    val: float,
    cost: float,
    member_risks: list[float],
    *,
    ident: bool = True,
    sup: bool = True,
) -> CandidateEffect:
    return CandidateEffect(
        intervention=Intervention(target=knob, kind="override", value=val, start=0, duration=60),
        delta=val,
        cost=cost,
        identifiable=ident,
        supported=sup,
        risk_mean=float(np.mean(member_risks)),
        risk_q20=float(np.quantile(member_risks, 0.20)),
        risk_q80=float(np.quantile(member_risks, 0.80)),
        drop_mean=0.0,
        agreement=float(np.mean(np.asarray(member_risks) <= 0.10)),
        member_risks=member_risks,
    )


def _toy_ensemble(n: int = 10, variables: list[str] | None = None) -> GraphEnsemble:
    v_list = variables or ["feed_rate", "aux_fan", "temp_sp", "temp_core"]
    ints = {v: 0.0 for v in v_list}
    sigs = {v: 1.0 for v in v_list}
    cads = {v: 1 for v in v_list}
    members = [
        EnsembleMember(
            member_id=i,
            seed=42 + i,
            config={"alpha": 0.05},
            graph=LaggedGraph(
                variables=v_list, max_lag=2, edges=[], intercepts=ints, sigmas=sigs, cadences=cads
            ),
            oob_loglik=0.0,
            weight=1.0 / float(n),
        )
        for i in range(n)
    ]
    return GraphEnsemble(members=members, variables=v_list, seed=42, cadences=cads)


def test_policy_v2_sufficient_vs_partial_mitigation() -> None:
    """q20 benefit >= 0.05 & harm <= 0.10 recommends; partial=True when post_risk > target."""
    base = [0.60] * 10
    c_suf = _make_cand("feed_rate", 40.0, 1.0, [0.08] * 10)
    c_exp = _make_cand("feed_rate", 35.0, 5.0, [0.02] * 10)
    c_part = _make_cand("feed_rate", 48.0, 0.5, [0.25] * 10)

    cfg = PolicyConfig(rule="v2", target_risk=0.10, delta_min=0.05, eps_harm=0.10)
    ens = _toy_ensemble(10)
    t_all = EffectTable(
        baseline_risk_mean=0.60,
        member_baseline_risks=base,
        identifiability={"feed_rate": True},
        unidentified_knobs=[],
        candidates=[c_part, c_exp, c_suf],
    )
    dec1 = decide_v2(t_all, ens, cfg)
    assert dec1.status == "RECOMMEND"
    assert not dec1.partial
    assert dec1.action is not None and dec1.action.value == 40.0
    assert abs(dec1.robust_benefit_q20 - 0.52) < 1e-9
    assert dec1.harm_prob == 0.0

    # Without sufficient actions, best min-risk mitigation is chosen with partial=True
    c_part_lo = _make_cand("feed_rate", 42.0, 1.5, [0.18] * 10)
    t_part = t_all.model_copy(update={"candidates": [c_part, c_part_lo]})
    dec2 = decide_v2(t_part, ens, cfg)
    assert dec2.status == "RECOMMEND"
    assert dec2.partial
    assert dec2.action is not None and dec2.action.value == 42.0
    assert any("mitigates" in r.lower() for r in dec2.reasons)


def test_policy_v2_harm_and_disagree_routing() -> None:
    """Harm > eps_harm blocks unsafe candidates and routes contested splits to REFUSE_DISAGREE."""
    base = [0.50] * 10
    c_harm = _make_cand("aux_fan", 80.0, 0.5, [0.10] * 8 + [0.55, 0.55])
    c_split = _make_cand("temp_sp", 50.0, 1.0, [0.10] * 5 + [0.50] * 5)
    cfg = PolicyConfig(rule="v2", delta_min=0.05, eps_harm=0.10)
    ens = _toy_ensemble(10)

    table = EffectTable(
        baseline_risk_mean=0.50,
        member_baseline_risks=base,
        identifiability={"aux_fan": True, "temp_sp": True},
        unidentified_knobs=[],
        candidates=[c_harm, c_split],
        disagreement_attribution=[{"source": "temp_sp", "target": "temp_core", "frac": 0.5}],
    )
    dec = decide_v2(table, ens, cfg)
    assert dec.status == "REFUSE_DISAGREE"
    assert dec.action is None

    # Determinism check
    assert dec == decide_v2(table, ens, cfg)

    # Identifiable agreed-useless -> REFUSE_NO_SAFE_ACTION
    c_weak = _make_cand("feed_rate", 58.0, 0.5, [0.49] * 10)
    dec_no = decide_v2(
        table.model_copy(update={"candidates": [c_weak], "disagreement_attribution": []}),
        ens,
        cfg,
    )
    assert dec_no.status == "REFUSE_NO_SAFE_ACTION"

    # Nothing identifiable -> REFUSE_UNIDENTIFIED
    dec_unid = decide_v2(
        table.model_copy(
            update={
                "candidates": [_make_cand("temp_sp", 50.0, 1.0, [0.10] * 10, ident=False)],
                "unidentified_knobs": ["temp_sp"],
            }
        ),
        ens,
        cfg,
    )
    assert dec_unid.status == "REFUSE_UNIDENTIFIED"


def _minimal_ensemble(
    frame_meta: dict[str, object], obs_vars: list[str], seed: int
) -> GraphEnsemble:
    cads = {v: int(getattr(frame_meta[v], "cadence", 1)) for v in obs_vars}
    ints = {v: 0.0 for v in obs_vars}
    sigs = {v: 1.0 for v in obs_vars}
    edges_a = [
        LaggedEdge(source="feed_rate", target="temp_core", lag=1, coef=0.25, pvalue=1e-4, sign=1),
        LaggedEdge(source="aux_fan", target="temp_core", lag=1, coef=-0.10, pvalue=1e-2, sign=-1),
    ]
    m0 = EnsembleMember(
        member_id=0,
        seed=seed,
        config={"alpha": 0.05},
        graph=LaggedGraph(
            variables=obs_vars,
            max_lag=2,
            edges=edges_a,
            intercepts=ints,
            sigmas=sigs,
            cadences=cads,
        ),
        oob_loglik=-10.0,
        weight=0.5,
    )
    m1 = EnsembleMember(
        member_id=1,
        seed=seed + 1,
        config={"alpha": 0.05},
        graph=LaggedGraph(
            variables=obs_vars,
            max_lag=2,
            edges=[edges_a[0]],
            intercepts=ints,
            sigmas=sigs,
            cadences=cads,
        ),
        oob_loglik=-10.0,
        weight=0.5,
    )
    return GraphEnsemble(members=[m0, m1], variables=obs_vars, seed=seed, cadences=cads)


def test_exploration_phase_calm_guards_cooldown_and_ident() -> None:
    """ExplorationPhase respects calm checks, cooldown, bounds, max_probes, & identifies temp_sp."""
    plant = SCMPlant(preset="medium", seed=42)
    df = plant.run(1500)
    ldf, edf = logs_from_run(df, plant.get_events(), seed=42)
    fr = build_frame(ldf, edf)
    rh = fit_risk_head(fr)
    obs_vars = [c for c in fr.columns if fr.meta[c].kind in ("knob", "sensor")]
    ens = _minimal_ensemble(fr.meta, obs_vars, seed=42)

    ecfg = ExploreConfig(horizon=240, check_every=10, cooldown=60, max_probes=2, seed=42)
    calm_ev, _, msg_ev = _is_calm_observable(
        fr, [PlantEvent(t=1500, event_type="alarm_high_temp", payload={})], rh, ecfg
    )
    assert not calm_ev and "alarm" in msg_ev

    sess = LivePlantSession(plant, plant.snapshot(), (ldf, edf), seed=7042)
    ts = TwinState(ensemble=ens, risk_head=rh, knob_specs=plant.knob_specs())
    rep = ExplorationPhase(sess, ts, cfg=ecfg).run()

    assert rep.steps_run == 240
    assert 1 <= rep.probes_attempted <= 2
    assert rep.records[0].knob == "temp_sp"
    for i in range(1, len(rep.records)):
        assert rep.records[i].t_start - rep.records[i - 1].t_end >= 60

    specs = plant.knob_specs()
    for e in sess.command_log.entries:
        sp = specs[e.knob]
        assert sp.safe_min - 1e-9 <= e.value <= sp.safe_max + 1e-9

    st = knob_ident_status(rep.frame, knob_specs=specs)
    assert st["temp_sp"] == "identified_interventional"
    col_tsp = rep.frame.values[:, rep.frame.col_index("temp_sp")]
    c_tsp = float(col_tsp[np.isfinite(col_tsp)][-1])
    span_tsp = specs["temp_sp"].safe_max - specs["temp_sp"].safe_min
    assert is_value_supported(rep.frame, "temp_sp", c_tsp - 0.30 * span_tsp)
    assert is_value_supported(rep.frame, "temp_sp", c_tsp + 0.30 * span_tsp)


def test_no_oracle_or_hidden_leakage_in_twin_ingest_discovery() -> None:
    """Static AST check: no plant oracle or hidden vars referenced in twin/ingest/discovery."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "causaltwin"
    forbidden_syms = {
        "oracle_failure_prob",
        "true_graph",
        "ambient_load",
        "wear",
        "stress",
    }
    forbidden_modules = {"causaltwin.plant.variants", "causaltwin.plant.scm_plant"}
    for sub in ("twin", "ingest", "discovery"):
        for py_path in sorted((src_root / sub).glob("*.py")):
            is_eval_mod = sub == "discovery" and py_path.name == "evaluate.py"
            tree = ast.parse(py_path.read_text(), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module not in forbidden_modules, (
                        f"Forbidden import {node.module} in {py_path}"
                    )
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name not in forbidden_modules, (
                            f"Forbidden import {alias.name} in {py_path}"
                        )
                if isinstance(node, ast.Name) and not (is_eval_mod and node.id == "true_graph"):
                    assert node.id not in forbidden_syms, f"Forbidden name {node.id} in {py_path}"
                if isinstance(node, ast.Attribute):
                    assert node.attr not in forbidden_syms, (
                        f"Forbidden attr {node.attr} in {py_path}"
                    )
                if isinstance(node, ast.Constant) and node.value in forbidden_syms:
                    # Exact variable-name string literals like "ambient_load" are disallowed
                    raise AssertionError(f"Forbidden literal {node.value!r} in {py_path}")
