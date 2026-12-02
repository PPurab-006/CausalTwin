"""Unit tests for Batch 3 decision layer (features, risk, simulation, effects, policy, variants)."""

from __future__ import annotations

import numpy as np
import pytest

from causaltwin.discovery.ensemble import EnsembleMember, GraphEnsemble
from causaltwin.discovery.graph import LaggedEdge, LaggedGraph
from causaltwin.ingest import build_frame
from causaltwin.ingest.grid import TwinFrame
from causaltwin.ingest.leakage import assert_no_lookahead
from causaltwin.plant import SCMPlant
from causaltwin.plant.logs import logs_from_run
from causaltwin.plant.presets import DEFAULT_KNOB_SPECS
from causaltwin.plant.variants import perturbed
from causaltwin.twin.baselines import CorrelationBot, SingleGraphBot
from causaltwin.twin.effects import (
    compute_intervention_cost,
    evaluate_candidates,
    generate_candidates,
)
from causaltwin.twin.features import FEATURE_NAMES, FeatureScaler, extract_feature_matrix
from causaltwin.twin.policy import PolicyConfig, RobustTwin
from causaltwin.twin.risk import (
    RiskHead,
    _fit_logistic_irls,
    brier_score,
    fit_risk_head,
    rank_auc,
    reliability_table,
)
from causaltwin.twin.simulate import UnidentifiedKnobError, simulate_member
from causaltwin.types import Intervention, KnobSpec


def _toy_frame(n_steps: int = 120, include_temp_sp_const: bool = True) -> TwinFrame:
    rng = np.random.default_rng(123)
    p = SCMPlant("easy", seed=123)
    df = p.run(n_steps)
    if include_temp_sp_const:
        df["temp_sp"] = 72.0
    else:
        df["temp_sp"] = 72.0 + rng.normal(0.0, 2.0, size=len(df))
    ldf, edf = logs_from_run(df, p.get_events(), seed=123)
    return build_frame(ldf, edf)


def _toy_graph(
    variables: list[str],
    edges: list[tuple[str, str, int, float]],
    intercepts: dict[str, float] | None = None,
    sigmas: dict[str, float] | None = None,
) -> LaggedGraph:
    cfg = {"l_max": 2, "pc_alpha": 0.05, "min_abs_r": 0.05}
    g_edges = [
        LaggedEdge(
            source=s, target=t, lag=lag, coef=coef, pvalue=0.001, sign=1 if coef >= 0 else -1
        )
        for s, t, lag, coef in edges
    ]
    ints = {v: 0.0 for v in variables}
    if intercepts:
        ints.update(intercepts)
    sigs = {v: 0.01 for v in variables}
    if sigmas:
        sigs.update(sigmas)
    return LaggedGraph(
        variables=variables,
        edges=g_edges,
        intercepts=ints,
        sigmas=sigs,
        max_lag=2,
        config=cfg,
        cadences={v: 1 for v in variables},
    )


def _toy_risk_head(bias: float = 1.0, temp_weight: float = 0.0) -> RiskHead:
    w = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
    w[0] = temp_weight
    scaler = FeatureScaler(
        mean=np.zeros(len(FEATURE_NAMES), dtype=np.float64),
        std=np.ones(len(FEATURE_NAMES), dtype=np.float64),
        feature_names=list(FEATURE_NAMES),
    )
    return RiskHead(
        weights=w, bias=bias, scaler=scaler, l2_reg=1.0, alarm_temp_threshold=78.0,
        test_auc=0.90, test_brier=0.05,
        reliability=reliability_table(np.array([0.0, 1.0]), np.array([0.1, 0.9]), n_bins=5),
    )


def test_zero_variance_knob_unidentified() -> None:
    frame = _toy_frame(150, include_temp_sp_const=True)
    vars_list = list(frame.columns)
    graph = _toy_graph(
        vars_list,
        [("feed_rate", "temp_core", 1, 0.2), ("temp_core", "temp_core", 1, 0.8)],
        intercepts={"temp_core": 5.0, "feed_rate": 50.0},
    )
    with pytest.raises(UnidentifiedKnobError):
        iv_sp = Intervention(target="temp_sp", kind="override", value=70.0, duration=30)
        simulate_member(
            graph, frame, [iv_sp], horizon=30, n_mc=16,
            rng=np.random.default_rng(1), knob_specs=DEFAULT_KNOB_SPECS,
        )
    ens = GraphEnsemble(
        members=[
            EnsembleMember(
                member_id=0, seed=1, config=graph.config, graph=graph, oob_loglik=0.0, weight=1.0
            )
        ],
        variables=vars_list,
        seed=1,
        cadences={v: 1 for v in vars_list},
    )
    table = evaluate_candidates(ens, _toy_risk_head(), frame, DEFAULT_KNOB_SPECS, n_mc=16, seed=1)
    assert "temp_sp" in table.unidentified_knobs
    sp_cands = [c for c in table.candidates if c.intervention.target == "temp_sp"]
    assert sp_cands and all(not c.identifiable and not c.supported for c in sp_cands)


def test_do_cuts_knob_parents() -> None:
    frame = _toy_frame(120, include_temp_sp_const=True)
    vars_list = list(frame.columns)
    # Give feed_rate a strong parent edge from temp_core that must be severed during do()
    graph = _toy_graph(
        vars_list,
        [("temp_core", "feed_rate", 1, 0.5), ("feed_rate", "temp_core", 1, 0.1)],
        intercepts={"temp_core": 70.0, "feed_rate": 15.0},
        sigmas={v: 0.5 for v in vars_list},
    )
    iv = Intervention(target="feed_rate", kind="override", value=36.5, start=0, duration=30)
    res = simulate_member(
        graph, frame, [iv], horizon=45, n_mc=32,
        rng=np.random.default_rng(9), knob_specs=DEFAULT_KNOB_SPECS,
    )
    feed_idx = res.variables.index("feed_rate")
    assert np.allclose(res.paths[:, :30, feed_idx], 36.5)
    assert float(np.std(res.paths[:, 35:, feed_idx])) > 0.05


def test_features_no_lookahead() -> None:
    p = SCMPlant("easy", seed=123)
    df = p.run(220)
    ldf, edf = logs_from_run(df, p.get_events(), seed=123)
    assert_no_lookahead(
        lambda l_df, e_df: extract_feature_matrix(build_frame(l_df, e_df)),
        ldf,
        edf,
        cutoffs=(60, 120),
    )


def test_candidate_bounds_and_cost() -> None:
    frame = _toy_frame(120)
    cands = generate_candidates(frame, DEFAULT_KNOB_SPECS)
    assert all(c.intervention.target != "coolant_flow" for c in cands)
    for c in cands:
        spec = DEFAULT_KNOB_SPECS[c.intervention.target]
        assert spec.safe_min <= c.intervention.value <= spec.safe_max
        expected_cost = compute_intervention_cost(spec, c.delta, c.intervention.duration)
        assert c.cost == pytest.approx(expected_cost, rel=1e-9)
    assert compute_intervention_cost(KnobSpec(
        name="k", min=0, max=100, safe_min=10, safe_max=90, unit_cost=2.0
    ), delta=-5.0, duration=30) == pytest.approx(5.0)


def test_irls_auc_brier_and_fit_risk_head() -> None:
    rng = np.random.default_rng(77)
    x = rng.normal(size=(400, 3))
    y = (1.5 * x[:, 0] - 0.8 * x[:, 1] + rng.normal(0.0, 0.3, size=400) > 0.0).astype(np.float64)
    w, b = _fit_logistic_irls(x, y, l2_reg=1.0)
    p = 1.0 / (1.0 + np.exp(-(x @ w + b)))
    assert rank_auc(y, p) > 0.90
    assert brier_score(y, p) < 0.12
    assert len(reliability_table(y, p, n_bins=5)) == 5

    p_sim = SCMPlant("easy", seed=42)
    df = p_sim.run(1800)
    ldf, edf = logs_from_run(df, p_sim.get_events(), seed=42)
    rh = fit_risk_head(build_frame(ldf, edf))
    assert 0.65 <= rh.test_auc <= 1.0
    assert 0.0 <= rh.test_brier <= 0.30


def test_policy_statuses_and_crn_determinism() -> None:
    frame = _toy_frame(120, include_temp_sp_const=True)
    vars_list = list(frame.columns)
    specs = {
        "feed_rate": DEFAULT_KNOB_SPECS["feed_rate"],
        "temp_sp": DEFAULT_KNOB_SPECS["temp_sp"],
        "coolant_flow": DEFAULT_KNOB_SPECS["coolant_flow"],
    }
    g_good = _toy_graph(
        vars_list,
        [("feed_rate", "temp_core", 1, 2.5)],
        intercepts={"temp_core": -50.0, "feed_rate": 52.0},
    )
    g_bad = _toy_graph(
        vars_list,
        [("feed_rate", "temp_core", 1, -0.5)],
        intercepts={"temp_core": 110.0, "feed_rate": 52.0},
    )
    ens_good = GraphEnsemble(
        members=[
            EnsembleMember(
                member_id=i, seed=i, config=g_good.config, graph=g_good, oob_loglik=0.0, weight=1.0
            )
            for i in range(4)
        ],
        variables=vars_list, seed=1, cadences={v: 1 for v in vars_list},
    )
    # 1. NO_ACTION_NEEDED
    dec_low = RobustTwin(
        ens_good, _toy_risk_head(bias=-6.0, temp_weight=0.0), specs,
        PolicyConfig(tau=0.70, target_risk=0.10, r_low=0.15, n_mc=16, seed=11),
    ).decide(frame)
    assert dec_low.status == "NO_ACTION_NEEDED" and dec_low.action is None

    # 2. RECOMMEND + CRN determinism (r(t+0) is low at <=77 C, but baseline climbs to ~81 C)
    rh_temp = _toy_risk_head(bias=-80.0, temp_weight=1.0)
    twin_rec = RobustTwin(
        ens_good, rh_temp, specs,
        PolicyConfig(tau=0.70, target_risk=0.10, r_low=0.05, n_mc=16, seed=11),
    )
    d1, d2 = twin_rec.decide(frame), twin_rec.decide(frame)
    assert d1.status == "RECOMMEND" and d1.action is not None
    assert d1.model_dump() == d2.model_dump()

    # 3. REFUSE_UNIDENTIFIED (temp_sp is constant & feed_rate fails threshold)
    ens_bad = GraphEnsemble(
        members=[
            EnsembleMember(
                member_id=i, seed=i, config=g_bad.config, graph=g_bad, oob_loglik=0.0, weight=1.0
            )
            for i in range(4)
        ],
        variables=vars_list, seed=1, cadences={v: 1 for v in vars_list},
    )
    dec_unid = RobustTwin(
        ens_bad, rh_temp, specs,
        PolicyConfig(tau=0.70, target_risk=0.10, r_low=0.05, n_mc=16, seed=11),
    ).decide(frame)
    assert dec_unid.status == "REFUSE_UNIDENTIFIED" and "temp_sp" in dec_unid.unidentified_knobs

    # Remove unidentified temp_sp to test REFUSE_DISAGREE & REFUSE_NO_SAFE_ACTION
    specs_ident = {"feed_rate": specs["feed_rate"], "coolant_flow": specs["coolant_flow"]}
    mk_m = lambda i, g: EnsembleMember(  # noqa: E731
        member_id=i, seed=i, config=g.config, graph=g, oob_loglik=0.0, weight=1.0
    )
    ens_split = GraphEnsemble(
        members=[mk_m(0, g_good), mk_m(1, g_good), mk_m(2, g_bad), mk_m(3, g_bad)],
        variables=vars_list, seed=1, cadences={v: 1 for v in vars_list},
    )
    dec_dis = RobustTwin(
        ens_split, rh_temp, specs_ident,
        PolicyConfig(tau=0.70, target_risk=0.10, r_low=0.05, n_mc=16, seed=11),
    ).decide(frame)
    assert dec_dis.status == "REFUSE_DISAGREE" and dec_dis.contested_edges

    dec_nosafe = RobustTwin(
        ens_bad, rh_temp, specs_ident,
        PolicyConfig(tau=0.70, target_risk=0.10, r_low=0.05, n_mc=16, seed=11),
    ).decide(frame)
    assert dec_nosafe.status == "REFUSE_NO_SAFE_ACTION"

    cfg_sb = PolicyConfig(r_low=0.05, n_mc=16)
    dec_sb = SingleGraphBot(ens_good, frame, rh_temp, specs_ident, cfg_sb).decide(frame)
    assert dec_sb.status == "RECOMMEND"


def test_correlation_bot_acts_on_max_corr_knob() -> None:
    p = SCMPlant("medium", seed=42)
    df = p.run(1800)
    ldf, edf = logs_from_run(df, p.get_events(), seed=42)
    frame = build_frame(ldf, edf)
    rh = fit_risk_head(frame)
    cb = CorrelationBot(frame, rh, p.knob_specs(), PolicyConfig(r_low=0.0))
    dec = cb.decide(frame)
    assert cb.chosen_knob in ("feed_rate", "aux_fan")
    assert dec.status == "RECOMMEND" and dec.action is not None


def test_perturbed_variant_preserves_graph_and_decoy() -> None:
    nom = SCMPlant("medium", seed=42)
    per = perturbed("medium", seed=1001, scale=0.2, plant_seed=42)
    nom_struct = {(e.source, e.target, e.lag, e.sign) for e in nom.true_graph().edges}
    per_struct = {(e.source, e.target, e.lag, e.sign) for e in per.true_graph().edges}
    assert per_struct == nom_struct
    assert per.config.c_feed_temp != nom.config.c_feed_temp
    assert abs(per.config.c_feed_temp / nom.config.c_feed_temp - 1.0) <= 0.2 + 1e-12
    assert not any(e.source == "aux_fan" and e.target != "aux_fan" for e in per.true_graph().edges)
