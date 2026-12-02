"""Ensemble intervention effect evaluation, support checks, and disagreement attribution."""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from causaltwin.discovery.ensemble import GraphEnsemble
from causaltwin.ingest.grid import TwinFrame
from causaltwin.telemetry import telemetry_span
from causaltwin.twin.risk import RiskHead, prepare_episode_context
from causaltwin.twin.simulate import (
    SIM_HORIZON,
    calibrate_graph_for_simulation,
    is_value_supported,
    knob_ident_status,
    prepare_sim_context,
    simulate_member_batch,
)
from causaltwin.types import Intervention, KnobSpec

DELTA_FRACTIONS: tuple[float, ...] = (-0.30, -0.20, -0.10, -0.05, 0.05, 0.10, 0.20, 0.30)
DURATIONS: tuple[int, ...] = (30, 60)


class CandidateSpec(BaseModel):
    """Candidate intervention action with cost metadata."""

    intervention: Intervention
    delta: float
    cost: float


class CandidateEffect(BaseModel):
    """Ensemble-wide causal effect summary for one candidate action.

    Cost semantics (from B1 `presets.py`): `cost = unit_cost * |delta| * (duration / 60)`,
    where `unit_cost` is cost per unit change per hour (e.g. throughput penalty for
    `feed_rate`, control cost for `temp_sp`).
    """

    intervention: Intervention
    delta: float
    cost: float
    identifiable: bool
    supported: bool
    risk_mean: float | None = None
    risk_q20: float | None = None
    risk_q80: float | None = None
    drop_mean: float | None = None
    agreement: float = 0.0
    member_risks: list[float] = Field(default_factory=list)


class EffectTable(BaseModel):
    """Full ensemble evaluation across all generated candidate interventions."""

    baseline_risk_mean: float
    member_baseline_risks: list[float]
    identifiability: dict[str, bool]
    unidentified_knobs: list[str]
    candidates: list[CandidateEffect]
    contested_candidate: str | None = None
    disagreement_attribution: list[dict[str, Any]] = Field(default_factory=list)


def compute_intervention_cost(spec: KnobSpec, delta: float, duration: int) -> float:
    """Compute B1-consistent intervention cost = unit_cost * |delta| * duration / 60."""
    return float(spec.unit_cost * abs(delta) * (float(duration) / 60.0))


def generate_candidates(
    frame_slice: TwinFrame,
    knob_specs: dict[str, KnobSpec],
    fractions: tuple[float, ...] = DELTA_FRACTIONS,
    durations: tuple[int, ...] = DURATIONS,
) -> list[CandidateSpec]:
    """Generate safe-bounded candidate actions for all actionable knobs."""
    candidates: list[CandidateSpec] = []
    seen: set[tuple[str, float, int]] = set()
    for name, spec in knob_specs.items():
        if not spec.actionable or name not in frame_slice.columns:
            continue
        col = frame_slice.values[:, frame_slice.col_index(name)]
        fin = col[np.isfinite(col)]
        if fin.size == 0:
            continue
        cur_val = float(fin[-1])
        safe_span = spec.safe_max - spec.safe_min
        for frac in fractions:
            target_val = float(np.clip(cur_val + frac * safe_span, spec.safe_min, spec.safe_max))
            eff_delta = target_val - cur_val
            if abs(eff_delta) < 1e-6:
                continue
            for dur in durations:
                key = (name, round(target_val, 6), int(dur))
                if key in seen:
                    continue
                seen.add(key)
                iv = Intervention(
                    target=name, kind="override", value=target_val, start=0, duration=int(dur)
                )
                candidates.append(
                    CandidateSpec(
                        intervention=iv,
                        delta=float(eff_delta),
                        cost=compute_intervention_cost(spec, eff_delta, int(dur)),
                    )
                )
    return candidates


def _is_supported(frame_slice: TwinFrame, knob: str, target_val: float) -> bool:
    return is_value_supported(frame_slice, knob, target_val)


def _weighted_quantile(vals: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(vals)
    s_vals = vals[order]
    s_w = weights[order]
    cdf = np.cumsum(s_w)
    cdf = cdf / cdf[-1]
    return float(np.interp(q, cdf, s_vals))


def _attribute_disagreement(
    ensemble: GraphEnsemble,
    cand: CandidateEffect,
    target_risk: float,
) -> list[dict[str, Any]]:
    """Identify edges whose presence/coef separates agreeing vs disagreeing members."""
    knob = cand.intervention.target
    ben_idx = [i for i, r in enumerate(cand.member_risks) if r <= target_risk]
    non_idx = [i for i, r in enumerate(cand.member_risks) if r > target_risk]
    if not ben_idx or not non_idx:
        return []

    # Collect candidate edges reachable from knob or into temp_core
    pair_set: set[tuple[str, str]] = set()
    for m in ensemble.members:
        for e in m.graph.edges:
            if e.source == knob or e.target == "temp_core":
                pair_set.add((e.source, e.target))
    if not pair_set:
        return []

    disagree_stats = ensemble.disagreement_on(sorted(pair_set))
    ranked: list[dict[str, Any]] = []
    for src, tgt in sorted(pair_set):
        has_e = lambda m: any(e.source == src and e.target == tgt for e in m.graph.edges)  # noqa: E731
        p_ben = sum(1 for i in ben_idx if has_e(ensemble.members[i])) / float(len(ben_idx))
        p_non = sum(1 for i in non_idx if has_e(ensemble.members[i])) / float(len(non_idx))
        gap = abs(p_ben - p_non)
        label = f"{src}->{tgt}"
        info = disagree_stats.get(label, {})
        if gap > 0.05 or info.get("coef_std", 0.0) > 1e-4:
            ranked.append({
                "edge": label, "source": src, "target": tgt,
                "benefit_presence": round(p_ben, 3), "no_benefit_presence": round(p_non, 3),
                "presence_gap": round(gap, 3),
                "ensemble_presence": round(float(info.get("presence_frac", 0.0)), 3),
                "coef_std": round(float(info.get("coef_std", 0.0)), 4),
            })
    ranked.sort(key=lambda r: (r["presence_gap"], r["coef_std"]), reverse=True)
    return ranked[:5]


def evaluate_candidates(
    ensemble: GraphEnsemble,
    risk_head: RiskHead,
    frame_slice: TwinFrame,
    knob_specs: dict[str, KnobSpec],
    target_risk: float = 0.10,
    n_mc: int = 128,
    seed: int = 42,
    calibrate: bool = True,
) -> EffectTable:
    """Evaluate all candidate actions across every member with per-member CRN."""
    m_cnt = len(ensemble.members)
    with telemetry_span("effects", "evaluate_candidates", extra={"n_members": m_cnt}):
        raw_w = np.array([max(0.0, float(m.weight)) for m in ensemble.members], dtype=np.float64)
        w_sum = float(np.sum(raw_w))
        weights = raw_w / w_sum if w_sum > 0 else np.full(m_cnt, 1.0 / m_cnt)

        use_cal = calibrate and len(frame_slice) >= 500
        graphs = [
            calibrate_graph_for_simulation(m.graph, frame_slice) if use_cal else m.graph
            for m in ensemble.members
        ]

        frame_status = knob_ident_status(frame_slice, graph=None, knob_specs=knob_specs)
        ident_map: dict[str, bool] = {}
        for k, st in frame_status.items():
            if st == "identified_interventional":
                ident_map[k] = True
            elif st == "identified_observational":
                ident_map[k] = any(
                    e.source == k or e.target == k for g in graphs for e in g.edges
                )
            else:
                ident_map[k] = False
        unidentified = sorted(
            k for k, ok in ident_map.items() if not ok and knob_specs[k].actionable
        )

        cand_specs = generate_candidates(frame_slice, knob_specs)
        child_seeds = np.random.SeedSequence(seed).spawn(m_cnt)
        member_noises = [
            np.random.default_rng(child_seeds[i]).standard_normal(
                (n_mc, SIM_HORIZON, len(g.variables))
            )
            for i, g in enumerate(graphs)
        ]

        ref_vars = list(graphs[0].variables) if graphs else list(frame_slice.columns)
        sim_ctx_by_lag = {
            lag: prepare_sim_context(frame_slice, ref_vars, lag, knob_specs=knob_specs)
            for lag in sorted({max(1, g.max_lag) for g in graphs})
        }
        ep_ctx = prepare_episode_context(frame_slice, ref_vars)

        cand_flags: list[tuple[CandidateSpec, bool, bool]] = []
        eval_indices: list[int] = []
        for idx, cs in enumerate(cand_specs):
            knob = cs.intervention.target
            is_id = ident_map.get(knob, False)
            is_sup = _is_supported(frame_slice, knob, cs.intervention.value) if is_id else False
            cand_flags.append((cs, is_id, is_sup))
            if is_id and is_sup:
                eval_indices.append(idx)

        base_risks = np.empty(m_cnt, dtype=np.float64)
        cand_risk_mat = np.empty((len(cand_specs), m_cnt), dtype=np.float64)
        for i, g in enumerate(graphs):
            ctx_i = sim_ctx_by_lag.get(max(1, g.max_lag)) if g.variables == ref_vars else None
            ep_i = ep_ctx if g.variables == ref_vars else None
            m_indices = [
                idx
                for idx in eval_indices
                if any(
                    e.source == cand_specs[idx].intervention.target
                    or e.target == cand_specs[idx].intervention.target
                    for e in g.edges
                )
            ]
            batch_ivs = [()] + [(cand_specs[idx].intervention,) for idx in m_indices]
            paths_b, _ = simulate_member_batch(
                g, frame_slice, batch_ivs, horizon=SIM_HORIZON,
                n_mc=n_mc, noise=member_noises[i], knob_specs=knob_specs, precomputed_ctx=ctx_i,
            )
            flat_paths = paths_b.reshape(len(batch_ivs) * n_mc, SIM_HORIZON, len(g.variables))
            flat_risks = risk_head.predict_episode_risk_from_paths(
                frame_slice, flat_paths, g.variables, precomputed=ep_i,
            )
            mean_risks = flat_risks.reshape(len(batch_ivs), n_mc).mean(axis=1)
            base_risks[i] = float(mean_risks[0])
            m_pos = {idx: pos + 1 for pos, idx in enumerate(m_indices)}
            for idx in eval_indices:
                cand_risk_mat[idx, i] = float(
                    mean_risks[m_pos[idx]] if idx in m_pos else base_risks[i]
                )
        base_mean = float(np.sum(weights * base_risks))

        effects: list[CandidateEffect] = []
        for idx, (cs, is_id, is_sup) in enumerate(cand_flags):
            if not is_id or not is_sup:
                effects.append(CandidateEffect(
                    intervention=cs.intervention, delta=cs.delta, cost=cs.cost,
                    identifiable=is_id, supported=is_sup,
                ))
                continue
            m_risks = cand_risk_mat[idx]
            r_mean = float(np.sum(weights * m_risks))
            agree = float(np.sum(weights[m_risks <= target_risk]))
            effects.append(CandidateEffect(
                intervention=cs.intervention, delta=cs.delta, cost=cs.cost,
                identifiable=True, supported=True, risk_mean=r_mean,
                risk_q20=_weighted_quantile(m_risks, weights, 0.20),
                risk_q80=_weighted_quantile(m_risks, weights, 0.80),
                drop_mean=base_mean - r_mean, agreement=agree, member_risks=m_risks.tolist(),
            ))

        contested = [c for c in effects if c.identifiable and c.supported and c.agreement > 0.0]
        contested.sort(key=lambda c: (-min(c.agreement, 1.0 - c.agreement), -c.agreement, c.cost))
        attr: list[dict[str, Any]] = []
        contested_label: str | None = None
        if contested:
            top_c = contested[0]
            iv_t = top_c.intervention
            contested_label = f"{iv_t.target}={iv_t.value:.2f}@{iv_t.duration}m"
            attr = _attribute_disagreement(ensemble, top_c, target_risk=target_risk)

    return EffectTable(
        baseline_risk_mean=base_mean, member_baseline_risks=base_risks.tolist(),
        identifiability=ident_map, unidentified_knobs=unidentified, candidates=effects,
        contested_candidate=contested_label, disagreement_attribution=attr,
    )
