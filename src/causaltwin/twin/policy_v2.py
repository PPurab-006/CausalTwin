"""Decision Rule v2: benefit-quantile & bounded-harm policy with partial mitigation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from causaltwin.discovery.ensemble import GraphEnsemble
from causaltwin.twin.effects import CandidateEffect, EffectTable, _weighted_quantile

if TYPE_CHECKING:
    from causaltwin.twin.policy import Decision, PolicyConfig


def _benefit_disagreement_edges(
    ensemble: GraphEnsemble,
    cand: CandidateEffect,
    base_risks: np.ndarray,
    delta_min: float,
) -> list[dict[str, Any]]:
    """Attribute v2 disagreement between members predicting >= delta_min vs < delta_min."""
    knob = cand.intervention.target
    ben = base_risks - np.asarray(cand.member_risks, dtype=np.float64)
    ben_idx = [i for i, b in enumerate(ben) if b >= delta_min]
    non_idx = [i for i, b in enumerate(ben) if b < delta_min]
    if not ben_idx or not non_idx:
        return []
    pair_set: set[tuple[str, str]] = {
        (e.source, e.target)
        for m in ensemble.members
        for e in m.graph.edges
        if e.source == knob or e.target == "temp_core"
    }
    if not pair_set:
        return []
    stats = ensemble.disagreement_on(sorted(pair_set))
    ranked: list[dict[str, Any]] = []
    for src, tgt in sorted(pair_set):
        has_e = lambda m: any(e.source == src and e.target == tgt for e in m.graph.edges)  # noqa: E731
        p_ben = sum(1 for i in ben_idx if has_e(ensemble.members[i])) / float(len(ben_idx))
        p_non = sum(1 for i in non_idx if has_e(ensemble.members[i])) / float(len(non_idx))
        gap = abs(p_ben - p_non)
        label = f"{src}->{tgt}"
        info = stats.get(label, {})
        if gap > 0.05 or info.get("coef_std", 0.0) > 1e-4:
            ranked.append({
                "edge": label,
                "source": src,
                "target": tgt,
                "benefit_presence": round(p_ben, 3),
                "no_benefit_presence": round(p_non, 3),
                "presence_gap": round(gap, 3),
                "ensemble_presence": round(float(info.get("presence_frac", 0.0)), 3),
                "coef_std": round(float(info.get("coef_std", 0.0)), 4),
            })
    ranked.sort(key=lambda r: (r["presence_gap"], r["coef_std"]), reverse=True)
    return ranked[:5]


def _format_v2_alts(
    scored: list[dict[str, Any]], limit: int = 5
) -> list[dict[str, Any]]:
    ordered = sorted(
        scored, key=lambda r: (-r["robust_ben"], r["harm_prob"], r["cand"].cost, r["mean_risk"])
    )
    out: list[dict[str, Any]] = []
    for item in ordered[:limit]:
        c: CandidateEffect = item["cand"]
        out.append({
            "target": c.intervention.target,
            "value": round(c.intervention.value, 3),
            "delta": round(c.delta, 3),
            "duration": c.intervention.duration,
            "robust_benefit_q20": round(item["robust_ben"], 4),
            "harm_prob": round(item["harm_prob"], 4),
            "cost": round(c.cost, 3),
            "risk_after": round(item["mean_risk"], 4),
        })
    return out


def decide_v2(
    table: EffectTable,
    ensemble: GraphEnsemble,
    cfg: PolicyConfig,
) -> Decision:
    """Evaluate EffectTable using v2 quantile-benefit & bounded-harm criterion."""
    from causaltwin.twin.policy import Decision

    r_before = table.baseline_risk_mean
    raw_w = np.array([max(0.0, float(m.weight)) for m in ensemble.members], dtype=np.float64)
    w_sum = float(np.sum(raw_w))
    n_m = len(ensemble.members)
    weights = raw_w / w_sum if w_sum > 0.0 else np.full(max(1, n_m), 1.0 / max(1, n_m))
    base_vec = np.asarray(table.member_baseline_risks, dtype=np.float64)

    scored: list[dict[str, Any]] = []
    for c in table.candidates:
        if not c.identifiable or not c.supported or not c.member_risks:
            continue
        r_m = np.asarray(c.member_risks, dtype=np.float64)
        b_m = base_vec - r_m
        rob_ben = _weighted_quantile(b_m, weights, 0.20)
        harm_p = float(np.sum(weights[b_m < -0.02]))
        mean_ben = float(np.sum(weights * b_m))
        mean_risk = float(c.risk_mean if c.risk_mean is not None else np.sum(weights * r_m))
        ben_agree = float(np.sum(weights[b_m >= cfg.delta_min]))
        scored.append({
            "cand": c,
            "robust_ben": rob_ben,
            "harm_prob": harm_p,
            "mean_ben": mean_ben,
            "mean_risk": mean_risk,
            "sufficient": mean_risk <= cfg.target_risk,
            "ben_agree": ben_agree,
        })

    alts = _format_v2_alts(scored)

    if r_before < cfg.r_low:
        return Decision(
            status="NO_ACTION_NEEDED",
            action=None,
            expected_risk_before=r_before,
            expected_risk_after=r_before,
            risk_after_q80=r_before,
            agreement=1.0,
            cost=0.0,
            robust_benefit_q20=0.0,
            harm_prob=0.0,
            partial=False,
            ranked_alternatives=alts,
            reasons=[f"Baseline episode risk {r_before:.3f} is below r_low ({cfg.r_low:.3f})."],
            unidentified_knobs=table.unidentified_knobs,
            contested_edges=[],
        )

    safe_set = [
        item
        for item in scored
        if item["robust_ben"] >= cfg.delta_min and item["harm_prob"] <= cfg.eps_harm
    ]
    if safe_set:
        suff_set = [item for item in safe_set if item["sufficient"]]
        if suff_set:
            suff_set.sort(
                key=lambda r: (r["cand"].cost, -r["robust_ben"], r["mean_risk"])
            )
            chosen = suff_set[0]
            c = chosen["cand"]
            return Decision(
                status="RECOMMEND",
                action=c.intervention,
                expected_risk_before=r_before,
                expected_risk_after=chosen["mean_risk"],
                risk_after_q80=float(c.risk_q80 or chosen["mean_risk"]),
                agreement=chosen["ben_agree"],
                cost=c.cost,
                robust_benefit_q20=chosen["robust_ben"],
                harm_prob=chosen["harm_prob"],
                partial=False,
                ranked_alternatives=alts,
                reasons=[
                    f"v2 RECOMMEND {c.intervention.target}={c.intervention.value:.2f} for "
                    f"{c.intervention.duration}m (q20_ben={chosen['robust_ben']:+.3f}, "
                    f"harm_p={chosen['harm_prob']:.2f}, mean_r={chosen['mean_risk']:.3f})."
                ],
                unidentified_knobs=table.unidentified_knobs,
                contested_edges=table.disagreement_attribution,
            )

        safe_set.sort(key=lambda r: (r["mean_risk"], r["cand"].cost, -r["robust_ben"]))
        chosen = safe_set[0]
        c = chosen["cand"]
        return Decision(
            status="RECOMMEND",
            action=c.intervention,
            expected_risk_before=r_before,
            expected_risk_after=chosen["mean_risk"],
            risk_after_q80=float(c.risk_q80 or chosen["mean_risk"]),
            agreement=chosen["ben_agree"],
            cost=c.cost,
            robust_benefit_q20=chosen["robust_ben"],
            harm_prob=chosen["harm_prob"],
            partial=True,
            ranked_alternatives=alts,
            reasons=[
                "mitigates but cannot reach target",
                f"v2 PARTIAL {c.intervention.target}={c.intervention.value:.2f} for "
                f"{c.intervention.duration}m (q20_ben={chosen['robust_ben']:+.3f}, "
                f"harm_p={chosen['harm_prob']:.2f}, mean_r={chosen['mean_risk']:.3f}).",
            ],
            unidentified_knobs=table.unidentified_knobs,
            contested_edges=table.disagreement_attribution,
        )

    best_item = max(scored, key=lambda r: (r["mean_ben"], -r["cand"].cost), default=None)
    best_q20 = float(best_item["robust_ben"]) if best_item is not None else 0.0
    best_harm = float(best_item["harm_prob"]) if best_item is not None else 0.0
    best_agree = float(best_item["ben_agree"]) if best_item is not None else 0.0

    if table.unidentified_knobs:
        un_list = ", ".join(table.unidentified_knobs)
        return Decision(
            status="REFUSE_UNIDENTIFIED",
            action=None,
            expected_risk_before=r_before,
            expected_risk_after=r_before,
            risk_after_q80=r_before,
            agreement=best_agree,
            cost=0.0,
            robust_benefit_q20=best_q20,
            harm_prob=best_harm,
            partial=False,
            ranked_alternatives=alts,
            reasons=[
                f"No identified, supported action satisfies q20_ben >= {cfg.delta_min:.2f} "
                f"and harm_prob <= {cfg.eps_harm:.2f}.",
                f"Actionable knob(s) [{un_list}] unidentified in logs.",
            ],
            unidentified_knobs=table.unidentified_knobs,
            contested_edges=table.disagreement_attribution,
        )

    if best_item is not None and best_item["mean_ben"] >= cfg.delta_min:
        attr = _benefit_disagreement_edges(
            ensemble, best_item["cand"], base_vec, delta_min=cfg.delta_min
        )
        if not attr:
            attr = table.disagreement_attribution
        c = best_item["cand"]
        return Decision(
            status="REFUSE_DISAGREE",
            action=None,
            expected_risk_before=r_before,
            expected_risk_after=best_item["mean_risk"],
            risk_after_q80=float(c.risk_q80 or r_before),
            agreement=best_agree,
            cost=0.0,
            robust_benefit_q20=best_q20,
            harm_prob=best_harm,
            partial=False,
            ranked_alternatives=alts,
            reasons=[
                f"Mean benefit {best_item['mean_ben']:+.3f} >= {cfg.delta_min:.2f} "
                f"but q20={best_q20:+.3f} < {cfg.delta_min:.2f} (harm_p={best_harm:.2f})."
            ],
            unidentified_knobs=[],
            contested_edges=attr,
        )

    return Decision(
        status="REFUSE_NO_SAFE_ACTION",
        action=None,
        expected_risk_before=r_before,
        expected_risk_after=best_item["mean_risk"] if best_item else r_before,
        risk_after_q80=float(best_item["cand"].risk_q80 or r_before) if best_item else r_before,
        agreement=best_agree,
        cost=0.0,
        robust_benefit_q20=best_q20,
        harm_prob=best_harm,
        partial=False,
        ranked_alternatives=alts,
        reasons=[
            f"No candidate meets mean benefit >= {cfg.delta_min:.2f} cleanly "
            f"(best={best_item['mean_ben']:+.3f})."
            if best_item
            else "No identifiable, supported candidate available."
        ],
        unidentified_knobs=[],
        contested_edges=table.disagreement_attribution,
    )
