"""Equal-information Condition N / Condition X evaluation harness for CausalTwin."""

from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel

from causaltwin.eval.metrics import (
    PairedComparison,
    PolicySummary,
    StateOutcome,
    paired_benefit_diff,
    score_decision_outcome,
    summarize_policy_outcomes,
)
from causaltwin.eval.scenarios import (
    PassiveBase,
    PreparedCondition,
    ScenarioSpec,
    make_plant,
    prepare_condition,
    prepare_passive_base,
    slice_frame_causal,
)
from causaltwin.plant import SCMPlant
from causaltwin.twin import (
    CorrelationBot,
    ExploreReport,
    PolicyConfig,
    RobustTwin,
    SingleGraphBot,
    evaluate_candidates,
)
from causaltwin.twin.effects import EffectTable, generate_candidates

POLICY_NAMES: tuple[str, ...] = (
    "DoNothing",
    "CorrelationBot",
    "SingleGraphBot",
    "Twin-v1",
    "Twin-v2",
    "OracleBest",
)

__all__ = [
    "POLICY_NAMES",
    "PassiveBase",
    "PreparedCondition",
    "ScenarioEvalResult",
    "ScenarioSpec",
    "evaluate_condition",
    "make_plant",
    "pool_condition_results",
    "prepare_condition",
    "prepare_passive_base",
    "slice_frame_causal",
    "sweep_v2_sensitivity",
]


class ScenarioEvalResult(BaseModel):
    """All 6 policy outcomes, summaries, and paired diff on one prepared condition."""

    condition: Literal["N", "X"]
    spec: ScenarioSpec
    explore_report: ExploreReport | None = None
    outcomes: dict[str, list[StateOutcome]]
    summaries: dict[str, PolicySummary]
    paired_v2_vs_sgb: PairedComparison


def _eval_bot(bot: Any, plant: SCMPlant, cond: PreparedCondition) -> list[StateOutcome]:
    outs: list[StateOutcome] = []
    n_s = cond.spec.oracle_n_seeds
    for t_cur, snap, p0 in cond.snaps:
        f_sl = slice_frame_causal(cond.eval_frame_all, t_cur)
        t0 = time.perf_counter()
        dec = bot.decide(f_sl)
        dt = time.perf_counter() - t0
        outs.append(score_decision_outcome(plant, snap, t_cur, p0, dec, n_s, dt))
    return outs


def _eval_oracle(plant: SCMPlant, cond: PreparedCondition) -> list[StateOutcome]:
    outs: list[StateOutcome] = []
    n_s = cond.spec.oracle_n_seeds
    for t_cur, snap, p0 in cond.snaps:
        cands = generate_candidates(slice_frame_causal(cond.eval_frame_all, t_cur), cond.knob_specs)
        best_r, best_iv, best_cost = p0, None, 0.0
        for cs in cands:
            r = plant.oracle_failure_prob(snap, [cs.intervention], horizon=60, n_seeds=80)
            if r < best_r - 0.01:
                best_r, best_iv, best_cost = r, cs.intervention, float(cs.cost)
        if best_iv is not None:
            r_hi = plant.oracle_failure_prob(snap, [best_iv], horizon=60, n_seeds=n_s)
            ben = float(p0 - r_hi)
            outs.append(
                StateOutcome(
                    t=t_cur, p0=p0, status="RECOMMEND", acted=True,
                    action_knob=best_iv.target, action_value=best_iv.value,
                    action_duration=best_iv.duration, cost=best_cost,
                    risk_after=float(r_hi), benefit=ben,
                    success=(r_hi <= 0.10), harm=(ben <= -0.02),
                )
            )
        else:
            outs.append(
                StateOutcome(
                    t=t_cur, p0=p0, status="NO_ACTION_NEEDED", acted=False,
                    risk_after=p0, benefit=0.0, success=(p0 <= 0.10), harm=False,
                )
            )
    return outs


def evaluate_condition(
    cond: PreparedCondition,
    policy_v2_cfg: PolicyConfig | None = None,
) -> ScenarioEvalResult:
    """Evaluate all 6 policies under identical data & ensemble on `cond`."""
    spec = cond.spec
    plant = make_plant(spec)
    ens, fr, rh, specs = cond.init_ensemble, cond.init_frame, cond.risk_head, cond.knob_specs
    v2_cfg = policy_v2_cfg or PolicyConfig(rule="v2", seed=spec.seed)
    v1_cfg = PolicyConfig(rule="v1", seed=spec.seed)

    do_nothing = [
        StateOutcome(
            t=t_cur, p0=p0, status="NO_ACTION_NEEDED", acted=False,
            risk_after=p0, benefit=0.0, success=(p0 <= 0.10), harm=False,
        )
        for t_cur, _, p0 in cond.snaps
    ]
    bots = {
        "CorrelationBot": CorrelationBot(fr, rh, specs, v1_cfg),
        "SingleGraphBot": SingleGraphBot(ens, fr, rh, specs, v1_cfg),
    }
    outcomes: dict[str, list[StateOutcome]] = {"DoNothing": do_nothing}
    for name, bot in bots.items():
        outcomes[name] = _eval_bot(bot, plant, cond)
    # Run Twin-v2 end-to-end via evaluate_candidates + decide_from_table (shared with Twin-v1)
    v1_bot, v2_bot = RobustTwin(ens, rh, specs, v1_cfg), RobustTwin(ens, rh, specs, v2_cfg)
    v1_outs, v2_outs = [], []
    n_s = spec.oracle_n_seeds
    for t_cur, snap, p0 in cond.snaps:
        f_sl = slice_frame_causal(cond.eval_frame_all, t_cur)
        t0 = time.perf_counter()
        tbl = evaluate_candidates(
            ens, rh, f_sl, specs, target_risk=v2_cfg.target_risk, n_mc=v2_cfg.n_mc, seed=v2_cfg.seed
        )
        d2 = v2_bot.decide_from_table(tbl)
        dt2 = time.perf_counter() - t0
        t1 = time.perf_counter()
        d1 = v1_bot.decide_from_table(tbl)
        dt1 = dt2 + (time.perf_counter() - t1)
        for outs_list, dec, dt in ((v1_outs, d1, dt1), (v2_outs, d2, dt2)):
            outs_list.append(score_decision_outcome(plant, snap, t_cur, p0, dec, n_s, dt))
    outcomes["Twin-v1"] = v1_outs
    outcomes["Twin-v2"] = v2_outs
    outcomes["OracleBest"] = _eval_oracle(plant, cond)

    oracle_mean = (
        float(sum(o.benefit for o in outcomes["OracleBest"]) / len(outcomes["OracleBest"]))
        if outcomes["OracleBest"]
        else 0.0
    )
    summaries = {
        p: summarize_policy_outcomes(p, outcomes[p], oracle_mean, seed=spec.seed)
        for p in POLICY_NAMES
    }
    paired = paired_benefit_diff(
        "Twin-v2 - SingleGraphBot",
        outcomes["Twin-v2"],
        outcomes["SingleGraphBot"],
        seed=spec.seed,
    )
    return ScenarioEvalResult(
        condition=cond.condition,
        spec=spec,
        explore_report=cond.explore_report,
        outcomes=outcomes,
        summaries=summaries,
        paired_v2_vs_sgb=paired,
    )


def pool_condition_results(
    results: list[ScenarioEvalResult],
    seed: int = 42,
) -> dict[str, Any]:
    """Pool outcomes across multiple `ScenarioEvalResult` objects and compute paired diffs."""
    pooled_out: dict[str, list[StateOutcome]] = {p: [] for p in POLICY_NAMES}
    for res in results:
        for p in POLICY_NAMES:
            pooled_out[p].extend(res.outcomes[p])
    oracle_mean = (
        sum(o.benefit for o in pooled_out["OracleBest"]) / len(pooled_out["OracleBest"])
        if pooled_out["OracleBest"]
        else 0.0
    )
    summaries = {
        p: summarize_policy_outcomes(p, pooled_out[p], oracle_mean, seed=seed)
        for p in POLICY_NAMES
    }
    return {
        "n_scenarios": len(results),
        "n_states": len(pooled_out["Twin-v2"]),
        "outcomes": pooled_out,
        "summaries": summaries,
        "paired_v2_vs_sgb": paired_benefit_diff(
            "Twin-v2 - SingleGraphBot", pooled_out["Twin-v2"], pooled_out["SingleGraphBot"], seed
        ),
        "paired_v2_vs_v1": paired_benefit_diff(
            "Twin-v2 - Twin-v1", pooled_out["Twin-v2"], pooled_out["Twin-v1"], seed
        ),
        "paired_v2_vs_cb": paired_benefit_diff(
            "Twin-v2 - CorrelationBot", pooled_out["Twin-v2"], pooled_out["CorrelationBot"], seed
        ),
    }


def sweep_v2_sensitivity(
    conds: list[PreparedCondition],
    oracle_means: list[float] | None = None,
    deltas: tuple[float, ...] = (0.03, 0.05, 0.10),
    epsilons: tuple[float, ...] = (0.05, 0.10, 0.20),
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Report-only sensitivity grid over `(delta_min, eps_harm)` reusing tables & oracle cache."""
    cached: list[tuple[PreparedCondition, SCMPlant, int, Any, float, EffectTable]] = []
    for cond in conds:
        plant = make_plant(cond.spec)
        base_cfg = PolicyConfig(rule="v2", seed=cond.spec.seed)
        for t_cur, snap, p0 in cond.snaps:
            f_sl = slice_frame_causal(cond.eval_frame_all, t_cur)
            tbl = evaluate_candidates(
                cond.init_ensemble, cond.risk_head, f_sl, cond.knob_specs,
                target_risk=base_cfg.target_risk, n_mc=base_cfg.n_mc, seed=base_cfg.seed,
            )
            cached.append((cond, plant, t_cur, snap, p0, tbl))

    oracle_cache: dict[tuple[int, str, float, int], float] = {}
    rows: list[dict[str, Any]] = []
    oracle_ref = (
        float(sum(oracle_means) / len(oracle_means)) if oracle_means else 0.0
    )
    for d_min in deltas:
        for eps in epsilons:
            outs: list[StateOutcome] = []
            for idx_s, (cond, plant, t_cur, snap, p0, tbl) in enumerate(cached):
                cfg = PolicyConfig(
                    rule="v2", delta_min=float(d_min), eps_harm=float(eps), seed=cond.spec.seed
                )
                twin = RobustTwin(cond.init_ensemble, cond.risk_head, cond.knob_specs, cfg)
                dec = twin.decide_from_table(tbl)
                if dec.action is not None:
                    a = dec.action
                    key = (idx_s, a.target, round(float(a.value), 6), a.duration)
                    if key not in oracle_cache:
                        oracle_cache[key] = plant.oracle_failure_prob(
                            snap, [a], horizon=60, n_seeds=cond.spec.oracle_n_seeds
                        )
                    r_after = oracle_cache[key]
                    ben = float(p0 - r_after)
                    outs.append(
                        StateOutcome(
                            t=t_cur, p0=p0, status=dec.status, acted=True,
                            action_knob=a.target, action_value=a.value,
                            action_duration=a.duration, cost=float(dec.cost),
                            risk_after=r_after, benefit=ben,
                            success=(r_after <= 0.10), harm=(ben <= -0.02),
                        )
                    )
                else:
                    outs.append(score_decision_outcome(plant, snap, t_cur, p0, dec, 0))
            summ = summarize_policy_outcomes("Twin-v2", outs, oracle_ref, seed=seed)
            rows.append(
                {
                    "delta_min": d_min, "eps_harm": eps, "n_states": summ.n_states,
                    "acted_frac": summ.acted_frac, "mean_benefit": summ.mean_benefit,
                    "success_rate": summ.success_rate, "harm_rate": summ.harm_rate,
                    "mean_cost": summ.mean_cost,
                }
            )
    return rows
