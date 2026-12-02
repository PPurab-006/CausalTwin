"""Statistical summaries, bootstrap/Wilson CIs, and paired diffs for B5 evaluation."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, Field


class StateOutcome(BaseModel):
    """Per-state evaluation record for one policy under one condition."""

    t: int
    p0: float
    status: str
    acted: bool
    action_knob: str | None = None
    action_value: float | None = None
    action_duration: int = 0
    cost: float = 0.0
    risk_after: float
    benefit: float
    success: bool
    harm: bool
    latency_s: float = 0.0
    unidentified_knobs: list[str] = Field(default_factory=list)


class PolicySummary(BaseModel):
    """Pooled policy metrics across a condition's evaluation states."""

    policy: str
    n_states: int
    acted: int
    acted_frac: float
    mean_benefit: float
    benefit_ci_lo: float
    benefit_ci_hi: float
    success_rate: float
    harm_rate: float
    harm_ci_lo: float
    harm_ci_hi: float
    harm_acted_rate: float
    aux_fan_share: float
    capture_ratio: float
    mean_cost: float
    latency_mean_s: float
    latency_max_s: float
    statuses: dict[str, int] = Field(default_factory=dict)
    benefits: list[float] = Field(default_factory=list)


class PairedComparison(BaseModel):
    """Paired state-by-state benefit difference `A - B` with 95% bootstrap CI."""

    name: str
    n_states: int
    mean_diff: float
    ci_lo: float
    ci_hi: float
    win_count: int
    tie_count: int
    loss_count: int


def bootstrap_mean_ci(
    vals: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return `(mean, ci_lo, ci_hi)` percentile 95% bootstrap CI with explicit Generator."""
    arr = np.asarray(list(vals), dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean_v = float(np.mean(arr))
    if arr.size == 1:
        return mean_v, mean_v, mean_v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boots = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean_v, float(lo), float(hi)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return `(p_hat, lo, hi)` 95% Wilson score interval for binomial proportion `k/n`."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    nf = float(n)
    p = float(k) / nf
    z2 = z * z
    denom = 1.0 + z2 / nf
    center = (p + z2 / (2.0 * nf)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * nf)) / nf)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def summarize_policy_outcomes(
    policy: str,
    outcomes: list[StateOutcome],
    oracle_mean_benefit: float,
    seed: int = 42,
) -> PolicySummary:
    """Aggregate per-state outcomes into Task 3 metrics and uncertainty intervals."""
    n = len(outcomes)
    bens = [o.benefit for o in outcomes]
    mean_b, ci_lo, ci_hi = bootstrap_mean_ci(bens, n_boot=2000, seed=seed)
    acted_list = [o for o in outcomes if o.acted]
    n_acted = len(acted_list)
    harm_cnt = sum(1 for o in outcomes if o.harm)
    harm_rate, harm_lo, harm_hi = wilson_ci(harm_cnt, n)
    succ_cnt = sum(1 for o in outcomes if o.success)
    fan_cnt = sum(1 for o in acted_list if o.action_knob == "aux_fan")
    statuses: dict[str, int] = {}
    for o in outcomes:
        statuses[o.status] = statuses.get(o.status, 0) + 1
    lats = [o.latency_s for o in outcomes]
    costs = [o.cost for o in outcomes]
    capture = (mean_b / oracle_mean_benefit) if oracle_mean_benefit > 1e-9 else 0.0
    return PolicySummary(
        policy=policy,
        n_states=n,
        acted=n_acted,
        acted_frac=n_acted / max(1, n),
        mean_benefit=mean_b,
        benefit_ci_lo=ci_lo,
        benefit_ci_hi=ci_hi,
        success_rate=succ_cnt / max(1, n),
        harm_rate=harm_rate,
        harm_ci_lo=harm_lo,
        harm_ci_hi=harm_hi,
        harm_acted_rate=(sum(1 for o in acted_list if o.harm) / n_acted) if n_acted > 0 else 0.0,
        aux_fan_share=(fan_cnt / n_acted) if n_acted > 0 else 0.0,
        capture_ratio=capture,
        mean_cost=float(np.mean(costs)) if costs else 0.0,
        latency_mean_s=float(np.mean(lats)) if lats else 0.0,
        latency_max_s=float(np.max(lats)) if lats else 0.0,
        statuses=statuses,
        benefits=bens,
    )


def paired_benefit_diff(
    name: str,
    outcomes_a: list[StateOutcome],
    outcomes_b: list[StateOutcome],
    seed: int = 42,
) -> PairedComparison:
    """Compute paired benefit diff `(A - B)` with 95% bootstrap CI and win/tie/loss."""
    if len(outcomes_a) != len(outcomes_b):
        raise ValueError(f"Mismatched lengths {len(outcomes_a)} vs {len(outcomes_b)}")
    diffs = [a.benefit - b.benefit for a, b in zip(outcomes_a, outcomes_b)]
    mean_d, lo, hi = bootstrap_mean_ci(diffs, n_boot=2000, seed=seed)
    wins = sum(1 for d in diffs if d > 1e-9)
    ties = sum(1 for d in diffs if abs(d) <= 1e-9)
    losses = sum(1 for d in diffs if d < -1e-9)
    return PairedComparison(
        name=name,
        n_states=len(diffs),
        mean_diff=mean_d,
        ci_lo=lo,
        ci_hi=hi,
        win_count=wins,
        tie_count=ties,
        loss_count=losses,
    )


def score_decision_outcome(
    plant: object,
    snap: object,
    t_cur: int,
    p0: float,
    dec: object,
    n_seeds: int,
    latency_s: float = 0.0,
) -> StateOutcome:
    """Replay `dec.action` on oracle and return structured `StateOutcome`."""
    act = getattr(dec, "action", None)
    if act is not None:
        r_after = float(plant.oracle_failure_prob(snap, [act], horizon=60, n_seeds=n_seeds))  # type: ignore[attr-defined]
        acted = True
        k_n, k_v, k_d = act.target, act.value, act.duration
        cost = float(dec.cost)  # type: ignore[attr-defined]
    else:
        r_after, acted, k_n, k_v, k_d, cost = p0, False, None, None, 0, 0.0
    ben = float(p0 - r_after)
    return StateOutcome(
        t=t_cur,
        p0=p0,
        status=str(dec.status),  # type: ignore[attr-defined]
        acted=acted,
        action_knob=k_n,
        action_value=k_v,
        action_duration=k_d,
        cost=cost,
        risk_after=r_after,
        benefit=ben,
        success=(r_after <= 0.10),
        harm=(ben <= -0.02),
        latency_s=latency_s,
        unidentified_knobs=list(getattr(dec, "unidentified_knobs", ())),
    )
