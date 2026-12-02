"""Active probe experiment planner (PRBS schedule, Priority A/B, power & risk checks)."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from causaltwin.discovery.ensemble import GraphEnsemble
from causaltwin.ingest.grid import TwinFrame
from causaltwin.telemetry import telemetry_span
from causaltwin.twin.effects import EffectTable, compute_intervention_cost
from causaltwin.twin.policy import Decision
from causaltwin.twin.probe_eval import (
    baseline_risk_after_delay,
    calm_contested_edge_split,
    score_priority_b_candidates,
)
from causaltwin.twin.risk import RiskHead
from causaltwin.twin.simulate import calibrate_graph_for_simulation, knob_ident_status
from causaltwin.types import Intervention, KnobSpec


class ProbePlannerConfig(BaseModel):
    """Hyperparameters governing active experiment design."""

    amplitudes: tuple[float, ...] = (0.05, 0.10, 0.15)
    durations: tuple[int, ...] = (15, 20, 30)
    calm_amplitudes: tuple[float, ...] = (0.15, 0.20)
    calm_durations: tuple[int, ...] = (20, 30)
    default_amplitude: float = 0.10
    default_duration: int = 20
    min_dwell: int = 4
    safety_margin: float = 0.05
    kappa: float = 0.25
    mde_sigma_mult: float = 1.4
    probe_vs_wait_max_growth: float = 0.10
    n_mc: int = 64
    seed: int = 42


class ProbePlan(BaseModel):
    """Structured PRBS experiment plan selected by the twin."""

    knob: str
    amplitude: float
    duration: int
    schedule: list[float]
    cost: float
    predicted_safety: float
    expected_information: float
    power_mde: float
    power_se: float
    power_ok: bool
    priority: Literal["A", "B"]
    reasons: list[str] = Field(default_factory=list)


def generate_prbs_schedule(
    center: float,
    amplitude: float,
    duration: int,
    safe_min: float,
    safe_max: float,
    min_dwell: int = 4,
    seed: int = 42,
    first_sign: int | None = None,
) -> list[float]:
    """Generate deterministic bounded PRBS schedule with minimum dwell >= `min_dwell`."""
    if duration < min_dwell:
        raise ValueError(f"duration {duration} must be >= min_dwell {min_dwell}")
    rng = np.random.default_rng(seed)
    rem = int(duration)
    blocks: list[int] = []
    while rem > 0:
        if rem < 2 * min_dwell:
            blocks.append(rem)
            break
        max_b = min(rem - min_dwell, min_dwell + 2)
        b_len = int(rng.integers(min_dwell, max_b + 1)) if max_b >= min_dwell else min_dwell
        blocks.append(b_len)
        rem -= b_len

    signs: list[int] = []
    cur_sign = first_sign if first_sign in (-1, 1) else (-1 if rng.random() < 0.5 else 1)
    for _ in blocks:
        signs.append(cur_sign)
        cur_sign = -cur_sign if rng.random() < 0.75 else cur_sign
    if len(set(signs)) < 2 and len(signs) >= 2:
        signs[-1] = -signs[0]

    sched: list[float] = []
    for b_len, sgn in zip(blocks, signs):
        lvl = float(np.clip(center + float(sgn) * float(amplitude), safe_min, safe_max))
        sched.extend([lvl] * b_len)
    return sched


def compute_probe_power(
    schedule: list[float],
    center: float,
    max_lag: int,
    sigma_ref: float,
    mde_sigma_mult: float = 1.4,
) -> tuple[float, float, bool]:
    """Analytic OLS standard error & power check for `[1, d(t-1), ..., d(t-L)]`."""
    dur = len(schedule)
    lag_l = min(max(1, max_lag), max(1, dur - 2))
    d_pad = np.zeros(dur + lag_l, dtype=np.float64)
    d_pad[:dur] = np.asarray(schedule, dtype=np.float64) - float(center)
    rows = np.arange(1, dur + lag_l)
    cols = [d_pad[rows - lag] for lag in range(1, lag_l + 1)]
    x_mat = np.column_stack([np.ones(rows.size, dtype=np.float64)] + cols)
    xtx = x_mat.T @ x_mat
    try:
        inv = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(xtx)
    max_var_factor = float(np.max(np.maximum(np.diag(inv)[1:], 0.0)))
    se_coef = float(sigma_ref) * math.sqrt(max_var_factor)
    amp_eff = 0.5 * (max(schedule) - min(schedule))
    mde_coef = float(mde_sigma_mult) * float(sigma_ref) / max(amp_eff, 1e-6)
    power_ok = (2.8 * se_coef) <= mde_coef
    return se_coef, mde_coef, bool(power_ok)


def plan_probe(
    ensemble: GraphEnsemble,
    risk_head: RiskHead,
    frame: TwinFrame,
    knob_specs: dict[str, KnobSpec],
    effect_table: EffectTable,
    decision: Decision,
    cfg: ProbePlannerConfig | None = None,
    calm: bool = False,
    exclude_knobs: set[str] | None = None,
) -> tuple[ProbePlan | None, str]:
    """Design cheapest safe, high-power PRBS experiment resolving Priority A or B uncertainty."""
    pcfg = cfg if cfg is not None else ProbePlannerConfig()
    span_extra = {"status": decision.status, "calm": calm}
    with telemetry_span("probe_plan", "plan_probe", extra=span_extra):
        n_m = len(ensemble.members)
        raw_w = np.array([max(0.0, float(m.weight)) for m in ensemble.members], dtype=np.float64)
        weights = raw_w / np.sum(raw_w) if np.sum(raw_w) > 0 else np.full(n_m, 1.0 / n_m)
        use_cal = len(frame) >= 500
        graphs = [
            calibrate_graph_for_simulation(m.graph, frame) if use_cal else m.graph
            for m in ensemble.members
        ]
        if not calm:
            risk_at_d = baseline_risk_after_delay(
                graphs, weights, frame, risk_head, knob_specs, pcfg.default_duration,
                pcfg.n_mc, pcfg.seed,
            )
            growth = risk_at_d - decision.expected_risk_before
            if growth > pcfg.probe_vs_wait_max_growth:
                return None, (
                    f"no time to probe: baseline risk rises +{growth:.3f} "
                    f"over {pcfg.default_duration}m (limit {pcfg.probe_vs_wait_max_growth:.2f})"
                )

        amps = pcfg.calm_amplitudes if calm else pcfg.amplitudes
        durs = pcfg.calm_durations if calm else pcfg.durations
        target_amp = max(amps) if calm else pcfg.default_amplitude

        status_map = knob_ident_status(frame, graph=None, knob_specs=knob_specs)
        actionable_unid = sorted(
            k for k, spec in knob_specs.items()
            if spec.actionable and status_map.get(k, "unidentified") == "unidentified"
        )
        max_lag = max((g.max_lag for g in graphs), default=4)
        fast_sigs = [
            float(np.mean([g.sigmas.get(v, 0.5) for g in graphs]))
            for v in graphs[0].variables
            if frame.meta[v].cadence == 1 and frame.meta[v].kind != "knob"
        ]
        sigma_ref = float(np.median(fast_sigs)) if fast_sigs else 0.5

        if actionable_unid:
            best_a: ProbePlan | None = None
            for knob in actionable_unid:
                spec = knob_specs[knob]
                col = (
                    frame.values[:, frame.col_index(knob)]
                    if knob in frame.columns
                    else np.empty(0)
                )
                fin = col[np.isfinite(col)]
                raw_c = float(fin[-1]) if fin.size > 0 else 0.5 * (spec.safe_min + spec.safe_max)
                center = float(np.clip(raw_c, spec.safe_min, spec.safe_max))
                span = spec.safe_max - spec.safe_min
                safe_sign = 1 if knob == "coolant_flow" else -1
                for amp_f in sorted(amps):
                    for dur in sorted(durs):
                        amp = amp_f * span
                        sched = generate_prbs_schedule(
                            center, amp, dur, spec.safe_min, spec.safe_max, pcfg.min_dwell,
                            seed=pcfg.seed, first_sign=safe_sign,
                        )
                        se, mde, p_ok = compute_probe_power(
                            sched, center, max_lag, sigma_ref, pcfg.mde_sigma_mult
                        )
                        if not p_ok:
                            continue
                        cost = compute_intervention_cost(spec, amp, dur)
                        cand_p = ProbePlan(
                            knob=knob, amplitude=amp, duration=dur, schedule=sched, cost=cost,
                            predicted_safety=decision.expected_risk_before,
                            expected_information=1.0,
                            power_mde=mde, power_se=se, power_ok=True, priority="A",
                            reasons=[
                                f"Priority A: '{knob}' has no passive variance/probe evidence.",
                                f"Power PASS: 2.8*SE={2.8 * se:.4f} <= MDE={mde:.4f} "
                                f"(amp={amp:.2f}, D={dur}m).",
                                "No ensemble model yet; safety relies on safe bounds + abort.",
                            ],
                        )
                        pref_a = abs(amp_f - target_amp) + (0.0 if amp_f >= target_amp else 0.2)
                        key = (round(pref_a, 4), cand_p.duration, cand_p.cost)
                        if best_a is None:
                            best_a = cand_p
                        else:
                            b_f = best_a.amplitude / max(span, 1e-6)
                            pref_b = abs(b_f - target_amp) + (0.0 if b_f >= target_amp else 0.2)
                            if key < (round(pref_b, 4), best_a.duration, best_a.cost):
                                best_a = cand_p
            if best_a is not None:
                return best_a, best_a.reasons[0]
            return None, "no Priority A candidate passes power check"

        ident_cands = [
            c for c in effect_table.candidates
            if c.identifiable and c.supported and c.member_risks
        ]
        top_desc, in_b, in_n = "", np.zeros(n_m, dtype=bool), np.zeros(n_m, dtype=bool)
        if ident_cands:
            ident_cands.sort(
                key=lambda c: (-min(c.agreement, 1.0 - c.agreement), -c.agreement, c.cost)
            )
            top_c = ident_cands[0]
            base_vec = np.asarray(effect_table.member_baseline_risks, dtype=np.float64)
            c_vec = np.asarray(top_c.member_risks, dtype=np.float64)
            in_b = (base_vec - c_vec) >= 0.05
            if not np.any(in_b):
                in_b = c_vec <= 0.10
            in_n = ~in_b
            top_desc = f"{top_c.intervention.target}={top_c.intervention.value:.1f}"
        if (not np.any(in_b) or not np.any(in_n)) and calm:
            split = calm_contested_edge_split(graphs, knob_specs, exclude_knobs=exclude_knobs)
            if split is not None:
                in_b, in_n, top_desc = split
        if not np.any(in_b) or not np.any(in_n):
            return None, "ensemble members agree on benefit split; no disagreement to separate"

        excl = exclude_knobs or set()
        cand_list: list[tuple[ProbePlan, list[Intervention]]] = []
        for k_name, spec in knob_specs.items():
            if not spec.actionable or k_name not in frame.columns or (calm and k_name in excl):
                continue
            col = frame.values[:, frame.col_index(k_name)]
            fin = col[np.isfinite(col)]
            if fin.size == 0:
                continue
            center = float(np.clip(fin[-1], spec.safe_min, spec.safe_max))
            span = spec.safe_max - spec.safe_min
            for amp_f in amps:
                for dur in durs:
                    amp = amp_f * span
                    sched = generate_prbs_schedule(
                        center, amp, dur, spec.safe_min, spec.safe_max, pcfg.min_dwell,
                        seed=pcfg.seed,
                    )
                    se, mde, p_ok = compute_probe_power(
                        sched, center, max_lag, sigma_ref, pcfg.mde_sigma_mult
                    )
                    if not p_ok:
                        continue
                    ivs = [
                        Intervention(target=k_name, kind="override", value=v, start=sk, duration=1)
                        for sk, v in enumerate(sched)
                    ]
                    p_plan = ProbePlan(
                        knob=k_name, amplitude=amp, duration=dur, schedule=sched,
                        cost=compute_intervention_cost(spec, amp, dur),
                        predicted_safety=1.0, expected_information=0.0,
                        power_mde=mde, power_se=se, power_ok=True, priority="B",
                    )
                    cand_list.append((p_plan, ivs))
        if not cand_list:
            return None, "no Priority B candidate passes power check"
        return score_priority_b_candidates(
            graphs, weights, frame, risk_head, knob_specs, cand_list,
            np.flatnonzero(in_b), np.flatnonzero(in_n),
            top_desc, decision.expected_risk_before, pcfg,
        )
