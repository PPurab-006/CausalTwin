"""Simulation scoring helpers for active probe planning (risk delay & Priority B)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from causaltwin.ingest.grid import TwinFrame
from causaltwin.twin.features import features_from_full_window
from causaltwin.twin.risk import RiskHead, prepare_episode_context
from causaltwin.twin.simulate import SIM_HORIZON, prepare_sim_context, simulate_member_batch
from causaltwin.types import Intervention, KnobSpec

if TYPE_CHECKING:
    from causaltwin.twin.probe_plan import ProbePlan, ProbePlannerConfig


def weighted_quantile(vals: np.ndarray, w: np.ndarray, q: float) -> float:
    """Compute weighted linear quantile across ensemble member scores."""
    order = np.argsort(vals)
    cdf = np.cumsum(w[order]) / np.sum(w[order])
    return float(np.interp(q, cdf, vals[order]))


def baseline_risk_after_delay(
    graphs: list[Any],
    weights: np.ndarray,
    frame: TwinFrame,
    risk_head: RiskHead,
    knob_specs: dict[str, KnobSpec],
    delay: int,
    n_mc: int,
    seed: int,
) -> float:
    """Estimate ensemble-mean 60m failure probability starting after waiting `delay` steps."""
    ref_vars = list(graphs[0].variables)
    l_max = max(g.max_lag for g in graphs)
    sim_ctx = prepare_sim_context(frame, ref_vars, l_max, knob_specs=knob_specs)
    ep_ctx = prepare_episode_context(frame, ref_vars)
    hist_tail, b_maint, b_fail, b_al = ep_ctx
    idx = {v: i for i, v in enumerate(ref_vars)}
    child_seeds = np.random.SeedSequence(seed + 101).spawn(len(graphs))

    m_risks = np.empty(len(graphs), dtype=np.float64)
    for i, g in enumerate(graphs):
        ns = np.random.default_rng(child_seeds[i]).standard_normal(
            (n_mc, delay + SIM_HORIZON, len(g.variables))
        )
        ctx_i = sim_ctx if g.variables == ref_vars and g.max_lag == l_max else None
        pb, _ = simulate_member_batch(
            g,
            frame,
            [()],
            horizon=delay + SIM_HORIZON,
            n_mc=n_mc,
            noise=ns,
            knob_specs=knob_specs,
            precomputed_ctx=ctx_i,
        )
        paths = pb[0]
        h60 = hist_tail[-60:]
        full_win = np.concatenate(
            [np.broadcast_to(h60, (n_mc, h60.shape[0], h60.shape[1])), paths], axis=1
        )
        sim_al = (paths[:, :, idx["temp_core"]] >= risk_head.alarm_temp_threshold).astype(
            np.float64
        )
        al_full = np.concatenate([np.broadcast_to(b_al, (n_mc, b_al.size)), sim_al], axis=1)
        surv = np.ones(n_mc, dtype=np.float64)
        for j in range(4):
            feats = features_from_full_window(
                full_win, al_full, delay + 15 * j, idx, b_maint, b_fail
            )
            surv *= 1.0 - risk_head.predict_block_prob(feats)
        m_risks[i] = float(np.mean(np.clip(1.0 - surv, 0.0, 1.0)))
    return float(np.sum(weights * m_risks))


def score_priority_b_candidates(
    graphs: list[Any],
    weights: np.ndarray,
    frame: TwinFrame,
    risk_head: RiskHead,
    knob_specs: dict[str, KnobSpec],
    cand_list: list[tuple[ProbePlan, list[Intervention]]],
    b_idx: np.ndarray,
    n_idx: np.ndarray,
    top_desc: str,
    baseline_risk: float,
    pcfg: ProbePlannerConfig,
) -> tuple[ProbePlan | None, str]:
    """Score safe Priority B probes by decision-relevant B-vs-N separation per unit cost."""
    n_m = len(graphs)
    denom_pair = float(np.sum(weights[b_idx]) * np.sum(weights[n_idx]))
    ref_vars = list(graphs[0].variables)
    fast_sens = [
        v for v in ref_vars if frame.meta[v].cadence == 1 and frame.meta[v].kind == "sensor"
    ]
    fast_idx = [ref_vars.index(v) for v in fast_sens]
    sens_sig = np.array(
        [max(float(np.mean([g.sigmas.get(v, 0.5) for g in graphs])), 1e-3) for v in fast_sens]
    )

    ep_ctx = prepare_episode_context(frame, ref_vars)
    sim_ctx_by_lag = {
        lag: prepare_sim_context(frame, ref_vars, lag, knob_specs=knob_specs)
        for lag in sorted({g.max_lag for g in graphs})
    }
    child_seeds = np.random.SeedSequence(pcfg.seed).spawn(n_m)
    noises = [
        np.random.default_rng(child_seeds[i]).standard_normal(
            (pcfg.n_mc, SIM_HORIZON, len(ref_vars))
        )
        for i in range(n_m)
    ]
    resp_mat = np.zeros((len(cand_list), n_m, len(fast_idx)), dtype=np.float64)
    cand_risks = np.empty((len(cand_list), n_m), dtype=np.float64)

    for i, g in enumerate(graphs):
        batch_ivs: list[list[Intervention]] = [[]] + [ivs for _, ivs in cand_list]
        ctx_i = sim_ctx_by_lag[g.max_lag] if g.variables == ref_vars else None
        pb, _ = simulate_member_batch(
            g,
            frame,
            batch_ivs,
            SIM_HORIZON,
            pcfg.n_mc,
            noises[i],
            knob_specs=knob_specs,
            precomputed_ctx=ctx_i,
        )
        base_mean = np.mean(pb[0, :, :, :], axis=0)
        for c_i, (p_plan, _) in enumerate(cand_list):
            dur = p_plan.duration
            diff = np.mean(
                pb[c_i + 1, :, :dur, :][:, :, fast_idx]
                - base_mean[:dur, fast_idx][None, :, :],
                axis=(0, 1),
            )
            resp_mat[c_i, i, :] = diff / sens_sig
        fp = pb[1:].reshape(len(cand_list) * pcfg.n_mc, SIM_HORIZON, len(ref_vars))
        ep_ctx_i = ep_ctx if g.variables == ref_vars else None
        ep_r = risk_head.predict_episode_risk_from_paths(frame, fp, ref_vars, precomputed=ep_ctx_i)
        cand_risks[:, i] = ep_r.reshape(len(cand_list), pcfg.n_mc).mean(axis=1)

    best_score, best_plan = -1.0, None
    max_safe = baseline_risk + pcfg.safety_margin
    for c_i, (p_plan, _) in enumerate(cand_list):
        q80_r = weighted_quantile(cand_risks[c_i], weights, 0.80)
        if q80_r > max_safe:
            continue
        r_b, r_n = resp_mat[c_i, b_idx, :], resp_mat[c_i, n_idx, :]
        dists = np.sqrt(np.mean((r_b[:, None, :] - r_n[None, :, :]) ** 2, axis=2))
        pair_w = np.outer(weights[b_idx], weights[n_idx])
        sep = float(np.sum(pair_w * (dists > pcfg.kappa)) / max(denom_pair, 1e-12))
        score = sep / max(p_plan.cost, 1e-6)
        if score > best_score:
            best_score = score
            best_plan = p_plan.model_copy(
                update={
                    "predicted_safety": q80_r,
                    "expected_information": sep,
                    "reasons": [
                        f"Priority B: targeting disagreement on {top_desc}.",
                        f"Separation={sep:.3f} (kappa={pcfg.kappa}), "
                        f"cost={p_plan.cost:.2f}, q80_risk={q80_r:.3f}.",
                    ],
                }
            )
    if best_plan is not None:
        return best_plan, best_plan.reasons[0]
    return None, "no safe Priority B probe meets safety margin"


def calm_contested_edge_split(
    graphs: list[Any],
    knob_specs: dict[str, KnobSpec],
    preferred_knobs: tuple[str, ...] | None = None,
    exclude_knobs: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, str] | None:
    """Split ensemble members by presence or magnitude of most contested actionable knob edge."""
    excl = exclude_knobs or set()
    best: tuple[float, np.ndarray, np.ndarray, str] | None = None
    for k_name, spec in knob_specs.items():
        if not spec.actionable or k_name in excl:
            continue
        if preferred_knobs is not None and k_name not in preferred_knobs:
            continue
        targets = sorted({v for g in graphs for v in g.variables if v != k_name})
        for tgt in targets:
            pres = np.array(
                [any(e.source == k_name and e.target == tgt for e in g.edges) for g in graphs],
                dtype=bool,
            )
            p_frac = float(np.mean(pres))
            if 0.05 < p_frac < 0.95 and np.any(pres) and np.any(~pres):
                unc = p_frac * (1.0 - p_frac)
                desc = f"contested edge {k_name}->{tgt} (pres={p_frac:.2f})"
                if best is None or unc > best[0]:
                    best = (unc, pres, ~pres, desc)
    if best is not None:
        return best[1], best[2], best[3]
    for k_name, spec in knob_specs.items():
        if not spec.actionable or k_name in excl:
            continue
        if preferred_knobs is not None and k_name not in preferred_knobs:
            continue
        targets = sorted({v for g in graphs for v in g.variables if v != k_name})
        for tgt in targets:
            coefs = np.array(
                [
                    sum(e.coef for e in g.edges if e.source == k_name and e.target == tgt)
                    for g in graphs
                ],
                dtype=np.float64,
            )
            std = float(np.std(coefs))
            if std > 1e-4:
                med = float(np.median(coefs))
                hi = coefs >= med
                lo = ~hi
                if np.any(hi) and np.any(lo):
                    return hi, lo, f"contested coef {k_name}->{tgt} (std={std:.3f})"
    return None
