"""Bayesian ensemble reweighting & interventional re-estimation after active probing."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from scipy import stats

from causaltwin.discovery.citests import bh_fdr
from causaltwin.discovery.ensemble import EnsembleMember, GraphEnsemble
from causaltwin.discovery.graph import LaggedEdge, LaggedGraph
from causaltwin.ingest.grid import TwinFrame
from causaltwin.telemetry import telemetry_span
from causaltwin.twin.calibrate import calibrate_graph_for_simulation
from causaltwin.twin.probe_exec import ProbeResult
from causaltwin.twin.simulate import IdentStatus, knob_ident_status


class ProbeUpdateConfig(BaseModel):
    """Hyperparameters governing post-probe ensemble reweighting and edge replacement."""

    ess_ratio_min: float = 0.5
    min_weight_floor_ratio: float = 0.01
    bh_q: float = 0.10
    min_probe_steps: int = 4
    recalibrate: bool = True


class UpdateReport(BaseModel):
    """Immutable update output wrapping the updated `GraphEnsemble` and diagnostics."""

    ensemble: GraphEnsemble
    weights: list[float]
    ess: float
    beta: float
    added_edges: dict[int, list[str]] = Field(default_factory=dict)
    removed_edges: dict[int, list[str]] = Field(default_factory=dict)
    knob_status: dict[str, IdentStatus] = Field(default_factory=dict)
    summary_lines: list[str] = Field(default_factory=list)


def _bisect_reweight(
    logliks: np.ndarray,
    prior_w: np.ndarray,
    ess_target: float,
    floor_ratio: float,
) -> tuple[np.ndarray, float, float]:
    n_m = logliks.size
    if n_m == 0:
        return np.ones(0, dtype=np.float64), 1.0, 0.0
    w_floor = float(np.clip(floor_ratio / float(n_m), 0.0, 0.45 / float(n_m)))
    ll_shift = logliks - float(np.max(logliks))

    def _weights(beta: float) -> tuple[np.ndarray, float]:
        p_raw = prior_w * np.exp(np.clip(beta * ll_shift, -50.0, 0.0))
        p_sum = float(np.sum(p_raw))
        p_norm = p_raw / p_sum if p_sum > 0.0 else np.full(n_m, 1.0 / float(n_m))
        w = w_floor + (1.0 - float(n_m) * w_floor) * p_norm
        w = w / float(np.sum(w))
        ess = 1.0 / float(np.sum(w * w))
        return w, ess

    w1, ess1 = _weights(1.0)
    if ess1 >= ess_target:
        return w1, 1.0, ess1

    lo, hi = 1e-6, 1.0
    best_w, best_ess = _weights(lo)
    best_beta = lo
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        wm, em = _weights(mid)
        if em >= ess_target:
            lo = mid
            best_w, best_beta, best_ess = wm, mid, em
        else:
            hi = mid
    return best_w, float(best_beta), float(best_ess)


def _eval_post_probe_loglik(
    graph: LaggedGraph, values_cmd: np.ndarray, var_to_idx: dict[str, int],
    rows: np.ndarray, targets: list[str],
) -> float:
    if rows.size == 0 or not targets:
        return 0.0
    preds = graph.predict_from_matrix(values_cmd[:, [var_to_idx[v] for v in graph.variables]], rows)
    total_ll = 0.0
    for tgt in targets:
        if tgt not in preds:
            continue
        y_t, y_p, m = preds[tgt]
        if not np.any(m):
            continue
        sig = max(float(graph.sigmas.get(tgt, 1.0)), 1e-4)
        err = (y_t[m] - y_p[m]) / sig
        total_ll += float(np.sum(-0.5 * (math.log(2.0 * math.pi) + 2.0 * math.log(sig) + err**2)))
    return total_ll


def _reestimate_member(
    member: EnsembleMember, frame: TwinFrame, vals_cmd: np.ndarray,
    d_series: np.ndarray, pre_val: float, knob: str, targets: list[str],
    rows_ols: np.ndarray, lag_l: int, bh_q: float,
) -> tuple[LaggedGraph, list[str], list[str]]:
    g_base = (
        calibrate_graph_for_simulation(member.graph, frame) if len(frame) >= 500 else member.graph
    )
    idx_map = {v: frame.col_index(v) for v in frame.columns}
    old_k_edges = [e for e in g_base.edges if e.source == knob and e.target in targets]
    kept_edges = [e for e in g_base.edges if not (e.source == knob and e.target in targets)]
    new_int, new_sig = dict(g_base.intercepts), dict(g_base.sigmas)
    cand_ols: dict[str, dict[str, Any]] = {}
    pvals: list[float] = []
    p_keys: list[tuple[str, int]] = []

    for tgt in targets:
        y_raw = vals_cmd[rows_ols, idx_map[tgt]].copy()
        m_y = np.isfinite(y_raw)
        int_val = float(g_base.intercepts.get(tgt, 0.0))
        pred_other = np.full(rows_ols.size, int_val, dtype=np.float64)
        for e in g_base.edges_to(tgt):
            if e.source == knob:
                continue
            src_col = vals_cmd[:, idx_map[e.source]]
            xv = src_col[rows_ols - e.lag].copy()
            for k_r in range(xv.size):
                if not np.isfinite(xv[k_r]):
                    hist_f = src_col[: int(rows_ols[k_r] - e.lag) + 1]
                    fin_h = hist_f[np.isfinite(hist_f)]
                    xv[k_r] = float(fin_h[-1]) if fin_h.size > 0 else 0.0
            pred_other += e.coef * xv
        y_res = y_raw - pred_other

        d_cols = [d_series[rows_ols - lag] for lag in range(1, lag_l + 1)]
        for dc in d_cols:
            m_y &= np.isfinite(dc)
        yv = y_res[m_y]
        if yv.size < lag_l + 4:
            continue
        x_mat = np.column_stack([np.ones(yv.size, dtype=np.float64)] + [dc[m_y] for dc in d_cols])
        beta, _, _, _ = np.linalg.lstsq(x_mat, yv, rcond=1e-10)
        res = yv - x_mat @ beta
        df = max(1, yv.size - (lag_l + 1))
        s2 = float(np.sum(res * res) / float(df))
        try:
            cov_diag = np.diag(np.linalg.inv(x_mat.T @ x_mat))
        except np.linalg.LinAlgError:
            cov_diag = np.diag(np.linalg.pinv(x_mat.T @ x_mat))
        cand_ols[tgt] = {"yv": yv, "d_cols": [dc[m_y] for dc in d_cols]}
        for lag_idx in range(lag_l):
            se = math.sqrt(max(s2 * float(cov_diag[lag_idx + 1]), 1e-18))
            t_stat = abs(float(beta[lag_idx + 1])) / se
            pv = float(2.0 * stats.t.sf(t_stat, df=df))
            pvals.append(pv)
            p_keys.append((tgt, lag_idx + 1))

    sel_mask = bh_fdr(pvals, q=bh_q)
    sel_by_tgt: dict[str, list[tuple[int, float]]] = {t: [] for t in targets}
    for ok, (tgt, lag_val), pv in zip(sel_mask, p_keys, pvals):
        if ok:
            sel_by_tgt[tgt].append((lag_val, float(pv)))

    added: list[str] = []
    pinned = set(g_base.pinned_pairs)
    for tgt in targets:
        pinned.add((knob, tgt))
        lags_sel = sel_by_tgt[tgt]
        if not lags_sel or tgt not in cand_ols:
            continue
        yv = cand_ols[tgt]["yv"]
        d_cols_m = cand_ols[tgt]["d_cols"]
        sel_cols = [d_cols_m[lg - 1] for lg, _ in lags_sel]
        x_refit = np.column_stack([np.ones(yv.size, dtype=np.float64)] + sel_cols)
        b_refit, _, _, _ = np.linalg.lstsq(x_refit, yv, rcond=1e-10)
        alpha0 = float(b_refit[0])
        slope_sum = 0.0
        for (lg, pv), coef in zip(lags_sel, b_refit[1:]):
            c_val = float(coef)
            slope_sum += c_val
            kept_edges.append(
                LaggedEdge(
                    source=knob, target=tgt, lag=lg, coef=c_val, pvalue=pv,
                    sign=1 if c_val >= 0.0 else -1, low_resolution=False,
                )
            )
            added.append(f"{knob}->{tgt}@lag{lg}({c_val:+.3f})")
        # Shift intercept so coef * cmd + new_int reproduces alpha0 + coef * (cmd - pre_val)
        new_int[tgt] = float(new_int.get(tgt, 0.0)) + alpha0 - slope_sum * pre_val

    old_desc = {f"{e.source}->{e.target}@lag{e.lag}" for e in old_k_edges}
    new_desc = {
        f"{e.source}->{e.target}@lag{e.lag}"
        for e in kept_edges
        if e.source == knob and e.target in targets
    }
    removed = sorted(old_desc - new_desc)
    upd_g = g_base.model_copy(
        update={"edges": kept_edges, "intercepts": new_int, "sigmas": new_sig,
                "pinned_pairs": sorted(pinned)}
    )
    return upd_g, added, removed


def update_ensemble(
    ensemble: GraphEnsemble,
    frame: TwinFrame,
    probe_result: ProbeResult,
    cfg: ProbeUpdateConfig | None = None,
) -> UpdateReport:
    """Reweight members on probe window (prior to refit) and replace knob->fast edges."""
    ucfg = cfg if cfg is not None else ProbeUpdateConfig()
    with telemetry_span("probe_update", "update_ensemble", extra={"knob": probe_result.knob}):
        knob = probe_result.knob
        n_m = len(ensemble.members)
        n_steps = len(frame)
        var_to_idx = {v: frame.col_index(v) for v in frame.columns}
        cmd_arr = frame.commanded(knob, source="probe")
        vals_cmd = frame.values.copy()
        k_idx = var_to_idx[knob]
        vals_cmd[:, k_idx] = np.where(np.isfinite(cmd_arr), cmd_arr, vals_cmd[:, k_idx])

        i_start = max(0, probe_result.t_start - frame.t0)
        i_end = min(n_steps - 1, probe_result.t_end - frame.t0)
        fast_sensors = [
            v for v in ensemble.variables
            if v != knob and frame.meta[v].cadence == 1 and frame.meta[v].kind == "sensor"
        ]
        fast_targets = [
            v for v in ensemble.variables
            if v != knob and frame.meta[v].cadence == 1 and frame.meta[v].kind in ("sensor", "knob")
        ]

        # Step (1): Compute member log-likelihood BEFORE re-estimation and bisect beta
        prior_w = np.array([max(1e-9, float(m.weight)) for m in ensemble.members], dtype=np.float64)
        prior_w = prior_w / float(np.sum(prior_w))
        ll_vec = np.zeros(n_m, dtype=np.float64)
        for i, m in enumerate(ensemble.members):
            eval_lo = max(m.graph.max_lag + 1, i_start + 1)
            rows_ll = np.arange(eval_lo, min(n_steps, i_end + m.graph.max_lag + 1), dtype=np.int64)
            ll_vec[i] = _eval_post_probe_loglik(
                m.graph, vals_cmd, var_to_idx, rows_ll, fast_sensors
            )
        new_w, beta, ess = _bisect_reweight(
            ll_vec, prior_w, ucfg.ess_ratio_min * float(n_m), ucfg.min_weight_floor_ratio
        )

        # Step (2): Interventional re-estimation per member (cadence-1 targets)
        d_series = np.where(np.isfinite(cmd_arr), cmd_arr - probe_result.pre_probe_value, 0.0)
        added_map: dict[int, list[str]] = {}
        removed_map: dict[int, list[str]] = {}
        updated_members: list[EnsembleMember] = []

        can_reest = probe_result.steps_run >= ucfg.min_probe_steps
        for i, m in enumerate(ensemble.members):
            if not can_reest:
                upd_g = m.graph
                add_l, rem_l = [], []
            else:
                cap_lag = 3 if probe_result.steps_run < 30 else m.graph.max_lag
                lag_l = min(max(1, cap_lag), max(1, probe_result.steps_run - 2))
                lo_ols = max(lag_l + 1, i_start + 1)
                hi_ols = min(n_steps, i_end + lag_l + 1)
                rows_ols = np.arange(lo_ols, hi_ols, dtype=np.int64)
                upd_g, add_l, rem_l = _reestimate_member(
                    m, frame, vals_cmd, d_series, probe_result.pre_probe_value,
                    knob, fast_targets, rows_ols, lag_l, ucfg.bh_q,
                )
            if ucfg.recalibrate and len(frame) >= 500:
                upd_g = calibrate_graph_for_simulation(upd_g, frame)
            added_map[m.member_id] = add_l
            removed_map[m.member_id] = rem_l
            updated_members.append(
                m.model_copy(update={"graph": upd_g, "weight": float(new_w[i])})
            )

        upd_ens = ensemble.model_copy(update={"members": updated_members})
        k_stat = knob_ident_status(frame, graph=None)
        summary = [
            f"Updated {n_m} members from {probe_result.steps_run}-step probe on '{knob}'.",
            f"Reweighted with beta={beta:.3f}, ESS={ess:.1f}/{n_m}.",
            f"Total edges added={sum(len(v) for v in added_map.values())}, "
            f"removed={sum(len(v) for v in removed_map.values())} (fast targets only).",
            f"Knob '{knob}' status: {k_stat.get(knob, 'unidentified')}.",
        ]
        return UpdateReport(
            ensemble=upd_ens, weights=[float(x) for x in new_w], ess=ess, beta=beta,
            added_edges=added_map, removed_edges=removed_map, knob_status=k_stat,
            summary_lines=summary,
        )
