"""Multi-rate simulation calibration for fitted LaggedGraph ensemble members."""

from __future__ import annotations

import numpy as np

from causaltwin.discovery.graph import LaggedEdge, LaggedGraph
from causaltwin.ingest.grid import TwinFrame


def _select_best_slow_lag(
    frame: TwinFrame,
    rows_fresh: np.ndarray,
    idx_map: dict[str, int],
    tgt: str,
    sk: str,
    c_sk: int,
    fallback_lag: int,
    other_terms: list[LaggedEdge],
) -> int:
    """Select lag k in 1..c_sk maximizing R^2 (min residual MSE) on fresh knob transitions."""
    v_sk = frame.valid[:, idx_map[sk]]
    best_r, best_k = float("inf"), fallback_lag
    tgt_idx, sk_idx = idx_map[tgt], idx_map[sk]
    for k in range(1, c_sk + 1):
        rows_k = rows_fresh[v_sk[rows_fresh - k]]
        if rows_k.size < 80:
            continue
        yk = frame.values[rows_k, tgt_idx]
        mk = np.isfinite(yk)
        cols_k = [frame.values[rows_k - k, sk_idx]] + [
            frame.values[rows_k - e.lag, idx_map[e.source]] for e in other_terms
        ]
        for c in cols_k:
            mk &= np.isfinite(c)
        yvk = yk[mk]
        if yvk.size < len(cols_k) + 20:
            continue
        x_k = np.column_stack([np.ones(yvk.size, dtype=np.float64)] + [c[mk] for c in cols_k])
        bk, _, _, _ = np.linalg.lstsq(x_k, yvk, rcond=1e-10)
        rs = float(np.mean((yvk - x_k @ bk) ** 2))
        if rs < best_r:
            best_r, best_k = rs, k
    return best_k


def _calibrate_fast_target(
    graph: LaggedGraph,
    frame: TwinFrame,
    rows_all: np.ndarray,
    rows_fresh: np.ndarray,
    idx_map: dict[str, int],
    tgt: str,
    pinned_set: set[tuple[str, str]],
) -> tuple[list[LaggedEdge], float, float]:
    """Calibrate fast target (cad == 1) while preserving pinned interventional edges."""
    inc = graph.edges_to(tgt)
    pinned_inc = [e for e in inc if (e.source, tgt) in pinned_set]
    free_inc = [e for e in inc if (e.source, tgt) not in pinned_set]

    slow_knobs: dict[str, LaggedEdge] = {}
    other_inc: list[LaggedEdge] = []
    for e in free_inc:
        if graph.cadences.get(e.source, 1) > 1 and frame.meta[e.source].kind == "knob":
            if e.source not in slow_knobs or e.lag < slow_knobs[e.source].lag:
                slow_knobs[e.source] = e
        else:
            other_inc.append(e)

    if slow_knobs:
        sk_list = sorted(slow_knobs.keys())
        best_k_map: dict[str, int] = {}
        for sk in sk_list:
            others = other_inc + pinned_inc + [slow_knobs[s2] for s2 in sk_list if s2 != sk]
            bk = _select_best_slow_lag(
                frame, rows_fresh, idx_map, tgt, sk, graph.cadences[sk], slow_knobs[sk].lag, others
            )
            best_k_map[sk] = bk
            slow_knobs[sk] = slow_knobs[sk].model_copy(update={"lag": bk})
        psk = sk_list[0]
        rows = rows_fresh[frame.valid[rows_fresh - best_k_map[psk], idx_map[psk]]]
        if rows.size < 80:
            rows = rows_fresh
        fit_inc = other_inc + [slow_knobs[s] for s in sk_list]
    else:
        rows = rows_fresh if rows_fresh.size >= 50 else rows_all
        fit_inc = other_inc

    y = frame.values[rows, idx_map[tgt]].copy()
    m = np.isfinite(y)
    # Subtract pinned interventional edge contributions before fitting remaining parents
    cmd_cache: dict[str, np.ndarray] = {}
    for pe in pinned_inc:
        if pe.source not in cmd_cache:
            c_arr = frame.commanded(pe.source)
            obs_arr = frame.values[:, idx_map[pe.source]]
            cmd_cache[pe.source] = np.where(np.isfinite(c_arr), c_arr, obs_arr)
        xv = cmd_cache[pe.source][rows - pe.lag]
        m &= np.isfinite(xv)
        y = np.where(m, y - pe.coef * xv, y)

    cols = [frame.values[rows - e.lag, idx_map[e.source]] for e in fit_inc]
    for c in cols:
        m &= np.isfinite(c)
    yv = y[m]
    if not cols or yv.size < len(cols) + 10:
        return (
            pinned_inc + fit_inc,
            float(graph.intercepts.get(tgt, 0.0)),
            float(graph.sigmas.get(tgt, 1.0)),
        )
    x_mat = np.column_stack([np.ones(yv.size, dtype=np.float64)] + [c[m] for c in cols])
    beta, _, _, _ = np.linalg.lstsq(x_mat, yv, rcond=1e-10)
    res = yv - x_mat @ beta
    fitted = [
        e.model_copy(update={"coef": float(cf), "sign": 1 if float(cf) >= 0 else -1})
        for e, cf in zip(fit_inc, beta[1:])
    ]
    return pinned_inc + fitted, float(beta[0]), max(float(np.sqrt(np.mean(res * res))), 1e-6)


def calibrate_graph_for_simulation(graph: LaggedGraph, frame: TwinFrame) -> LaggedGraph:
    """Refit multi-rate edge coefficients on `frame` for faithful `do()` rollout."""
    n_f = len(frame)
    start_row = max(10, 2 * graph.max_lag)
    if n_f <= start_row + 20:
        return graph
    rows_all = np.arange(start_row, n_f)
    idx_map = {v: frame.col_index(v) for v in graph.variables}
    pinned_set = set(graph.pinned_pairs)
    new_edges: list[LaggedEdge] = []
    new_int: dict[str, float] = {}
    new_sig: dict[str, float] = {}

    for tgt in graph.variables:
        inc = graph.edges_to(tgt)
        tgt_cad = graph.cadences.get(tgt, 1)
        v_tgt = frame.valid[:, idx_map[tgt]]
        rows_fresh = rows_all[v_tgt[rows_all]]
        if tgt_cad == 1:
            ed, it, sg = _calibrate_fast_target(
                graph, frame, rows_all, rows_fresh, idx_map, tgt, pinned_set
            )
            new_edges.extend(ed)
            new_int[tgt] = it
            new_sig[tgt] = sg
            continue

        cad_c = tgt_cad
        rows = rows_fresh[frame.valid[rows_fresh - cad_c, idx_map[tgt]]]
        if rows.size < 50:
            new_int[tgt] = float(graph.intercepts.get(tgt, 0.0))
            new_sig[tgt] = float(graph.sigmas.get(tgt, 1.0))
            new_edges.extend(inc)
            continue
        cross_reps: dict[str, LaggedEdge] = {}
        for e in inc:
            if e.source != tgt and (e.source not in cross_reps or e.lag < cross_reps[e.source].lag):
                cross_reps[e.source] = e
        cross_list = list(cross_reps.values())
        y = frame.values[rows, idx_map[tgt]]
        self_c = frame.values[rows - cad_c, idx_map[tgt]]
        cols = [self_c] + [
            frame.values[
                rows - (cad_c if graph.cadences.get(e.source, 1) > 1 else e.lag),
                idx_map[e.source],
            ]
            for e in cross_list
        ]
        m = np.isfinite(y)
        for c in cols:
            m &= np.isfinite(c)
        yv = y[m]
        if yv.size < len(cols) + 10:
            new_int[tgt] = float(graph.intercepts.get(tgt, 0.0))
            new_sig[tgt] = float(graph.sigmas.get(tgt, 1.0))
            new_edges.extend(inc)
            continue
        x_mat = np.column_stack([np.ones(yv.size, dtype=np.float64)] + [c[m] for c in cols])
        beta, _, _, _ = np.linalg.lstsq(x_mat, yv, rcond=1e-10)
        res = yv - x_mat @ beta
        s_c = max(float(np.sqrt(np.mean(res * res))), 1e-6)
        a_c = float(np.clip(beta[1], 0.02, 0.99))
        a_1 = a_c ** (1.0 / float(cad_c))
        sc = (1.0 - a_1) / (1.0 - a_c)
        new_int[tgt] = float(beta[0]) * sc
        new_sig[tgt] = max(s_c * float(np.sqrt((1.0 - a_1 * a_1) / (1.0 - a_c * a_c))), 1e-6)
        new_edges.append(
            LaggedEdge(
                source=tgt,
                target=tgt,
                lag=1,
                coef=a_1,
                pvalue=0.0,
                sign=1,
                low_resolution=True,
            )
        )
        for e, cf in zip(cross_list, beta[2:]):
            c1 = float(cf) * sc
            new_edges.append(e.model_copy(update={"coef": c1, "sign": 1 if c1 >= 0 else -1}))

    return graph.model_copy(update={"edges": new_edges, "intercepts": new_int, "sigmas": new_sig})
