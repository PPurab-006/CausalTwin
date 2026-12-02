"""Ground-truth graph scoring, decoy stability, calibration, and held-out R^2."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from causaltwin.discovery.ensemble import GraphEnsemble
from causaltwin.discovery.graph import LaggedGraph
from causaltwin.ingest.grid import TwinFrame
from causaltwin.types import CausalGraph


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def _score_subset(
    learned_edges: list[Any],
    true_edges: list[Any],
) -> dict[str, Any]:
    # Lag-exact matching
    l_exact = {(e.source, e.target, e.lag): e.sign for e in learned_edges}
    t_exact = {(e.source, e.target, e.lag): e.sign for e in true_edges}
    tp_ex = set(l_exact) & set(t_exact)
    sign_ex = (
        sum(1 for k in tp_ex if l_exact[k] == t_exact[k]) / float(len(tp_ex)) if tp_ex else 0.0
    )
    exact_stats = _prf(
        len(tp_ex), len(set(l_exact) - set(t_exact)), len(set(t_exact) - set(l_exact))
    )
    exact_stats["sign_accuracy"] = sign_ex

    # Lag-agnostic matching
    l_pair_signs: dict[tuple[str, str], float] = {}
    for e in learned_edges:
        l_pair_signs[(e.source, e.target)] = l_pair_signs.get((e.source, e.target), 0.0) + e.coef
    l_pairs = {k: (1 if v >= 0 else -1) for k, v in l_pair_signs.items()}

    t_pair_signs: dict[tuple[str, str], float] = {}
    for e in true_edges:
        t_pair_signs[(e.source, e.target)] = (
            t_pair_signs.get((e.source, e.target), 0.0) + e.coefficient
        )
    t_pairs = {k: (1 if v >= 0 else -1) for k, v in t_pair_signs.items()}

    tp_ag = set(l_pairs) & set(t_pairs)
    sign_ag = (
        sum(1 for k in tp_ag if l_pairs[k] == t_pairs[k]) / float(len(tp_ag)) if tp_ag else 0.0
    )
    ag_stats = _prf(len(tp_ag), len(set(l_pairs) - set(t_pairs)), len(set(t_pairs) - set(l_pairs)))
    ag_stats["sign_accuracy"] = sign_ag

    return {"lag_exact": exact_stats, "lag_agnostic": ag_stats}


def score_graph(
    learned: LaggedGraph,
    true_graph: CausalGraph,
) -> dict[str, Any]:
    """Score a learned LaggedGraph against ground-truth observed-to-observed edges.

    Causal semantics: excludes hidden-node edges (unobserved by the learner) and
    splits non-low-resolution edges (headline) from low-resolution edges
    (incident to variables with cadence > 1).
    """
    obs_set = set(true_graph.observed_nodes)
    cadences = learned.cadences

    obs_true = [
        e for e in true_graph.edges if e.source in obs_set and e.target in obs_set
    ]
    obs_learned = [
        e for e in learned.edges if e.source in obs_set and e.target in obs_set
    ]

    def _is_low_res(src: str, tgt: str) -> bool:
        return cadences.get(src, 1) > 1 or cadences.get(tgt, 1) > 1

    true_hi = [e for e in obs_true if not _is_low_res(e.source, e.target)]
    learned_hi = [e for e in obs_learned if not _is_low_res(e.source, e.target)]

    true_lo = [e for e in obs_true if _is_low_res(e.source, e.target)]
    learned_lo = [e for e in obs_learned if _is_low_res(e.source, e.target)]

    headline = _score_subset(learned_hi, true_hi)
    low_res = _score_subset(learned_lo, true_lo)
    return {
        "headline": headline,
        "low_resolution": low_res,
        "precision": headline["lag_agnostic"]["precision"],
        "recall": headline["lag_agnostic"]["recall"],
        "f1": headline["lag_agnostic"]["f1"],
        "sign_accuracy": headline["lag_agnostic"]["sign_accuracy"],
        "exact_precision": headline["lag_exact"]["precision"],
        "exact_recall": headline["lag_exact"]["recall"],
        "exact_f1": headline["lag_exact"]["f1"],
        "exact_sign_accuracy": headline["lag_exact"]["sign_accuracy"],
    }


def decoy_false_edge_stability(ensemble: GraphEnsemble) -> float:
    """Return max stability of any aux_fan -> temp_core edge across the ensemble."""
    tbl = ensemble.edge_table()
    if tbl.empty:
        return 0.0
    sub = tbl[(tbl["source"] == "aux_fan") & (tbl["target"] == "temp_core")]
    return float(sub["stability"].max()) if not sub.empty else 0.0


def stability_calibration(
    ensemble: GraphEnsemble,
    true_graph: CausalGraph,
) -> pd.DataFrame:
    """Bin discovered edges by stability [0,0.2), ..., [0.8,1.0] and measure true rate."""
    obs_set = set(true_graph.observed_nodes)
    true_pairs = {
        (e.source, e.target)
        for e in true_graph.edges
        if e.source in obs_set and e.target in obs_set
    }
    tbl = ensemble.edge_table()
    bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
    rows: list[dict[str, Any]] = []
    for lo, hi in bins:
        label = f"[{lo:.1f}, {hi:.1f}{']' if hi == 1.0 else ')'}"
        if tbl.empty:
            rows.append({"bin": label, "count": 0, "true_count": 0, "true_fraction": 0.0})
            continue
        if hi < 1.0:
            sub = tbl[(tbl["stability"] >= lo) & (tbl["stability"] < hi)]
        else:
            sub = tbl[(tbl["stability"] >= lo) & (tbl["stability"] <= hi)]
        cnt = int(len(sub))
        t_cnt = int(
            sum(1 for r in sub.itertuples(index=False) if (r.source, r.target) in true_pairs)
        )
        rows.append(
            {
                "bin": label,
                "count": cnt,
                "true_count": t_cnt,
                "true_fraction": float(t_cnt / cnt) if cnt > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def one_step_r2(
    graph: LaggedGraph,
    frame: TwinFrame,
    eval_fraction: float = 0.20,
) -> dict[str, float]:
    """Compute held-out one-step R^2 per variable over the final `eval_fraction` of rows."""
    n_steps = frame.values.shape[0]
    split_start = max(2 * graph.max_lag, int(n_steps * (1.0 - eval_fraction)))
    eval_rows = np.arange(split_start, n_steps, dtype=np.int64)
    col_idxs = [frame.col_index(v) for v in graph.variables]
    mat = frame.values[:, col_idxs]
    preds = graph.predict_from_matrix(mat, eval_rows)

    r2_map: dict[str, float] = {}
    for var, (y_true, y_pred, mask) in preds.items():
        if int(np.sum(mask)) < 5:
            r2_map[var] = 0.0
            continue
        yv = y_true[mask]
        yp = y_pred[mask]
        ss_tot = float(np.sum((yv - np.mean(yv)) ** 2))
        if ss_tot <= 1e-12:
            r2_map[var] = 0.0
            continue
        ss_res = float(np.sum((yv - yp) ** 2))
        r2_map[var] = float(1.0 - ss_res / ss_tot)
    return r2_map
