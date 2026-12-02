"""Lagged causal graph models and OLS refitting for discovery and simulation."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from causaltwin.ingest.grid import TwinFrame


class LaggedEdge(BaseModel):
    """A discovered lagged causal edge fitted by OLS over selected MCI parents."""

    source: str
    target: str
    lag: int = Field(ge=1)
    coef: float
    pvalue: float
    sign: Literal[-1, 1]
    low_resolution: bool = False


class LaggedGraph(BaseModel):
    """Fitted linear-Gaussian lagged SCM graph discovered from observational data.

    Causal semantics: lag-only model (`lag >= 1`) reflecting physical propagation
    delay (`SCMPlant` has no contemporaneous cross-variable edges, so lag-0 links
    are excluded by assumption). Stores per-target intercepts and residual sigmas
    for counterfactual simulation in downstream batches.
    """

    variables: list[str]
    edges: list[LaggedEdge]
    intercepts: dict[str, float]
    sigmas: dict[str, float]
    cadences: dict[str, int]
    max_lag: int
    config: dict[str, Any] = Field(default_factory=dict)
    pinned_pairs: list[tuple[str, str]] = Field(default_factory=list)

    def edge_keys(self, *, include_low_res: bool = True) -> set[tuple[str, str, int, int]]:
        """Return set of (source, target, lag, sign) edge tuples."""
        return {
            (e.source, e.target, e.lag, e.sign)
            for e in self.edges
            if include_low_res or not e.low_resolution
        }

    def edges_to(self, target: str) -> list[LaggedEdge]:
        """Return all incoming edges into target."""
        return [e for e in self.edges if e.target == target]

    def predict_from_matrix(
        self,
        values: np.ndarray,
        row_indices: np.ndarray,
    ) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Evaluate one-step predictions on `row_indices` for each variable."""
        var_to_idx = {v: i for i, v in enumerate(self.variables)}
        out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for var in self.variables:
            j = var_to_idx[var]
            y_true = values[row_indices, j]
            incoming = self.edges_to(var)
            y_pred = np.full(row_indices.size, self.intercepts.get(var, 0.0), dtype=np.float64)
            mask = np.isfinite(y_true)
            for edge in incoming:
                src_idx = var_to_idx[edge.source]
                x_lag = values[row_indices - edge.lag, src_idx]
                mask &= np.isfinite(x_lag)
                y_pred = y_pred + edge.coef * x_lag
            out[var] = (y_true, y_pred, mask)
        return out


def refit_graph_ols(
    graph: LaggedGraph,
    frame: TwinFrame,
    train_fraction: float = 0.8,
) -> LaggedGraph:
    """Refit intercepts, edge coefficients, and sigmas by OLS on `frame`."""
    n_steps = len(frame)
    train_end = max(2 * graph.max_lag + 10, int(n_steps * train_fraction))
    rows = np.arange(2 * graph.max_lag, min(n_steps, train_end), dtype=np.int64)
    col_idxs = [frame.col_index(v) for v in graph.variables]
    mat = frame.values[:, col_idxs]
    var_to_idx = {v: i for i, v in enumerate(graph.variables)}

    new_edges: list[LaggedEdge] = []
    new_intercepts: dict[str, float] = {}
    new_sigmas: dict[str, float] = {}

    for tgt in graph.variables:
        inc = graph.edges_to(tgt)
        y = mat[rows, var_to_idx[tgt]]
        mask = np.isfinite(y)
        cols: list[np.ndarray] = []
        for e in inc:
            col = mat[rows - e.lag, var_to_idx[e.source]]
            mask &= np.isfinite(col)
            cols.append(col)
        yv = y[mask]
        if yv.size < max(5, len(cols) + 2):
            new_intercepts[tgt] = graph.intercepts.get(tgt, 0.0)
            new_sigmas[tgt] = graph.sigmas.get(tgt, 1.0)
            new_edges.extend(inc)
            continue
        if not cols:
            new_intercepts[tgt] = float(np.mean(yv))
            new_sigmas[tgt] = max(float(np.std(yv, ddof=1)), 1e-6)
            continue
        design = np.column_stack([np.ones(yv.size, dtype=np.float64)] + [c[mask] for c in cols])
        beta, _, _, _ = np.linalg.lstsq(design, yv, rcond=1e-10)
        resid = yv - design @ beta
        ddof = min(yv.size - 1, len(cols) + 1)
        new_intercepts[tgt] = float(beta[0])
        new_sigmas[tgt] = max(
            float(np.sqrt(np.sum(resid * resid) / max(1, yv.size - ddof))), 1e-6
        )
        for e, coef in zip(inc, beta[1:]):
            c_val = float(coef)
            new_edges.append(
                e.model_copy(update={"coef": c_val, "sign": 1 if c_val >= 0 else -1})
            )

    return graph.model_copy(
        update={"edges": new_edges, "intercepts": new_intercepts, "sigmas": new_sigmas}
    )
