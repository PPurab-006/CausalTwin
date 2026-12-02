"""Block bootstrap sampling and OOB Gaussian likelihood helpers."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from causaltwin.discovery.graph import LaggedGraph
from causaltwin.ingest.grid import TwinFrame

DEFAULT_ALPHA_PC: tuple[float, ...] = (0.05, 0.2)
DEFAULT_Q_FDR: tuple[float, ...] = (0.01, 0.05, 0.10)
DEFAULT_LAGS: tuple[int, ...] = (3, 4, 5)
DEFAULT_COND_DIMS: tuple[int, ...] = (2, 4)


def default_config_grid() -> list[dict[str, Any]]:
    """Return the default discovery hyperparameter grid for ensemble diversity."""
    return [
        {"alpha_pc": a, "q_fdr": q, "max_lag": lag, "max_cond_dim": d}
        for a, q, lag, d in itertools.product(
            DEFAULT_ALPHA_PC, DEFAULT_Q_FDR, DEFAULT_LAGS, DEFAULT_COND_DIMS
        )
    ]


def block_bootstrap_indices(
    n_samples: int,
    block_len: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Circular block bootstrap returning (boot_positions, oob_positions) in [0, n_samples)."""
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    eff_block = min(max(1, block_len), n_samples)
    n_blocks = int(math.ceil(n_samples / eff_block))
    starts = rng.integers(0, n_samples, size=n_blocks)
    offsets = np.arange(eff_block, dtype=np.int64)
    pos = (starts[:, None] + offsets[None, :]).ravel()[:n_samples] % n_samples

    oob_mask = np.ones(n_samples, dtype=bool)
    oob_mask[pos] = False
    return pos, np.flatnonzero(oob_mask)


def compute_oob_loglik(
    graph: LaggedGraph,
    frame: TwinFrame,
    oob_rows: np.ndarray,
) -> float:
    """Mean one-step Gaussian log-likelihood over out-of-bag time rows."""
    if oob_rows.size == 0:
        return 0.0
    col_idxs = [frame.col_index(v) for v in graph.variables]
    mat = frame.values[:, col_idxs]
    preds = graph.predict_from_matrix(mat, oob_rows)
    total_ll = 0.0
    total_n = 0
    for var, (y_true, y_pred, mask) in preds.items():
        if not np.any(mask):
            continue
        sigma = max(graph.sigmas.get(var, 1.0), 1e-6)
        err = (y_true[mask] - y_pred[mask]) / sigma
        ll = -0.5 * (math.log(2.0 * math.pi) + 2.0 * math.log(sigma) + err * err)
        total_ll += float(np.sum(ll))
        total_n += int(np.sum(mask))
    return total_ll / float(total_n) if total_n > 0 else 0.0
