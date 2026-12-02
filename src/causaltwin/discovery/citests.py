"""Partial-correlation conditional independence tests and Benjamini-Hochberg FDR."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy import stats


def parcorr_test(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray | None = None,
) -> tuple[float, float, int]:
    """Partial correlation CI test via OLS residualization with Student-t p-value.

    Causal semantics: tests conditional independence `X _|_ Y | Z` under
    linear-Gaussian dependence. Drops non-finite (NaN) rows per test only,
    never globally across unrelated columns.

    Uses centered normal equations on the (k x k) Gram matrix when well-conditioned,
    falling back to SVD `lstsq` on rank-deficient conditioning sets.
    Returns (partial_corr, pvalue, n_used).
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)

    k = 0
    z_arr: np.ndarray | None = None
    if z is not None:
        z_arr = np.asarray(z, dtype=np.float64)
        if z_arr.ndim == 1:
            z_arr = z_arr[:, None]
        k = int(z_arr.shape[1])
        if k > 0:
            mask &= np.all(np.isfinite(z_arr), axis=1)

    xv = x_arr[mask]
    yv = y_arr[mask]
    n_used = int(xv.size)
    df = n_used - k - 2
    if df <= 0:
        return 0.0, 1.0, n_used

    xc = xv - np.mean(xv)
    yc = yv - np.mean(yv)
    if k > 0 and z_arr is not None:
        zv = z_arr[mask]
        zc = zv - np.mean(zv, axis=0)
        targets = np.column_stack([xc, yc])
        gram = zc.T @ zc
        rhs = zc.T @ targets
        try:
            beta = np.linalg.solve(gram, rhs)
            resid = targets - zc @ beta
        except np.linalg.LinAlgError:
            beta, _, _, _ = np.linalg.lstsq(zc, targets, rcond=1e-10)
            resid = targets - zc @ beta
        rx = resid[:, 0]
        ry = resid[:, 1]
    else:
        rx = xc
        ry = yc

    norm_x = float(np.linalg.norm(rx))
    norm_y = float(np.linalg.norm(ry))
    if norm_x <= 1e-12 or norm_y <= 1e-12:
        return 0.0, 1.0, n_used

    r = float(np.dot(rx, ry) / (norm_x * norm_y))
    r = float(np.clip(r, -1.0 + 1e-12, 1.0 - 1e-12))
    t_stat = r * math.sqrt(df / (1.0 - r * r))
    pval = float(2.0 * stats.t.sf(abs(t_stat), df=df))
    return r, pval, n_used


def bh_fdr(pvalues: Sequence[float] | np.ndarray, q: float = 0.05) -> np.ndarray:
    """Benjamini-Hochberg false discovery rate control at level q.

    Returns a boolean array of length m where True indicates rejection.
    """
    p = np.asarray(pvalues, dtype=np.float64)
    m = p.size
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    thresholds = (np.arange(1, m + 1, dtype=np.float64) / float(m)) * float(q)
    passing = np.flatnonzero(sorted_p <= thresholds)
    rejected = np.zeros(m, dtype=bool)
    if passing.size > 0:
        k_max = int(passing[-1])
        rejected[order[: k_max + 1]] = True
    return rejected
