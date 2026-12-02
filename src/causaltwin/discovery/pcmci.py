"""Lag-only PCMCI-style causal structure discovery and linear-Gaussian refit."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

from causaltwin.discovery.citests import bh_fdr, parcorr_test
from causaltwin.discovery.graph import LaggedEdge, LaggedGraph
from causaltwin.ingest.grid import TwinFrame
from causaltwin.telemetry import telemetry_span

NodeLag = tuple[int, int]  # (var_index, lag >= 1)


class _FastParCorr:
    """Precomputed Gram-matrix ParCorr evaluator with per-test NaN fallback."""

    def __init__(self, mat: np.ndarray, valid_rows: np.ndarray, max_offset: int) -> None:
        self.n_vars = mat.shape[1]
        self.max_offset = max_offset
        self.n_rows = int(valid_rows.size)
        self.y_cols = [mat[valid_rows, j] for j in range(self.n_vars)]
        self.y_fin = [bool(np.all(np.isfinite(col))) for col in self.y_cols]

        self.cand_index: dict[NodeLag, int] = {}
        self.x_cols: list[np.ndarray] = []
        self.x_fin: list[bool] = []
        idx = 0
        for src in range(self.n_vars):
            for lag in range(1, max_offset + 1):
                col = mat[valid_rows - lag, src]
                self.cand_index[(src, lag)] = idx
                self.x_cols.append(col)
                self.x_fin.append(bool(np.all(np.isfinite(col))))
                idx += 1

        self.all_x_fin_idx = [i for i, ok in enumerate(self.x_fin) if ok]
        self.x_to_gram = {ci: gi for gi, ci in enumerate(self.all_x_fin_idx)}
        if self.all_x_fin_idx and self.n_rows > 0:
            xc_mat = np.column_stack(
                [self.x_cols[i] - np.mean(self.x_cols[i]) for i in self.all_x_fin_idx]
            )
            self.g_xx = xc_mat.T @ xc_mat
            fin_y = [j for j in range(self.n_vars) if self.y_fin[j]]
            if fin_y:
                yc_mat = np.column_stack(
                    [self.y_cols[j] - np.mean(self.y_cols[j]) for j in fin_y]
                )
                self.g_xy = xc_mat.T @ yc_mat
                self.y_ss = {
                    j: float(np.dot(yc_mat[:, yi], yc_mat[:, yi])) for yi, j in enumerate(fin_y)
                }
                self.y_gram_idx = {j: yi for yi, j in enumerate(fin_y)}
            else:
                self.g_xy = np.empty((len(self.all_x_fin_idx), 0))
                self.y_ss = {}
                self.y_gram_idx = {}
        else:
            self.g_xx = np.empty((0, 0))
            self.g_xy = np.empty((0, 0))
            self.y_ss = {}
            self.y_gram_idx = {}

    def test(self, cand: NodeLag, target_j: int, cond: list[NodeLag]) -> tuple[float, float, int]:
        ci = self.cand_index[cand]
        z_cis = [self.cand_index[c] for c in cond]
        if self.y_fin[target_j] and self.x_fin[ci] and all(self.x_fin[zc] for zc in z_cis):
            k = len(z_cis)
            df = self.n_rows - k - 2
            if df <= 0:
                return 0.0, 1.0, self.n_rows
            gx = self.x_to_gram[ci]
            gy = self.y_gram_idx[target_j]
            xy_val = float(self.g_xy[gx, gy])
            xx_val = float(self.g_xx[gx, gx])
            yy_val = self.y_ss[target_j]
            if k > 0:
                gz = [self.x_to_gram[zc] for zc in z_cis]
                gram = self.g_xx[np.ix_(gz, gz)]
                rhs = np.column_stack([self.g_xx[gz, gx], self.g_xy[gz, gy]])
                try:
                    beta = np.linalg.solve(gram, rhs)
                except np.linalg.LinAlgError:
                    beta, _, _, _ = np.linalg.lstsq(gram, rhs, rcond=1e-10)
                xy_val -= float(rhs[:, 0] @ beta[:, 1])
                xx_val -= float(rhs[:, 0] @ beta[:, 0])
                yy_val -= float(rhs[:, 1] @ beta[:, 1])
            if xx_val <= 1e-12 or yy_val <= 1e-12:
                return 0.0, 1.0, self.n_rows
            r = float(np.clip(xy_val / math.sqrt(xx_val * yy_val), -1.0 + 1e-12, 1.0 - 1e-12))
            t_stat = r * math.sqrt(df / (1.0 - r * r))
            return r, float(2.0 * stats.t.sf(abs(t_stat), df=df)), self.n_rows

        z_mat = np.column_stack([self.x_cols[zc] for zc in z_cis]) if z_cis else None
        return parcorr_test(self.x_cols[ci], self.y_cols[target_j], z_mat)


def _select_parents_pc1(
    evaluator: _FastParCorr,
    target_j: int,
    n_vars: int,
    max_lag: int,
    alpha_pc: float,
    max_cond_dim: int,
    cadences: list[int],
    min_abs_r: float,
) -> list[NodeLag]:
    """PC1-style iterative conditioning and pruning for one target variable."""
    tgt_cad = cadences[target_j]
    surviving: list[tuple[NodeLag, float]] = []
    min_r: dict[NodeLag, float] = {}
    for src in range(n_vars):
        floor = min_abs_r if (tgt_cad == 1 and cadences[src] == 1) else 0.0
        for lag in range(1, max_lag + 1):
            cand = (src, lag)
            r, pval, _ = evaluator.test(cand, target_j, [])
            if pval <= alpha_pc and abs(r) >= floor:
                abs_r = abs(r)
                surviving.append((cand, abs_r))
                min_r[cand] = abs_r

    surviving.sort(key=lambda item: item[1], reverse=True)
    parents = [c for c, _ in surviving]

    for cond_dim in range(1, max_cond_dim + 1):
        if len(parents) - 1 < cond_dim:
            break
        next_parents: list[tuple[NodeLag, float]] = []
        for cand in parents:
            floor = min_abs_r if (tgt_cad == 1 and cadences[cand[0]] == 1) else 0.0
            pool = [p for p in parents if p != cand]
            r, pval, _ = evaluator.test(cand, target_j, pool[:cond_dim])
            if pval <= alpha_pc and abs(r) >= floor:
                if len(pool) > cond_dim:
                    r2, pval2, _ = evaluator.test(cand, target_j, pool[1 : 1 + cond_dim])
                    if pval2 > alpha_pc or abs(r2) < floor:
                        continue
                    r = r2 if abs(r2) < abs(r) else r
                abs_r = min(min_r.get(cand, abs(r)), abs(r))
                min_r[cand] = abs_r
                next_parents.append((cand, abs_r))
        next_parents.sort(key=lambda item: item[1], reverse=True)
        parents = [c for c, _ in next_parents]
    return parents


def _fit_target_ols(
    evaluator: _FastParCorr,
    target_j: int,
    selected: list[tuple[NodeLag, float]],
) -> tuple[float, float, list[float]]:
    """Refit linear-Gaussian OLS on selected lagged parents for one target."""
    y = evaluator.y_cols[target_j]
    mask = np.isfinite(y)
    cols: list[np.ndarray] = []
    for cand, _ in selected:
        col = evaluator.x_cols[evaluator.cand_index[cand]]
        mask &= np.isfinite(col)
        cols.append(col)

    yv = y[mask]
    if yv.size < max(5, len(cols) + 2):
        mean_y = float(np.nanmean(y)) if np.any(np.isfinite(y)) else 0.0
        std_y = float(np.nanstd(y)) if np.any(np.isfinite(y)) else 1.0
        return mean_y, max(std_y, 1e-6), [0.0] * len(cols)
    if not cols:
        return float(np.mean(yv)), max(float(np.std(yv, ddof=1)), 1e-6), []

    design = np.column_stack([np.ones(yv.size, dtype=np.float64)] + [c[mask] for c in cols])
    beta, _, _, _ = np.linalg.lstsq(design, yv, rcond=1e-10)
    resid = yv - design @ beta
    ddof = min(yv.size - 1, len(cols) + 1)
    sigma = float(np.sqrt(np.sum(resid * resid) / max(1, yv.size - ddof)))
    return float(beta[0]), max(sigma, 1e-6), [float(b) for b in beta[1:]]


def discover_pcmci(
    frame: TwinFrame,
    max_lag: int = 4,
    alpha_pc: float = 0.05,
    q_fdr: float = 0.05,
    max_cond_dim: int = 3,
    min_abs_r: float = 0.05,
    row_indices: np.ndarray | None = None,
    variables: list[str] | None = None,
) -> LaggedGraph:
    """Discover a lag-only (lag >= 1) causal graph using PCMCI + per-target BH FDR.

    Assumption: no contemporaneous (lag=0) causal effects exist in the plant;
    every structural link operates at lag 1..max_lag. Edges incident to any
    variable with cadence > 1 are flagged `low_resolution=True` and exempt from
    the `min_abs_r` finite-sample noise floor to preserve LOCF-attenuated links.
    """
    with telemetry_span(
        "discovery",
        "discover_pcmci",
        extra={
            "max_lag": max_lag,
            "alpha_pc": alpha_pc,
            "q_fdr": q_fdr,
            "max_cond_dim": max_cond_dim,
        },
    ):
        if variables is None:
            variables = [c for c in frame.columns if frame.meta[c].kind in ("knob", "sensor")]
        col_idxs = [frame.col_index(v) for v in variables]
        mat = frame.values[:, col_idxs]
        n_steps, n_vars = mat.shape
        max_offset = 2 * max_lag
        if row_indices is None:
            valid_rows = np.arange(max_offset, n_steps, dtype=np.int64)
        else:
            valid_rows = np.asarray(row_indices, dtype=np.int64)
            valid_rows = valid_rows[valid_rows >= max_offset]

        cadence_list = [frame.meta[v].cadence for v in variables]
        evaluator = _FastParCorr(mat, valid_rows, max_offset)
        pc_parents = {
            j: _select_parents_pc1(
                evaluator, j, n_vars, max_lag, alpha_pc, max_cond_dim, cadence_list, min_abs_r
            )
            for j in range(n_vars)
        }

        edges: list[LaggedEdge] = []
        intercepts: dict[str, float] = {}
        sigmas: dict[str, float] = {}
        cadences = {v: frame.meta[v].cadence for v in variables}

        for j in range(n_vars):
            tgt_name = variables[j]
            cands = pc_parents[j]
            if not cands:
                b0, sig, _ = _fit_target_ols(evaluator, j, [])
                intercepts[tgt_name] = b0
                sigmas[tgt_name] = sig
                continue

            pvals: list[float] = []
            rs: list[float] = []
            for src, lag in cands:
                cond_set: list[NodeLag] = [p for p in pc_parents[j] if p != (src, lag)]
                seen = set(cond_set)
                seen.add((src, lag))
                for p_src, p_lag in pc_parents[src]:
                    shifted = p_lag + lag
                    if shifted <= max_offset and (p_src, shifted) not in seen:
                        cond_set.append((p_src, shifted))
                        seen.add((p_src, shifted))
                r_mci, pval, _ = evaluator.test((src, lag), j, cond_set)
                rs.append(r_mci)
                pvals.append(pval)

            rejected = bh_fdr(pvals, q=q_fdr)
            selected: list[tuple[NodeLag, float]] = []
            for i in range(len(cands)):
                src_idx, _ = cands[i]
                floor = min_abs_r if (cadence_list[j] == 1 and cadence_list[src_idx] == 1) else 0.0
                if rejected[i] and abs(rs[i]) >= floor:
                    selected.append((cands[i], pvals[i]))

            b0, sig, coefs = _fit_target_ols(evaluator, j, selected)
            intercepts[tgt_name] = b0
            sigmas[tgt_name] = sig
            for ((src_idx, lag), pval), coef in zip(selected, coefs):
                if abs(coef) <= 1e-12:
                    continue
                src_name = variables[src_idx]
                edges.append(
                    LaggedEdge(
                        source=src_name,
                        target=tgt_name,
                        lag=lag,
                        coef=coef,
                        pvalue=float(pval),
                        sign=1 if coef >= 0 else -1,
                        low_resolution=(cadences[src_name] > 1 or cadences[tgt_name] > 1),
                    )
                )

        return LaggedGraph(
            variables=variables,
            edges=edges,
            intercepts=intercepts,
            sigmas=sigmas,
            cadences=cadences,
            max_lag=max_lag,
            config={"alpha_pc": alpha_pc, "q_fdr": q_fdr, "max_cond_dim": max_cond_dim},
        )
