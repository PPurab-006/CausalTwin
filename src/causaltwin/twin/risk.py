"""L2-regularized logistic block-risk head (IRLS/Newton) and episode survival aggregation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from scipy import stats

from causaltwin.ingest.grid import TwinFrame
from causaltwin.ingest.labels import failure_within
from causaltwin.telemetry import telemetry_span
from causaltwin.twin.features import (
    FeatureScaler,
    augment_spline_features,
    extract_feature_matrix,
    features_from_full_window,
    spline_feature_names,
)

BLOCK_HORIZON = 15
LAMBDA_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 50.0, 200.0)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def _fit_logistic_irls(
    x: np.ndarray,
    y: np.ndarray,
    l2_reg: float,
    max_iter: int = 35,
    tol: float = 1e-7,
) -> tuple[np.ndarray, float]:
    """Fit L2-penalized logistic regression by Newton-Raphson / IRLS."""
    n, d = x.shape
    x_aug = np.column_stack([np.ones(n, dtype=np.float64), x])
    theta = np.zeros(d + 1, dtype=np.float64)
    p0 = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
    theta[0] = math.log(p0 / (1.0 - p0))

    reg_vec = np.ones(d + 1, dtype=np.float64) * (l2_reg / float(n))
    reg_vec[0] = 0.0  # Do not regularize intercept

    def _loss(th: np.ndarray) -> float:
        logits = np.clip(x_aug @ th, -30.0, 30.0)
        nll = np.mean(np.logaddexp(0.0, logits) - y * logits)
        pen = 0.5 * float(np.sum(reg_vec * th * th))
        return float(nll + pen)

    cur_loss = _loss(theta)
    for _ in range(max_iter):
        p = _sigmoid(x_aug @ theta)
        w = np.clip(p * (1.0 - p), 1e-8, 0.25)
        grad = (x_aug.T @ (p - y)) / float(n) + reg_vec * theta
        hess = (x_aug.T @ (w[:, None] * x_aug)) / float(n) + np.diag(reg_vec + 1e-8)
        try:
            step_dir = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step_dir, _, _, _ = np.linalg.lstsq(hess, grad, rcond=1e-10)

        alpha = 1.0
        accepted = False
        for _ in range(10):
            cand = theta - alpha * step_dir
            cand_loss = _loss(cand)
            if cand_loss <= cur_loss + 1e-12:
                theta, cur_loss, accepted = cand, cand_loss, True
                break
            alpha *= 0.5
        if accepted and float(np.max(np.abs(alpha * step_dir))) < tol:
            break
    return theta[1:], float(theta[0])


def rank_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Rank-based ROC AUC (Mann-Whitney U statistic with tie handling)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    pos = y >= 0.5
    n_pos = int(np.sum(pos))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = stats.rankdata(p, method="average")
    u_pos = float(np.sum(ranks[pos])) - n_pos * (n_pos + 1) / 2.0
    return float(u_pos / float(n_pos * n_neg))


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean squared probability error."""
    diff = np.asarray(y_prob, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
    return float(np.mean(diff * diff))


def reliability_table(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Compute calibration reliability table across uniform probability bins."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, Any]] = []
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        label = f"[{lo:.1f}, {hi:.1f}{']' if b == n_bins - 1 else ')'}"
        mask = (y_prob >= lo) & (y_prob <= hi if b == n_bins - 1 else y_prob < hi)
        cnt = int(np.sum(mask))
        rows.append({
            "bin": label, "count": cnt,
            "mean_pred": float(np.mean(y_prob[mask])) if cnt > 0 else 0.0,
            "obs_rate": float(np.mean(y_true[mask])) if cnt > 0 else 0.0,
        })
    return pd.DataFrame(rows)


class RiskHead(BaseModel):
    """Block-risk (B=15) logistic head with H=60 survival-product episode risk.

    Causal semantics: predicts observable failure within the next B=15 steps from
    strictly causal sensor/event summaries, and composes four 15-step blocks
    `1 - prod_{j=0..3} (1 - r(t + 15j))` for H=60 episode risk. Ignoring latent
    `stress` resets on mid-horizon failure is acceptable because the episode target
    measures first-failure probability over `[t, t+60]` (survival product depends
    only on avoiding failure in each sequential block).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    weights: np.ndarray
    bias: float
    scaler: FeatureScaler
    l2_reg: float
    alarm_temp_threshold: float
    test_auc: float
    test_brier: float
    reliability: pd.DataFrame
    temp_knots: tuple[float, ...] = ()

    def predict_block_prob(self, raw_features: np.ndarray) -> np.ndarray:
        """Predict B=15 failure probability for a (N, D) or (D,) feature array."""
        aug = augment_spline_features(raw_features, self.temp_knots)
        x_scaled = self.scaler.transform(aug)
        logits = x_scaled @ self.weights + self.bias
        return _sigmoid(logits)

    def predict_episode_risk_from_paths(
        self,
        frame_slice: TwinFrame,
        sim_paths: np.ndarray,
        sim_variables: list[str],
        precomputed: tuple[np.ndarray, float, float, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Compute H=60 episode failure probability per MC path `(n_mc,)`.

        Evaluates `1 - prod_{j=0..3} (1 - r(features at t + 15j))` on the
        concatenation of observed history in `frame_slice` and `sim_paths`.
        """
        n_mc = sim_paths.shape[0]
        ctx = (
            precomputed
            if precomputed is not None
            else prepare_episode_context(frame_slice, sim_variables)
        )
        hist_tail, base_maint, base_fail, base_alarms_hist = ctx

        idx = {name: k for k, name in enumerate(sim_variables)}
        h60 = hist_tail[-60:]
        h60_fin = bool(np.all(np.isfinite(h60)) and np.all(np.isfinite(base_alarms_hist)))
        # j=0 (step_offset=0) depends solely on observed history; evaluate 1 row once
        f0 = features_from_full_window(
            h60[None, :, :], base_alarms_hist[-60:][None, :], 0, idx, base_maint, base_fail, h60_fin
        )
        surv = np.full(n_mc, 1.0 - float(self.predict_block_prob(f0)[0]), dtype=np.float64)

        all_fin = h60_fin and bool(np.all(np.isfinite(sim_paths)))
        full_win = np.concatenate(
            [np.broadcast_to(h60, (n_mc, h60.shape[0], h60.shape[1])), sim_paths], axis=1
        )
        sim_al = (sim_paths[:, :, idx["temp_core"]] >= self.alarm_temp_threshold).astype(np.float64)
        alarms_full = np.concatenate(
            [np.broadcast_to(base_alarms_hist, (n_mc, base_alarms_hist.size)), sim_al], axis=1
        )
        for j in (1, 2, 3):
            feats = features_from_full_window(
                full_win, alarms_full, 15 * j, idx, base_maint, base_fail, all_fin
            )
            surv *= 1.0 - self.predict_block_prob(feats)
        return np.clip(1.0 - surv, 0.0, 1.0)


def prepare_episode_context(
    frame_slice: TwinFrame,
    sim_variables: list[str],
) -> tuple[np.ndarray, float, float, np.ndarray]:
    """Precompute history arrays once for fast repeated `predict_episode_risk_from_paths`."""
    from causaltwin.twin.features import _steps_since_one, _steps_since_zero

    hist_tail = frame_slice.values[-60:, [frame_slice.col_index(v) for v in sim_variables]]
    last_i = len(frame_slice) - 1
    maint_col = frame_slice.values[:, frame_slice.col_index("maint_recent")]
    fail_col = frame_slice.values[:, frame_slice.col_index("failure_event")]
    base_maint = _steps_since_zero(maint_col, last_i)
    base_fail = _steps_since_one(fail_col, last_i)
    base_alarms_hist = frame_slice.values[-60:, frame_slice.col_index("alarm_flag")]
    return hist_tail, base_maint, base_fail, base_alarms_hist


def fit_risk_head(
    frame: TwinFrame,
    block_horizon: int = BLOCK_HORIZON,
    lambda_grid: tuple[float, ...] = LAMBDA_GRID,
) -> RiskHead:
    """Fit block-risk logistic regression on chronological 70/15/15 split."""
    with telemetry_span("risk_head", "fit_risk_head", extra={"block_horizon": block_horizon}):
        x_raw = extract_feature_matrix(frame)
        y_all = failure_within(frame, H=block_horizon)
        valid_idx = np.flatnonzero(np.isfinite(y_all) & np.all(np.isfinite(x_raw), axis=1))
        # Skip initial 15-step fouling burn-in so training rows have complete sensor history
        valid_idx = valid_idx[valid_idx >= 15]
        if valid_idx.size < 60:
            raise ValueError("Insufficient valid rows to fit RiskHead")

        x_v = x_raw[valid_idx]
        y_v = y_all[valid_idx]
        n = valid_idx.size
        i_tr = int(0.70 * n)
        i_va = int(0.85 * n)

        tc_col = frame.values[:, frame.col_index("temp_core")]
        tc_tr = tc_col[valid_idx[:i_tr]]
        tc_fin = tc_tr[np.isfinite(tc_tr)]
        knots: tuple[float, ...] = (
            tuple(float(q) for q in np.quantile(tc_fin, [0.75, 0.85, 0.92, 0.96, 0.985]))
            if tc_fin.size >= 50
            else ()
        )
        x_v = augment_spline_features(x_v, knots)

        x_tr, y_tr = x_v[:i_tr], y_v[:i_tr]
        x_va, y_va = x_v[i_tr:i_va], y_v[i_tr:i_va]
        x_te, y_te = x_v[i_va:], y_v[i_va:]

        mu = np.mean(x_tr, axis=0)
        sd = np.maximum(np.std(x_tr, axis=0), 1e-6)
        scaler = FeatureScaler(mean=mu, std=sd, feature_names=spline_feature_names(knots))

        x_tr_s = scaler.transform(x_tr)
        x_va_s = scaler.transform(x_va)
        x_te_s = scaler.transform(x_te)

        best_lam = float(lambda_grid[0])
        best_val_loss = float("inf")
        best_wb = (np.zeros(x_tr_s.shape[1]), 0.0)
        for lam in lambda_grid:
            w, b = _fit_logistic_irls(x_tr_s, y_tr, l2_reg=float(lam))
            p_va = np.clip(_sigmoid(x_va_s @ w + b), 1e-9, 1.0 - 1e-9)
            val_loss = -float(np.mean(y_va * np.log(p_va) + (1.0 - y_va) * np.log(1.0 - p_va)))
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_lam = float(lam)
                best_wb = (w, b)

        w_opt, b_opt = best_wb
        # 1D Platt recalibration on clipped logits (guards against spline-outlier collapse)
        z_va = np.clip(x_va_s @ w_opt + b_opt, -12.0, 12.0)[:, None]
        a_platt, b_platt = _fit_logistic_irls(z_va, y_va, l2_reg=0.01)
        scale_p = float(a_platt[0])
        w_cal = w_opt * scale_p if scale_p >= 0.15 else w_opt
        b_cal = (b_opt * scale_p + float(b_platt)) if scale_p >= 0.15 else b_opt

        p_te = _sigmoid(x_te_s @ w_cal + b_cal)
        auc = rank_auc(y_te, p_te)
        brier = brier_score(y_te, p_te)
        rel = reliability_table(y_te, p_te, n_bins=10)

        # Infer alarm temperature threshold purely from observed TwinFrame
        tc_col = frame.values[:, frame.col_index("temp_core")]
        al_col = frame.values[:, frame.col_index("alarm_flag")]
        al_temps = tc_col[np.isfinite(tc_col) & (al_col >= 0.5)]
        alarm_thresh = float(np.min(al_temps)) if al_temps.size > 0 else 78.0

        return RiskHead(
            weights=w_cal, bias=b_cal, scaler=scaler, l2_reg=best_lam,
            alarm_temp_threshold=alarm_thresh, test_auc=auc, test_brier=brier,
            reliability=rel, temp_knots=knots,
        )
