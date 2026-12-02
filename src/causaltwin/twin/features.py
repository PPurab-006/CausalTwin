"""Strictly causal feature extraction for failure risk prediction."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict

from causaltwin.ingest.grid import TwinFrame, VarMeta

STEPS_CAP = 600.0

FEATURE_NAMES: tuple[str, ...] = (
    "temp_core_mean_15", "temp_core_max_15", "temp_core_std_15",
    "temp_core_mean_60", "temp_core_max_60", "temp_core_std_60",
    "temp_core_mean_15_sq", "temp_core_mean_60_sq",
    "vibration_mean_15", "vibration_mean_60",
    "motor_current_mean_15", "motor_current_mean_60", "pressure_mean_60",
    "feed_rate_mean_15", "coolant_flow_mean_15", "fouling_idx_last",
    "steps_since_maint", "steps_since_failure", "alarm_count_60",
)


class FeatureScaler(BaseModel):
    """Training-split feature standardization parameters."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    mean: np.ndarray
    std: np.ndarray
    feature_names: list[str]

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Standardize feature vector or matrix using training statistics."""
        arr = np.asarray(x, dtype=np.float64)
        scaled = (arr - self.mean) / self.std
        return np.nan_to_num(scaled, nan=0.0)


def _col_names(meta: dict[str, VarMeta] | Sequence[str]) -> list[str]:
    return list(meta.keys()) if isinstance(meta, dict) else list(meta)


def _safe_window_stats(col: np.ndarray, i: int, win: int) -> tuple[float, float, float]:
    """Compute (mean, max, std) over values[max(0, i-win+1):i+1] handling NaNs."""
    lo = max(0, i - win + 1)
    seg = col[lo : i + 1]
    fin = seg[np.isfinite(seg)]
    if fin.size == 0:
        hist = col[: i + 1]
        hist_fin = hist[np.isfinite(hist)]
        if hist_fin.size == 0:
            return 0.0, 0.0, 0.0
        val = float(hist_fin[-1])
        return val, val, 0.0
    m = float(np.mean(fin))
    mx = float(np.max(fin))
    sd = float(np.std(fin)) if fin.size >= 2 else 0.0
    return m, mx, sd


def _last_finite(col: np.ndarray, i: int) -> float:
    hist = col[: i + 1]
    fin = hist[np.isfinite(hist)]
    return float(fin[-1]) if fin.size > 0 else 0.0


def _steps_since_zero(col: np.ndarray, i: int) -> float:
    """Steps since last zero (`maint_recent == 0`) up to step i, capped at 600."""
    lo = max(0, i - int(STEPS_CAP))
    seg = col[lo : i + 1]
    hits = np.flatnonzero(np.isfinite(seg) & (seg <= 0.5))
    if hits.size == 0:
        return STEPS_CAP
    return float(min(STEPS_CAP, (seg.size - 1) - int(hits[-1])))


def _steps_since_one(col: np.ndarray, i: int) -> float:
    """Steps since last active impulse (`failure_event == 1`) up to i, capped at 600."""
    lo = max(0, i - int(STEPS_CAP))
    seg = col[lo : i + 1]
    hits = np.flatnonzero(np.isfinite(seg) & (seg >= 0.5))
    if hits.size == 0:
        return STEPS_CAP
    return float(min(STEPS_CAP, (seg.size - 1) - int(hits[-1])))


def features_at(
    values: np.ndarray,
    i: int,
    meta: dict[str, VarMeta] | Sequence[str],
) -> np.ndarray:
    """Extract 19 strictly causal features at step i using only values[:i+1].

    Causal semantics: never accesses any index > i; relies on TwinFrame's causal
    LOCF/age rules and falls back to last-finite <= i for burn-in NaNs.
    """
    if i < 0 or i >= values.shape[0]:
        raise IndexError(f"Step index {i} out of bounds for T={values.shape[0]}")
    names = _col_names(meta)
    idx = {name: j for j, name in enumerate(names)}

    tc_m15, tc_mx15, tc_sd15 = _safe_window_stats(values[:, idx["temp_core"]], i, 15)
    tc_m60, tc_mx60, tc_sd60 = _safe_window_stats(values[:, idx["temp_core"]], i, 60)
    vib_15 = _safe_window_stats(values[:, idx["vibration"]], i, 15)[0]
    vib_60 = _safe_window_stats(values[:, idx["vibration"]], i, 60)[0]
    cur_15 = _safe_window_stats(values[:, idx["motor_current"]], i, 15)[0]
    cur_60 = _safe_window_stats(values[:, idx["motor_current"]], i, 60)[0]
    prs_60 = _safe_window_stats(values[:, idx["pressure"]], i, 60)[0]
    feed_15 = _safe_window_stats(values[:, idx["feed_rate"]], i, 15)[0]
    cool_15 = _safe_window_stats(values[:, idx["coolant_flow"]], i, 15)[0]
    foul_last = _last_finite(values[:, idx["fouling_idx"]], i)

    s_maint = (
        _steps_since_zero(values[:, idx["maint_recent"]], i) if "maint_recent" in idx else STEPS_CAP
    )
    s_fail = (
        _steps_since_one(values[:, idx["failure_event"]], i)
        if "failure_event" in idx
        else STEPS_CAP
    )
    if "alarm_flag" in idx:
        lo = max(0, i - 59)
        seg = values[lo : i + 1, idx["alarm_flag"]]
        alarms_60 = float(np.nansum(seg))
    else:
        alarms_60 = 0.0

    return np.array(
        [
            tc_m15,
            tc_mx15,
            tc_sd15,
            tc_m60,
            tc_mx60,
            tc_sd60,
            tc_m15 * tc_m15,
            tc_m60 * tc_m60,
            vib_15,
            vib_60,
            cur_15,
            cur_60,
            prs_60,
            feed_15,
            cool_15,
            foul_last,
            s_maint,
            s_fail,
            alarms_60,
        ],
        dtype=np.float64,
    )


def extract_feature_matrix(frame: TwinFrame) -> np.ndarray:
    """Compute feature matrix (T, n_features) across all steps in TwinFrame."""
    n_steps = len(frame)
    out = np.empty((n_steps, len(FEATURE_NAMES)), dtype=np.float64)
    for i in range(n_steps):
        out[i] = features_at(frame.values, i, frame.columns)
    return out


def spline_feature_names(temp_knots: Sequence[float]) -> list[str]:
    """Return base + hinge spline feature names for given temperature knots."""
    names = list(FEATURE_NAMES)
    for tag in ("tc_m15", "tc_mx15", "tc_m60", "tc_mx60"):
        for idx in range(len(temp_knots)):
            names.append(f"{tag}_hinge_{idx}")
            names.append(f"{tag}_hinge2_{idx}")
    return names


def augment_spline_features(base_x: np.ndarray, temp_knots: Sequence[float]) -> np.ndarray:
    """Append linear/quadratic hinge splines on temp_core summary columns (0, 1, 3, 4)."""
    if not temp_knots:
        return base_x
    single = base_x.ndim == 1
    x2 = base_x[None, :] if single else base_x
    extra: list[np.ndarray] = []
    for col_i in (0, 1, 3, 4):
        v = x2[:, col_i]
        for knot in temp_knots:
            h = np.maximum(0.0, v - float(knot))
            extra.append(h)
            extra.append(h * h)
    out = np.column_stack([x2] + extra)
    return out[0] if single else out


def _fast_mean(arr: np.ndarray, af: bool = False) -> np.ndarray:
    if af or np.all(np.isfinite(arr)):
        return np.mean(arr, axis=1)
    fin = np.isfinite(arr)
    cnt = np.sum(fin, axis=1)
    out = np.full(arr.shape[0], np.nan, dtype=np.float64)
    return np.divide(np.nansum(arr, axis=1), cnt, out=out, where=cnt > 0)


def _fast_max(arr: np.ndarray, af: bool = False) -> np.ndarray:
    if af or np.all(np.isfinite(arr)):
        return np.max(arr, axis=1)
    fin = np.isfinite(arr)
    mx = np.max(np.where(fin, arr, -np.inf), axis=1)
    return np.where(np.any(fin, axis=1), mx, np.nan)


def _fast_std(
    arr: np.ndarray, mu: np.ndarray | None = None, af: bool = False
) -> np.ndarray:
    if af or np.all(np.isfinite(arr)):
        m = mu if mu is not None else np.mean(arr, axis=1)
        return np.sqrt(np.maximum(np.mean(arr * arr, axis=1) - m * m, 0.0))
    has = np.any(np.isfinite(arr), axis=1, keepdims=True)
    return np.nanstd(np.where(has, arr, 0.0), axis=1)


def _fast_sum(arr: np.ndarray, af: bool = False) -> np.ndarray:
    if af or np.all(np.isfinite(arr)):
        return np.sum(arr, axis=1)
    return np.nansum(arr, axis=1)


def features_from_full_window(
    full_win: np.ndarray,
    alarms_full: np.ndarray,
    step_offset: int,
    idx: dict[str, int],
    base_maint: float,
    base_fail: float,
    assume_finite: bool = False,
) -> np.ndarray:
    """Zero-copy view feature extraction from pre-concatenated `[hist60, paths]`."""
    n_mc = full_win.shape[0]
    hi = 60 + step_offset
    w60 = full_win[:, step_offset:hi, :]
    w15 = full_win[:, hi - 15 : hi, :]
    tc_i = idx["temp_core"]
    tc_w15, tc_w60 = w15[:, :, tc_i], w60[:, :, tc_i]
    af = assume_finite
    tc_m15 = _fast_mean(tc_w15, af)
    tc_mx15 = _fast_max(tc_w15, af)
    tc_sd15 = _fast_std(tc_w15, tc_m15, af)
    tc_m60 = _fast_mean(tc_w60, af)
    tc_mx60 = _fast_max(tc_w60, af)
    tc_sd60 = _fast_std(tc_w60, tc_m60, af)
    foul_raw = w60[:, -1, idx["fouling_idx"]]
    foul_last = np.where(np.isfinite(foul_raw), foul_raw, 0.0)
    s_maint = np.full(n_mc, min(STEPS_CAP, base_maint + step_offset), dtype=np.float64)
    s_fail = np.full(n_mc, min(STEPS_CAP, base_fail + step_offset), dtype=np.float64)
    alarms_60 = _fast_sum(alarms_full[:, step_offset:hi], af)
    return np.column_stack(
        [
            tc_m15, tc_mx15, tc_sd15, tc_m60, tc_mx60, tc_sd60, tc_m15 * tc_m15, tc_m60 * tc_m60,
            _fast_mean(w15[:, :, idx["vibration"]], af),
            _fast_mean(w60[:, :, idx["vibration"]], af),
            _fast_mean(w15[:, :, idx["motor_current"]], af),
            _fast_mean(w60[:, :, idx["motor_current"]], af),
            _fast_mean(w60[:, :, idx["pressure"]], af),
            _fast_mean(w15[:, :, idx["feed_rate"]], af),
            _fast_mean(w15[:, :, idx["coolant_flow"]], af),
            foul_last, s_maint, s_fail, alarms_60,
        ]
    )


def features_batch_at_offset(
    hist_tail: np.ndarray,
    sim_paths: np.ndarray,
    step_offset: int,
    col_names: Sequence[str],
    base_maint: float,
    base_fail: float,
    base_alarms_hist: np.ndarray,
    alarm_temp_threshold: float,
) -> np.ndarray:
    """Vectorized feature extraction at t + step_offset over (n_mc, horizon, n_vars)."""
    n_mc = sim_paths.shape[0]
    idx = {name: j for j, name in enumerate(col_names)}
    h60 = hist_tail[-60:]
    pad_tail = np.broadcast_to(h60, (n_mc, h60.shape[0], h60.shape[1]))
    al60 = np.broadcast_to(base_alarms_hist[-60:], (n_mc, min(60, base_alarms_hist.size)))
    if step_offset == 0:
        return features_from_full_window(pad_tail, al60, 0, idx, base_maint, base_fail)
    full_win = np.concatenate([pad_tail, sim_paths[:, :step_offset, :]], axis=1)
    sim_tc = sim_paths[:, :step_offset, idx["temp_core"]]
    sim_al = (sim_tc >= alarm_temp_threshold).astype(np.float64)
    alarms_full = np.concatenate([al60, sim_al], axis=1)
    return features_from_full_window(
        full_win, alarms_full, step_offset, idx, base_maint, base_fail
    )
