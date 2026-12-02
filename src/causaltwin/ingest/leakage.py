"""Zero-lookahead leakage guard for ingestion and feature transforms."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def assert_no_lookahead(
    feature_fn: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray],
    long_df: pd.DataFrame,
    events_df: pd.DataFrame,
    cutoffs: tuple[int, ...] = (50, 150, 300),
    seed: int = 123,
) -> None:
    """Prove `feature_fn` at step t uses only measurements and events from <= t.

    Mutates all observations and events strictly after each cutoff `t_cut` and
    asserts that output rows corresponding to `t <= t_cut` remain bit-for-bit
    identical (including NaN positions).
    """
    rng = np.random.default_rng(seed)
    baseline = np.asarray(feature_fn(long_df.copy(), events_df.copy()), dtype=np.float64)
    if baseline.ndim == 1:
        baseline = baseline[:, None]

    for t_cut in cutoffs:
        if t_cut >= baseline.shape[0]:
            continue
        pert_long = long_df.copy()
        # Any timestamp whose snapped step is > t_cut is strictly in the future.
        future_mask = pert_long["t"].to_numpy(dtype=float) > float(t_cut) + 0.49
        if np.any(future_mask):
            n_fut = int(np.sum(future_mask))
            pert_long.loc[future_mask, "value"] = rng.normal(1e5, 1e3, size=n_fut)

        pert_events = events_df.copy()
        if not pert_events.empty:
            pert_events = pert_events[pert_events["t"].to_numpy(dtype=int) <= t_cut].copy()
        extra_events = pd.DataFrame(
            [
                {"t": t_cut + 1, "event_type": "failure", "payload": {"temp_core": 99.0}},
                {"t": t_cut + 2, "event_type": "maintenance", "payload": {"kind": "scheduled_pm"}},
                {"t": t_cut + 3, "event_type": "alarm_high_temp", "payload": {"temp_core": 99.0}},
            ]
        )
        pert_events = pd.concat([pert_events, extra_events], ignore_index=True)

        perturbed = np.asarray(feature_fn(pert_long, pert_events), dtype=np.float64)
        if perturbed.ndim == 1:
            perturbed = perturbed[:, None]

        # Compare rows up to t_cut (1-based grid index <= t_cut -> 0-based slice [:t_cut])
        n_check = min(t_cut, baseline.shape[0], perturbed.shape[0])
        if not np.array_equal(baseline[:n_check], perturbed[:n_check], equal_nan=True):
            raise AssertionError(f"Lookahead leakage detected at cutoff t_cut={t_cut}")
