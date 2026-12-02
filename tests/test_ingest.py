"""Unit and integration tests for Batch 2 ingestion, labeling, and leakage guard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from causaltwin.ingest import TwinFrame, assert_no_lookahead, build_frame, failure_within
from causaltwin.plant import HIDDEN_VARS, SCMPlant, emit_heterogeneous_logs
from causaltwin.plant.logs import SAMPLING_PERIODS


def test_build_frame_round_trip_valid_age_and_no_hidden() -> None:
    """Verify round-trip fast-sensor values, valid mask, age, cadences, and zero hidden vars."""
    plant = SCMPlant(preset="medium", seed=42)
    run_df = plant.run(400)
    from causaltwin.plant.logs import logs_from_run

    long_df, events_df = logs_from_run(run_df, plant.get_events(), seed=11, missing_rate=0.04)
    frame = build_frame(long_df, events_df, step=1)
    assert isinstance(frame, TwinFrame)
    assert len(frame) == 400

    for h in HIDDEN_VARS:
        assert h not in frame.columns
        assert h not in frame.meta

    # Fast sensor values at valid==True steps match true trajectory exactly.
    tc_idx = frame.col_index("temp_core")
    tc_valid = frame.valid[:, tc_idx]
    assert np.all(frame.age[tc_valid, tc_idx] == 0)
    assert np.allclose(frame.values[tc_valid, tc_idx], run_df["temp_core"].to_numpy()[tc_valid])

    # Slow sensor has age == -1 before first sample (t=15 -> idx=14) and LOCF afterwards.
    foul_idx = frame.col_index("fouling_idx")
    assert np.all(frame.age[:14, foul_idx] == -1)
    assert np.all(np.isnan(frame.values[:14, foul_idx]))
    assert frame.age[14, foul_idx] == 0
    assert np.all(np.isfinite(frame.values[14:, foul_idx]))
    assert frame.min_resolvable_lag == {k: m.cadence for k, m in frame.meta.items()}
    assert frame.meta["fouling_idx"].cadence == SAMPLING_PERIODS["fouling_idx"]


def test_fast_sensor_carry_limit_and_duplicates() -> None:
    """Fast sensors carry at most 3 steps then become NaN; duplicates in a step are averaged."""
    long_df = pd.DataFrame(
        [
            {"t": 1.1, "var": "temp_core", "value": 70.0, "source": "scada_fast"},
            {"t": 1.2, "var": "temp_core", "value": 74.0, "source": "scada_fast"},
            {"t": 6.9, "var": "temp_core", "value": 76.0, "source": "scada_fast"},
        ]
    )
    events_df = pd.DataFrame(columns=["t", "event_type", "payload"])
    frame = build_frame(long_df, events_df, step=1)
    j = frame.col_index("temp_core")
    # t=1 averaged (72.0), t=2..4 carried (age 1..3), t=5..6 NaN (age 4..5), t=7 valid (76.0)
    assert frame.values[0, j] == pytest.approx(72.0)
    assert bool(frame.valid[0, j]) is True
    assert list(frame.age[:6, j]) == [0, 1, 2, 3, 4, 5]
    assert np.all(frame.values[1:4, j] == 72.0)
    assert np.isnan(frame.values[4, j])
    assert np.isnan(frame.values[5, j])
    assert frame.values[6, j] == pytest.approx(76.0)


def test_event_encodings_and_failure_labels() -> None:
    """Verify event columns and failure_within masking."""
    plant = SCMPlant(preset="medium", seed=42)
    long_df, events_df = emit_heterogeneous_logs(plant, n_steps=1200, seed=7)
    frame = build_frame(long_df, events_df, step=1)

    maint = frame.values[:, frame.col_index("maint_recent")]
    assert np.any(maint == 0.0)
    assert np.all((maint >= 0.0) & (maint <= 60.0))

    fail_ev = frame.values[:, frame.col_index("failure_event")]
    labels = failure_within(frame, H=60)
    assert np.all(np.isnan(labels[-60:]))
    assert np.all(np.isfinite(labels[:-60]))
    fail_steps = np.flatnonzero(fail_ev > 0.5)
    assert fail_steps.size > 0
    # Step right before failure must have label == 1.0
    for fs in fail_steps:
        if fs > 0 and fs - 1 < len(labels) - 60:
            assert labels[fs - 1] == 1.0


def test_leakage_guard_passes_and_catches_lookahead() -> None:
    """assert_no_lookahead passes on build_frame and catches future-leaking functions."""
    plant = SCMPlant(preset="medium", seed=42)
    long_df, events_df = emit_heterogeneous_logs(plant, n_steps=400, seed=7)

    def _causal_features(ldf: pd.DataFrame, edf: pd.DataFrame) -> np.ndarray:
        return build_frame(ldf, edf, step=1).values

    assert_no_lookahead(_causal_features, long_df, events_df, cutoffs=(50, 150, 300))

    def _leaky_features(ldf: pd.DataFrame, edf: pd.DataFrame) -> np.ndarray:
        vals = build_frame(ldf, edf, step=1).values.copy()
        # Intentional lookahead bug: inject future row mean into step 0
        vals[:-1, 0] = vals[:-1, 0] + 0.01 * vals[1:, 0]
        return vals

    with pytest.raises(AssertionError, match="Lookahead leakage"):
        assert_no_lookahead(_leaky_features, long_df, events_df, cutoffs=(50, 150))
