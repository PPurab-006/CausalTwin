"""Property-based verification tests P1-P10 for the CausalTwin ground-truth plant."""

from __future__ import annotations

import dataclasses
import time

import numpy as np
import pytest

from causaltwin.plant import HIDDEN_VARS, OBSERVED_VARS, SCMPlant, emit_heterogeneous_logs
from causaltwin.plant.presets import get_preset_config
from causaltwin.types import Intervention


def _future_failure_labels(failure_events: np.ndarray, horizon: int = 60) -> np.ndarray:
    n = len(failure_events) - horizon
    return np.array(
        [np.any(failure_events[i + 1 : i + 1 + horizon]) for i in range(n)], dtype=float
    )


def test_p1_determinism_and_snapshot_restore() -> None:
    """P1: Same seed gives identical trajectories; snapshot/restore is exact."""
    for preset in ("easy", "medium", "hard"):
        p1 = SCMPlant(preset=preset, seed=1234)
        p2 = SCMPlant(preset=preset, seed=1234)
        df1 = p1.run(120)
        df2 = p2.run(120)
        assert df1.equals(df2)
        assert p1.get_events() == p2.get_events()

        snap = p1.snapshot()
        df_a = p1.run(60)
        ev_a = p1.get_events()
        p1.restore(snap)
        df_b = p1.run(60)
        ev_b = p1.get_events()
        assert df_a.equals(df_b)
        assert ev_a == ev_b


def test_p2_crn_and_paired_counterfactuals() -> None:
    """P2: Empty-intervention rollout equals baseline; paired diffs isolate intervention."""
    plant = SCMPlant(preset="hard", seed=99)
    plant.run(150)
    snap = plant.snapshot()

    base = plant.rollout_batch(snap, interventions=[], horizon=60, n_seeds=200)
    empty = plant.rollout_batch(snap, interventions=(), horizon=60, n_seeds=200)
    for var in OBSERVED_VARS:
        assert np.array_equal(base.trajectories[var], empty.trajectories[var])
    assert np.array_equal(base.failed, empty.failed)
    assert np.array_equal(base.failure_step, empty.failure_step)

    # Seed 0 in rollout_batch matches single-trajectory restore/run bit-for-bit.
    plant_copy = SCMPlant(preset="hard", seed=99)
    plant_copy.restore(snap)
    df_run = plant_copy.run(60)
    for var in OBSERVED_VARS:
        assert np.allclose(base.trajectories[var][0], df_run[var].to_numpy(), atol=0.0, rtol=0.0)

    # Intervention starting at step 15 produces zero difference for steps 0..14.
    iv = [Intervention(target="temp_sp", kind="setpoint", value=65.0, start=15, duration=30)]
    cf = plant.rollout_batch(snap, interventions=iv, horizon=60, n_seeds=200)
    for var in OBSERVED_VARS:
        assert np.array_equal(cf.trajectories[var][:, :15], base.trajectories[var][:, :15])
    assert not np.array_equal(
        cf.trajectories["temp_sp"][:, 15:], base.trajectories["temp_sp"][:, 15:]
    )
    assert not np.array_equal(
        cf.trajectories["temp_core"][:, 17:], base.trajectories["temp_core"][:, 17:]
    )


@pytest.mark.parametrize("preset", ["medium", "hard"])
def test_p3_decoy_trap(preset: str) -> None:
    """P3: aux_fan correlates > 0.4 with failure label, yet |do(aux_fan +/-20%)| < 0.02."""
    plant = SCMPlant(preset=preset, seed=42)
    df = plant.run(2500)
    labels = _future_failure_labels(df["failure_event"].to_numpy(), horizon=60)
    corr = float(np.corrcoef(df["aux_fan"].to_numpy()[: len(labels)], labels)[0, 1])
    assert corr > 0.4, f"{preset}: corr(aux_fan, failure_label)={corr:.3f} <= 0.4"

    # Evaluate oracle effect of +/-20% on a failure-prone snapshot.
    probe_plant = SCMPlant(preset=preset, seed=42)
    prone_snap = None
    for t in range(1200):
        probe_plant.step()
        if t >= 100 and t % 20 == 0:
            s = probe_plant.snapshot()
            p0 = probe_plant.oracle_failure_prob(s, [], horizon=60, n_seeds=100)
            if 0.25 <= p0 <= 0.85:
                prone_snap = s
                break
    assert prone_snap is not None
    base_p = probe_plant.oracle_failure_prob(prone_snap, [], horizon=60, n_seeds=200)
    fan_val = prone_snap.history["aux_fan"][0]
    for factor in (1.20, 0.80):
        iv = [
            Intervention(
                target="aux_fan", kind="override", value=fan_val * factor, start=0, duration=60
            )
        ]
        p_cf = probe_plant.oracle_failure_prob(prone_snap, iv, horizon=60, n_seeds=200)
        assert abs(p_cf - base_p) < 0.02, f"{preset} factor={factor}: |{p_cf}-{base_p}| >= 0.02"


def test_p4_real_lever_hard() -> None:
    """P4: In failure-prone hard states, modest do(temp_sp) or do(feed_rate) shifts prob >= 0.25."""
    plant = SCMPlant(preset="hard", seed=42)
    prone_snap = None
    for t in range(1500):
        plant.step()
        if t >= 100 and t % 20 == 0:
            s = plant.snapshot()
            p0 = plant.oracle_failure_prob(s, [], horizon=60, n_seeds=100)
            if 0.35 <= p0 <= 0.90:
                prone_snap = s
                break
    assert prone_snap is not None
    base_p = plant.oracle_failure_prob(prone_snap, [], horizon=60, n_seeds=200)
    p_tsp = plant.oracle_failure_prob(
        prone_snap,
        [Intervention(target="temp_sp", kind="setpoint", value=65.0, start=0, duration=60)],
        horizon=60,
        n_seeds=200,
    )
    p_feed = plant.oracle_failure_prob(
        prone_snap,
        [Intervention(target="feed_rate", kind="delta", value=-15.0, start=0, duration=60)],
        horizon=60,
        n_seeds=200,
    )
    assert abs(p_tsp - base_p) >= 0.25, f"temp_sp effect {p_tsp - base_p:.3f} < 0.25"
    assert abs(p_feed - base_p) >= 0.25, f"feed_rate effect {p_feed - base_p:.3f} < 0.25"


def test_p5_feedback_trap_hard() -> None:
    """P5: Observational regression temp_core ~ coolant_flow has wrong sign vs true do() effect."""
    plant = SCMPlant(preset="hard", seed=42)
    df = plant.run(2000)
    obs_slope = float(np.polyfit(df["coolant_flow"].to_numpy(), df["temp_core"].to_numpy(), 1)[0])
    assert obs_slope > 0.0, f"Expected positive observational slope, got {obs_slope:.4f}"

    snap = plant.snapshot()
    base = plant.rollout_batch(snap, [], horizon=30, n_seeds=200)
    cf = plant.rollout_batch(
        snap,
        [Intervention(target="coolant_flow", kind="delta", value=15.0, start=0, duration=30)],
        horizon=30,
        n_seeds=200,
    )
    causal_effect = float(
        np.mean(cf.trajectories["temp_core"][:, -1] - base.trajectories["temp_core"][:, -1])
    )
    assert causal_effect < 0.0, (
        f"Expected negative do(coolant_flow) effect, got {causal_effect:.4f}"
    )
    assert obs_slope * causal_effect < 0.0


def test_p6_confounding_and_hidden_exclusion() -> None:
    """P6: Hidden vars absent everywhere; feed_rate & inlet_temp correlate without direct link."""
    for preset in ("easy", "medium", "hard"):
        plant = SCMPlant(preset=preset, seed=42)
        obs = plant.step()
        df = plant.run(1500)
        snap = plant.snapshot()
        roll = plant.rollout_batch(snap, [], horizon=10, n_seeds=20)
        events = plant.get_events()

        for h in HIDDEN_VARS:
            assert h not in obs
            assert h not in df.columns
            assert h not in roll.trajectories
            for ev in events:
                assert h not in ev.payload

        g = plant.true_graph()
        direct_pairs = {(e.source, e.target) for e in g.edges}
        assert ("feed_rate", "inlet_temp") not in direct_pairs
        assert ("inlet_temp", "feed_rate") not in direct_pairs

        corr = float(np.corrcoef(df["feed_rate"].to_numpy(), df["inlet_temp"].to_numpy())[0, 1])
        if preset == "easy":
            assert abs(corr) < 0.15, f"easy preset should lack confounding, got corr={corr:.3f}"
        else:
            assert corr > 0.50, f"{preset} should show strong confounding, got corr={corr:.3f}"


def test_p7_medium_base_rate() -> None:
    """P7: Failure within H=60 steps occurs in 5% to 30% of sampled states (medium)."""
    plant = SCMPlant(preset="medium", seed=42)
    df = plant.run(2500)
    labels = _future_failure_labels(df["failure_event"].to_numpy(), horizon=60)
    rate = float(np.mean(labels))
    assert 0.05 <= rate <= 0.30, f"Medium failure base rate {rate:.3f} outside [0.05, 0.30]"


def test_p8_heterogeneous_logs() -> None:
    """P8: Verify sampling periods, jitter, missingness, events, and no hidden vars."""
    plant = SCMPlant(preset="medium", seed=42)
    sensors_df, events_df = emit_heterogeneous_logs(plant, n_steps=1500, seed=7, missing_rate=0.04)

    assert list(sensors_df.columns) == ["t", "var", "value", "source"]
    assert list(events_df.columns) == ["t", "event_type", "payload"]
    assert set(sensors_df["var"].unique()) == set(OBSERVED_VARS)
    for h in HIDDEN_VARS:
        assert h not in set(sensors_df["var"].unique())

    # Check multi-rate sampling counts: 1-min vs 5-min vs 15-min.
    counts = sensors_df.groupby("var")["t"].count().to_dict()
    assert counts["temp_core"] == 1500
    assert counts["inlet_temp"] == 300
    assert counts["fouling_idx"] == 100

    # Check timestamp jitter exists.
    t_core = sensors_df[sensors_df["var"] == "temp_core"]["t"].to_numpy()
    assert np.any(np.abs(t_core - np.round(t_core)) > 1e-4)

    # Check missingness around 4%.
    miss_frac = float(sensors_df["value"].isna().mean())
    assert 0.02 <= miss_frac <= 0.07

    # Check all required event types occur and no hidden vars leak.
    ev_types = set(events_df["event_type"].unique())
    assert {"maintenance", "alarm_high_temp", "operator_action", "failure"}.issubset(ev_types)
    op_vars = {p["var"] for p in events_df[events_df["event_type"] == "operator_action"]["payload"]}
    assert op_vars == {"aux_fan", "feed_rate"}
    for payload in events_df["payload"]:
        for h in HIDDEN_VARS:
            assert h not in payload


def test_p9_true_graph_matches_equations() -> None:
    """P9: Perturbing a coefficient propagates ONLY along declared edges in true_graph()."""
    base_plant = SCMPlant(preset="medium", seed=42)
    base_plant.run(120)
    snap = base_plant.snapshot()
    # Ensure temp_core > temp_limit so thresholded wear/stress edges are active.
    snap.history["temp_core"][0] = 80.5

    g = base_plant.true_graph()
    # Perturb feed_rate -> temp_core (lag=2) coefficient and check 1-step delta.
    pert_cfg = dataclasses.replace(
        get_preset_config("medium"), c_feed_temp=get_preset_config("medium").c_feed_temp + 0.15
    )
    pert_plant = SCMPlant(preset="medium", seed=42, config=pert_cfg)
    pert_plant.restore(snap)

    p_ref = SCMPlant(preset="medium", seed=42)
    p_ref.restore(snap)

    obs_ref = p_ref.step()
    obs_pert = pert_plant.step()
    changed = {k for k in OBSERVED_VARS if abs(obs_pert[k] - obs_ref[k]) > 1e-12}
    assert changed == {"temp_core"}

    # Verify every declared observed->observed edge propagates to its declared targets at its lag.
    for src in ("inlet_temp", "feed_rate", "coolant_flow", "aux_fan"):
        declared_targets_by_lag: dict[int, set[str]] = {}
        for edge in g.edges_from(src):
            if edge.target in OBSERVED_VARS:
                declared_targets_by_lag.setdefault(edge.lag, set()).add(edge.target)
        for lag in (1, 2, 3):
            s_pert = snap.model_copy(deep=True)
            s_pert.history[src][lag - 1] += 2.0
            r0 = base_plant.rollout_batch(snap, [], horizon=1, n_seeds=1)
            r1 = base_plant.rollout_batch(s_pert, [], horizon=1, n_seeds=1)
            obs_changed = {
                v
                for v in OBSERVED_VARS
                if abs(float(r1.trajectories[v][0, 0] - r0.trajectories[v][0, 0])) > 1e-10
            }
            expected = declared_targets_by_lag.get(lag, set())
            assert obs_changed == expected, (
                f"src={src} lag={lag}: got {obs_changed}, expected {expected}"
            )


def test_p10_vectorized_rollout_speed() -> None:
    """P10: Vectorized rollout (60 steps x 200 seeds) finishes well under 1.0 second."""
    plant = SCMPlant(preset="hard", seed=42)
    plant.run(100)
    snap = plant.snapshot()
    iv = [Intervention(target="temp_sp", kind="setpoint", value=66.0, start=0, duration=60)]
    t0 = time.perf_counter()
    res = plant.rollout_batch(snap, iv, horizon=60, n_seeds=200)
    elapsed = time.perf_counter() - t0
    assert res.trajectories["temp_core"].shape == (200, 60)
    assert elapsed < 1.0, f"Rollout took {elapsed:.3f}s >= 1.0s"
