"""Unit and integration tests for Batch 2 discovery, ensemble, and evaluation."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from causaltwin.discovery import (
    bh_fdr,
    build_ensemble,
    decoy_false_edge_stability,
    discover_pcmci,
    one_step_r2,
    parcorr_test,
    score_graph,
    stability_calibration,
)
from causaltwin.discovery.ensemble import block_bootstrap_indices
from causaltwin.ingest import TwinFrame, VarMeta, build_frame
from causaltwin.plant import SCMPlant, emit_heterogeneous_logs


def test_parcorr_matches_closed_form_and_drops_nans_per_test() -> None:
    """ParCorr matches 3-var closed-form partial correlation and scipy t-test."""
    rng = np.random.default_rng(7)
    n = 500
    z = rng.normal(size=n)
    x = 0.7 * z + rng.normal(scale=0.5, size=n)
    y = -0.5 * z + 0.4 * x + rng.normal(scale=0.5, size=n)

    r_est, p_est, n_used = parcorr_test(x, y, z)
    assert n_used == n

    rxy = np.corrcoef(x, y)[0, 1]
    rxz = np.corrcoef(x, z)[0, 1]
    ryz = np.corrcoef(y, z)[0, 1]
    r_exact = (rxy - rxz * ryz) / math.sqrt((1.0 - rxz**2) * (1.0 - ryz**2))
    df = n - 1 - 2
    t_exact = r_exact * math.sqrt(df / (1.0 - r_exact**2))
    p_exact = float(2.0 * stats.t.sf(abs(t_exact), df=df))

    assert r_est == pytest.approx(r_exact, abs=1e-10)
    assert p_est == pytest.approx(p_exact, rel=1e-10)

    # Inject NaNs into 20 rows of x and verify per-test NaN drop (only those 20 dropped).
    x_nan = x.copy()
    x_nan[:20] = np.nan
    _, _, n_nan = parcorr_test(x_nan, y, z)
    assert n_nan == n - 20


def test_bh_fdr_matches_naive_reference() -> None:
    """Benjamini-Hochberg implementation matches naive textbook loop."""
    pvals = np.array([0.001, 0.04, 0.02, 0.5, 0.015, 0.031])
    q = 0.05
    got = bh_fdr(pvals, q=q)

    # Naive reference
    m = len(pvals)
    pairs = sorted((float(p), i) for i, p in enumerate(pvals))
    k_max = -1
    for rank, (p, _) in enumerate(pairs, start=1):
        if p <= (rank / m) * q:
            k_max = rank
    expected = np.zeros(m, dtype=bool)
    if k_max > 0:
        for _, idx in pairs[:k_max]:
            expected[idx] = True

    assert np.array_equal(got, expected)


def test_pcmci_synthetic_var_recovers_chain_and_rejects_mediation() -> None:
    """PCMCI recovers x->y(lag 2) and y->z(lag 1), rejecting x->z and y->x."""
    rng = np.random.default_rng(42)
    t_len = 2500
    x = np.zeros(t_len)
    y = np.zeros(t_len)
    z = np.zeros(t_len)
    ex = rng.normal(size=t_len)
    ey = rng.normal(scale=0.6, size=t_len)
    ez = rng.normal(scale=0.6, size=t_len)
    for t in range(2, t_len):
        x[t] = 0.6 * x[t - 1] + ex[t]
        y[t] = 0.4 * y[t - 1] + 0.75 * x[t - 2] + ey[t]
        z[t] = 0.4 * z[t - 1] + 0.75 * y[t - 1] + ez[t]

    cols = ["x", "y", "z"]
    mat = np.column_stack([x, y, z])
    meta = {c: VarMeta(name=c, cadence=1, kind="sensor", min_resolvable_lag=1) for c in cols}
    frame = TwinFrame(
        columns=cols,
        values=mat,
        valid=np.ones_like(mat, dtype=bool),
        age=np.zeros_like(mat, dtype=np.int32),
        meta=meta,
        min_resolvable_lag={c: 1 for c in cols},
        events=pd.DataFrame(columns=["t", "event_type", "payload"]),
        t0=1,
        step=1,
    )
    g = discover_pcmci(frame, max_lag=3, alpha_pc=0.05, q_fdr=0.01, max_cond_dim=3)
    cross_edges = {(e.source, e.target, e.lag) for e in g.edges if e.source != e.target}
    assert ("x", "y", 2) in cross_edges
    assert ("y", "z", 1) in cross_edges
    assert not any(e.source == "x" and e.target == "z" for e in g.edges)
    assert not any(e.source == "y" and e.target == "x" for e in g.edges)


def test_block_bootstrap_contiguity_and_determinism() -> None:
    """Block bootstrap preserves within-block contiguity and is deterministic per seed."""
    n = 1000
    block_len = 120
    pos1, oob1 = block_bootstrap_indices(n, block_len, np.random.default_rng(123))
    pos2, oob2 = block_bootstrap_indices(n, block_len, np.random.default_rng(123))
    assert np.array_equal(pos1, pos2)
    assert np.array_equal(oob1, oob2)
    assert len(pos1) == n
    assert set(pos1.tolist()) | set(oob1.tolist()) == set(range(n))
    assert set(pos1.tolist()) & set(oob1.tolist()) == set()

    # Check within-block contiguity across each 120-element block.
    for start in range(0, n - block_len, block_len):
        blk = pos1[start : start + block_len]
        diffs = (blk[1:] - blk[:-1]) % n
        assert np.all(diffs == 1)


def test_ensemble_determinism_save_load_and_eval(tmp_path: Path) -> None:
    """Same seed produces identical edge tables, JSON round-trip, and valid eval metrics."""
    plant = SCMPlant(preset="medium", seed=42)
    long_df, events_df = emit_heterogeneous_logs(plant, n_steps=2000, seed=7)
    frame = build_frame(long_df, events_df)

    small_grid = [{"alpha_pc": 0.05, "q_fdr": 0.05, "max_lag": 3, "max_cond_dim": 3}]
    ens1 = build_ensemble(frame, n_members=4, seed=55, config_grid=small_grid)
    ens2 = build_ensemble(frame, n_members=4, seed=55, config_grid=small_grid)

    pd.testing.assert_frame_equal(ens1.edge_table(), ens2.edge_table())
    assert ens1.mean_pairwise_jaccard() == pytest.approx(ens2.mean_pairwise_jaccard())
    assert decoy_false_edge_stability(ens1) <= 0.5

    save_path = tmp_path / "ensemble.json"
    ens1.save(save_path)
    loaded = ens1.load(save_path)
    pd.testing.assert_frame_equal(ens1.edge_table(), loaded.edge_table())

    cons = ens1.consensus_graph(threshold=0.5, frame=frame)
    scores = score_graph(cons, plant.true_graph())
    assert 0.0 <= scores["precision"] <= 1.0
    assert 0.0 <= scores["recall"] <= 1.0
    cal = stability_calibration(ens1, plant.true_graph())
    assert len(cal) == 5
    r2_member = one_step_r2(ens1.members[0].graph, frame)
    r2_cons = one_step_r2(cons, frame)
    assert r2_member["temp_core"] > 0.7
    assert r2_cons["temp_core"] > 0.7
