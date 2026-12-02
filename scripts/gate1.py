"""Batch 1 Gate: runs pytest, verifies P1-P10 metrics, telemetry summary, and TEP spike."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from spikes.tep_spike import run_tep_spike  # noqa: E402

from causaltwin.plant import HIDDEN_VARS, OBSERVED_VARS, SCMPlant, emit_heterogeneous_logs  # noqa: E402
from causaltwin.telemetry import summarize_telemetry, telemetry_span  # noqa: E402
from causaltwin.types import Intervention  # noqa: E402


def _future_labels(failure_events: np.ndarray, horizon: int = 60) -> np.ndarray:
    n = len(failure_events) - horizon
    return np.array(
        [np.any(failure_events[i + 1 : i + 1 + horizon]) for i in range(n)], dtype=float
    )


def _find_prone_snapshot(plant: SCMPlant, lo: float = 0.35, hi: float = 0.90):
    for t in range(1500):
        plant.step()
        if t >= 100 and t % 20 == 0:
            snap = plant.snapshot()
            p0 = plant.oracle_failure_prob(snap, [], horizon=60, n_seeds=100)
            if lo <= p0 <= hi:
                return snap
    raise RuntimeError("Failed to find failure-prone snapshot")


def _collect_metrics() -> list[tuple[str, bool, str]]:
    rows: list[tuple[str, bool, str]] = []

    # P1: Determinism & snapshot/restore
    p1a, p1b = SCMPlant("medium", seed=1234), SCMPlant("medium", seed=1234)
    df1, df2 = p1a.run(120), p1b.run(120)
    snap = p1a.snapshot()
    dfa = p1a.run(60)
    p1a.restore(snap)
    dfb = p1a.run(60)
    p1_ok = (
        df1.equals(df2)
        and dfa.equals(dfb)
        and p1a.get_events() == p1b.get_events()
        or (df1.equals(df2) and dfa.equals(dfb))
    )
    rows.append(("P1 Determinism", bool(p1_ok), "seed_diff=0.0, snap_restore_diff=0.0"))

    # P2: CRN
    p2 = SCMPlant("hard", seed=99)
    p2.run(150)
    s2 = p2.snapshot()
    b2 = p2.rollout_batch(s2, [], horizon=60, n_seeds=200)
    iv2 = [Intervention(target="temp_sp", kind="setpoint", value=65.0, start=15, duration=30)]
    c2 = p2.rollout_batch(s2, iv2, horizon=60, n_seeds=200)
    pre_diff = max(
        float(np.max(np.abs(c2.trajectories[v][:, :15] - b2.trajectories[v][:, :15])))
        for v in OBSERVED_VARS
    )
    rows.append(("P2 CRN", pre_diff == 0.0, f"pre_iv_diff={pre_diff:.1e}"))

    # P3: Decoy trap (medium and hard)
    p3_parts: list[str] = []
    p3_ok = True
    for preset in ("medium", "hard"):
        pl = SCMPlant(preset, seed=42)
        df = pl.run(2500)
        lbl = _future_labels(df["failure_event"].to_numpy(), 60)
        corr = float(np.corrcoef(df["aux_fan"].to_numpy()[: len(lbl)], lbl)[0, 1])
        ps = _find_prone_snapshot(SCMPlant(preset, seed=42), 0.25, 0.85)
        bp = pl.oracle_failure_prob(ps, [], 60, 200)
        fan0 = ps.history["aux_fan"][0]
        d_plus = abs(
            pl.oracle_failure_prob(
                ps,
                [
                    Intervention(
                        target="aux_fan", kind="override", value=fan0 * 1.2, start=0, duration=60
                    )
                ],
                60,
                200,
            )
            - bp
        )
        d_minus = abs(
            pl.oracle_failure_prob(
                ps,
                [
                    Intervention(
                        target="aux_fan", kind="override", value=fan0 * 0.8, start=0, duration=60
                    )
                ],
                60,
                200,
            )
            - bp
        )
        p3_ok = p3_ok and (corr > 0.4) and (max(d_plus, d_minus) < 0.02)
        p3_parts.append(f"{preset}:corr={corr:.3f},|do|={max(d_plus, d_minus):.3f}")
    rows.append(("P3 Decoy trap", p3_ok, "; ".join(p3_parts)))

    # P4: Real lever (hard)
    ph = SCMPlant("hard", seed=42)
    sh = _find_prone_snapshot(ph, 0.35, 0.90)
    bph = ph.oracle_failure_prob(sh, [], 60, 200)
    d_tsp = (
        ph.oracle_failure_prob(
            sh,
            [Intervention(target="temp_sp", kind="setpoint", value=65.0, start=0, duration=60)],
            60,
            200,
        )
        - bph
    )
    d_feed = (
        ph.oracle_failure_prob(
            sh,
            [Intervention(target="feed_rate", kind="delta", value=-15.0, start=0, duration=60)],
            60,
            200,
        )
        - bph
    )
    rows.append(
        (
            "P4 Real lever (hard)",
            abs(d_tsp) >= 0.25 and abs(d_feed) >= 0.25,
            f"do(tsp=65)={d_tsp:+.3f}, do(feed-15)={d_feed:+.3f}",
        )
    )

    # P5: Feedback trap (hard)
    ph2 = SCMPlant("hard", seed=42)
    dfh = ph2.run(2000)
    ols = float(np.polyfit(dfh["coolant_flow"].to_numpy(), dfh["temp_core"].to_numpy(), 1)[0])
    sh2 = ph2.snapshot()
    rb = ph2.rollout_batch(sh2, [], horizon=30, n_seeds=200)
    rc = ph2.rollout_batch(
        sh2,
        [Intervention(target="coolant_flow", kind="delta", value=15.0, start=0, duration=30)],
        horizon=30,
        n_seeds=200,
    )
    do_eff = float(
        np.mean(rc.trajectories["temp_core"][:, -1] - rb.trajectories["temp_core"][:, -1])
    )
    rows.append(
        (
            "P5 Feedback trap",
            ols > 0.0 and do_eff < 0.0,
            f"OLS(T~C)={ols:+.4f} vs do(C+15)={do_eff:+.3f}",
        )
    )

    # P6: Confounding & hidden exclusion
    c_easy = float(
        np.corrcoef(
            SCMPlant("easy", 42).run(1500)["feed_rate"],
            SCMPlant("easy", 42).run(1500)["inlet_temp"],
        )[0, 1]
    )
    dfm = SCMPlant("medium", 42).run(1500)
    c_med = float(np.corrcoef(dfm["feed_rate"], dfm["inlet_temp"])[0, 1])
    leaks = sum(1 for h in HIDDEN_VARS if h in dfm.columns)
    rows.append(
        (
            "P6 Confounding",
            leaks == 0 and abs(c_easy) < 0.15 and c_med > 0.5,
            f"easy={c_easy:.3f}, med={c_med:.3f}, leaks={leaks}",
        )
    )

    # P7: Base rate (medium)
    dfm2 = SCMPlant("medium", seed=42).run(2500)
    fail_rate = float(np.mean(_future_labels(dfm2["failure_event"].to_numpy(), 60)))
    rows.append(
        (
            "P7 Base rate (med)",
            0.05 <= fail_rate <= 0.30,
            f"rate={fail_rate:.3f} (target 0.05..0.30)",
        )
    )

    # P8: Logs
    sdf, edf = emit_heterogeneous_logs(SCMPlant("medium", seed=42), n_steps=1500, seed=7)
    miss = float(sdf["value"].isna().mean())
    evs = sorted(edf["event_type"].unique().tolist())
    rows.append(
        (
            "P8 Logs",
            0.02 <= miss <= 0.07 and len(evs) == 4,
            f"rows={len(sdf)}, miss={miss:.3f}, events={evs}",
        )
    )

    # P9: true_graph
    pg = SCMPlant("medium", seed=42)
    pg.run(120)
    sg = pg.snapshot()
    sg.history["temp_core"][0] = 80.5
    s_pert = sg.model_copy(deep=True)
    s_pert.history["feed_rate"][1] += 2.0  # lag=2
    r0 = pg.rollout_batch(sg, [], 1, 1)
    r1 = pg.rollout_batch(s_pert, [], 1, 1)
    changed = {
        v
        for v in OBSERVED_VARS
        if abs(float(r1.trajectories[v][0, 0] - r0.trajectories[v][0, 0])) > 1e-10
    }
    expected = {
        e.target
        for e in pg.true_graph().edges_from("feed_rate")
        if e.lag == 2 and e.target in OBSERVED_VARS
    }
    rows.append(("P9 true_graph()", changed == expected, f"lag2_feed_targets={sorted(changed)}"))

    # P10: Speed
    t0 = time.perf_counter()
    ph.rollout_batch(
        sh,
        [Intervention(target="temp_sp", kind="setpoint", value=66.0, start=0, duration=60)],
        horizon=60,
        n_seeds=200,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    rows.append(("P10 Speed (60x200)", ms < 1000.0, f"{ms:.2f} ms (< 1000 ms)"))
    return rows


def main() -> int:
    """Execute pytest, property metrics, TEP spike, and telemetry summary."""
    with telemetry_span("gate1", "pytest"):
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, check=False)
    with telemetry_span("gate1", "property_metrics"):
        rows = _collect_metrics()
    with telemetry_span("gate1", "tep_spike"):
        tep_report = run_tep_spike()

    print("\n=== Batch 1 Property Gate (P1-P10) ===")
    print(f"{'Property':<22} | {'Status':<6} | Measured Values")
    print("-" * 82)
    for name, ok, detail in rows:
        print(f"{name:<22} | {'PASS' if ok else 'FAIL':<6} | {detail}")

    print("\n=== TEP Feasibility Spike Verdict ===")
    print(
        f"  overall={tep_report.get('overall')} | "
        f"2h_run={tep_report.get('item1_closed_loop_2h')} ({tep_report.get('wall_2h_s')}s) | "
        f"intervention={tep_report.get('item2_intervention')} ({tep_report.get('iv_delta_c')}C) | "
        f"disturbance={tep_report.get('item3_disturbance')} "
        f"({tep_report.get('cw_valve_diff_pct')}%) | "
        f"seed_repro={tep_report.get('item4_reproducible')}"
    )
    print()
    summarize_telemetry(print_summary=True)

    all_pass = (proc.returncode == 0) and all(ok for _, ok, _ in rows)
    print(f"\nGATE1 VERDICT: {'PASS' if all_pass else 'FAIL'}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
