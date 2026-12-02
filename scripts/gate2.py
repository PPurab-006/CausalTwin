"""Batch 2 Gate: --quick (pass/fail gate G1-G6) and --full (evaluation report)."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causaltwin.discovery import (  # noqa: E402
    build_ensemble,
    decoy_false_edge_stability,
    discover_pcmci,
    one_step_r2,
    score_graph,
    stability_calibration,
)
from causaltwin.ingest import build_frame  # noqa: E402
from causaltwin.plant import OBSERVED_VARS, SCMPlant, emit_heterogeneous_logs  # noqa: E402
from causaltwin.telemetry import summarize_telemetry, telemetry_span  # noqa: E402


def _eval_seed(preset: str, seed: int, n_steps: int, n_members: int) -> dict[str, object]:
    """Run log emission, ingestion, ensemble discovery, and scoring for one seed."""
    plant = SCMPlant(preset=preset, seed=seed)  # type: ignore[arg-type]
    sdf, edf = emit_heterogeneous_logs(plant, n_steps=n_steps, seed=seed)
    frame = build_frame(sdf, edf, step=1)
    t0 = time.perf_counter()
    ens = build_ensemble(frame, n_members=n_members, seed=seed)
    ens_s = time.perf_counter() - t0
    cons = ens.consensus_graph(threshold=0.5, frame=frame)
    sc = score_graph(cons, plant.true_graph())
    decoy = decoy_false_edge_stability(ens)
    feed_stab, _ = ens.lag_agnostic_stability("feed_rate", "temp_core")
    cool_stab, _ = ens.lag_agnostic_stability("coolant_flow", "temp_core")
    r2_vals = one_step_r2(cons, frame)
    cal = stability_calibration(ens, plant.true_graph())
    return {
        "preset": preset,
        "T": n_steps,
        "seed": seed,
        "ens_s": ens_s,
        "decoy": decoy,
        "feed_temp": feed_stab,
        "cool_temp": cool_stab,
        "precision": float(sc["precision"]),
        "recall": float(sc["recall"]),
        "f1": float(sc["f1"]),
        "sign_acc": float(sc["sign_accuracy"]),
        "exact_f1": float(sc["exact_f1"]),
        "low_res_f1": float(sc["low_resolution"]["lag_agnostic"]["f1"]),
        "jacc": ens.mean_pairwise_jaccard(),
        "r2_temp_core": r2_vals.get("temp_core", 0.0),
        "r2_mean": float(np.mean([v for k, v in r2_vals.items() if k != "temp_sp"])),
        "cal": cal,
        "ens": ens,
        "frame": frame,
    }


def _run_quick() -> int:
    """Execute HARD gates G1-G6 and print gate2 --quick verdict."""
    t_start = time.perf_counter()
    with telemetry_span("gate2", "quick_g1_gate1"):
        g1 = subprocess.run([sys.executable, str(ROOT / "scripts" / "gate1.py")], cwd=ROOT)
    with telemetry_span("gate2", "quick_g2_pytest"):
        g2 = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT)

    # G6: single 12-variable graph at T=10000, L=4 < 5s
    p_bench = SCMPlant(preset="medium", seed=42)
    sdf_b, edf_b = emit_heterogeneous_logs(p_bench, n_steps=10000, seed=42)
    frame_b = build_frame(sdf_b, edf_b, step=1)
    vars_12 = [c for c in frame_b.columns if frame_b.meta[c].kind in ("knob", "sensor")] + [
        "maint_recent"
    ]
    t_s = time.perf_counter()
    discover_pcmci(frame_b, max_lag=4, alpha_pc=0.05, q_fdr=0.05, max_cond_dim=3, variables=vars_12)
    single_12_s = time.perf_counter() - t_s

    # Determinism check (same seed gives identical edge table)
    det_grid = [{"alpha_pc": 0.05, "q_fdr": 0.05, "max_lag": 3, "max_cond_dim": 2}]
    e_a = build_ensemble(frame_b, n_members=3, seed=77, config_grid=det_grid)
    e_b = build_ensemble(frame_b, n_members=3, seed=77, config_grid=det_grid)
    det_ok = e_a.edge_table().equals(e_b.edge_table())

    seeds = (42, 7)
    results = [_eval_seed("medium", s, n_steps=10000, n_members=20) for s in seeds]
    avg_decoy = float(np.mean([float(r["decoy"]) for r in results]))
    avg_feed = float(np.mean([float(r["feed_temp"]) for r in results]))
    avg_cool = float(np.mean([float(r["cool_temp"]) for r in results]))
    avg_prec = float(np.mean([float(r["precision"]) for r in results]))
    avg_rec = float(np.mean([float(r["recall"]) for r in results]))
    total_s = time.perf_counter() - t_start

    gates = [
        ("G1 gate1 regression", g1.returncode == 0, f"exit={g1.returncode}"),
        ("G2 B2 unit tests", g2.returncode == 0, f"exit={g2.returncode}"),
        ("G3 Decoy stability <= 0.30", avg_decoy <= 0.30, f"avg={avg_decoy:.3f}"),
        (
            "G4 Key edge stabilities >= 0.60",
            avg_feed >= 0.60 and avg_cool >= 0.60,
            f"feed->temp={avg_feed:.3f}, cool->temp={avg_cool:.3f}",
        ),
        (
            "G5 Precision/Recall >= 0.60",
            avg_prec >= 0.60 and avg_rec >= 0.60,
            f"P={avg_prec:.3f}, R={avg_rec:.3f}",
        ),
        (
            "G6 Speed & Determinism",
            single_12_s < 5.0 and total_s < 300.0 and det_ok,
            f"12var_1graph={single_12_s:.3f}s (<5s), total={total_s:.1f}s (<300s), det={det_ok}",
        ),
    ]

    print("\n=== Batch 2 Quick Gate (medium, T=10000, 2 seeds, 20 members) ===")
    for r in results:
        print(
            f"  seed={r['seed']}: ens={r['ens_s']:.1f}s decoy={r['decoy']:.2f} "
            f"feed->temp={r['feed_temp']:.2f} cool->temp={r['cool_temp']:.2f} "
            f"P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} "
            f"sign={r['sign_acc']:.3f} jaccard={r['jacc']:.3f}"
        )
    print("\nGate                           | Status | Measured")
    print("-" * 78)
    for name, ok, detail in gates:
        print(f"{name:<30} | {'PASS' if ok else 'FAIL':<6} | {detail}")
    print()
    summarize_telemetry(print_summary=True)
    all_ok = all(ok for _, ok, _ in gates)
    print(f"\nGATE2 QUICK VERDICT: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


def _overlap_table_lines() -> list[str]:
    """Compute Task 0 knob overlap table for medium & hard at T=20000."""
    lines = ["=== Task 0 Knob Overlap Table (T=20000) ==="]
    for preset in ("medium", "hard"):
        p = SCMPlant(preset=preset, seed=42)  # type: ignore[arg-type]
        df = p.run(20000)
        cols = list(OBSERVED_VARS)
        x_full = df[cols].to_numpy(dtype=float)
        lags = [x_full[3 - lag : len(df) - lag] for lag in (1, 2, 3)]
        x_lag = np.hstack([np.ones((len(df) - 3, 1))] + lags)
        lines.append(f"Preset: {preset}")
        lines.append(
            f"{'Knob':<14} | {'Marginal Std':<12} | {'Resid Std':<12} | {'Ratio':<8} | Flag"
        )
        for k in ("temp_sp", "feed_rate", "aux_fan", "coolant_flow"):
            y = df[k].to_numpy(dtype=float)[3:]
            m_std = float(np.std(y))
            if m_std < 1e-12:
                lines.append(f"{k:<14} | {m_std:<12.4f} | {0.0:<12.4f} | {0.0:<8.4f} | constant")
                continue
            beta, _, _, _ = np.linalg.lstsq(x_lag, y, rcond=None)
            r_std = float(np.std(y - x_lag @ beta))
            ratio = r_std / m_std
            flag = "low overlap" if ratio < 0.15 else "OK"
            lines.append(f"{k:<14} | {m_std:<12.4f} | {r_std:<12.4f} | {ratio:<8.4f} | {flag}")
    return lines


def _run_full() -> int:
    """Execute --full report matrix (medium & hard, T in {5000, 20000}, 3 seeds, 40 members)."""
    report_lines: list[str] = []
    report_lines.extend(_overlap_table_lines())
    report_lines.append("")
    report_lines.append("=== Gate 2 Full Discovery Matrix (40 members, 3 seeds) ===")
    hdr = (
        f"{'Preset':<6} | {'T':<5} | {'Seed':<4} | {'P':<5} | {'R':<5} | {'F1':<5} | "
        f"{'ExF1':<5} | {'LoF1':<5} | {'Sign':<5} | {'Decoy':<5} | {'FeedT':<5} | "
        f"{'CoolT':<5} | {'Jacc':<5} | {'R2_tc':<5}"
    )
    report_lines.append(hdr)
    report_lines.append("-" * len(hdr))

    cal_frames: list[pd.DataFrame] = []
    for preset in ("medium", "hard"):
        for t_len in (5000, 20000):
            for seed in (42, 7, 101):
                r = _eval_seed(preset, seed, n_steps=t_len, n_members=40)
                line = (
                    f"{preset:<6} | {t_len:<5} | {seed:<4} | {r['precision']:<5.3f} | "
                    f"{r['recall']:<5.3f} | {r['f1']:<5.3f} | {r['exact_f1']:<5.3f} | "
                    f"{r['low_res_f1']:<5.3f} | {r['sign_acc']:<5.3f} | {r['decoy']:<5.2f} | "
                    f"{r['feed_temp']:<5.2f} | {r['cool_temp']:<5.2f} | {r['jacc']:<5.3f} | "
                    f"{r['r2_temp_core']:<5.3f}"
                )
                report_lines.append(line)
                print(line, flush=True)
                cal_df = r["cal"].copy()
                cal_df["preset"] = preset
                cal_df["T"] = t_len
                cal_frames.append(cal_df)

    all_cal = pd.concat(cal_frames, ignore_index=True)
    agg_cal = all_cal.groupby("bin", sort=False).agg(
        count=("count", "sum"), true_count=("true_count", "sum")
    )
    agg_cal["true_fraction"] = agg_cal["true_count"] / agg_cal["count"].clip(lower=1)
    report_lines.append("")
    report_lines.append("=== Aggregate Stability Calibration ===")
    report_lines.append(agg_cal.to_string())

    out_path = ROOT / "reports" / "gate2_full.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(report_lines) + "\n"
    out_path.write_text(text, encoding="utf-8")
    print(f"\nSaved full report to {out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="CausalTwin Batch 2 Gate")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true", help="Run pass/fail Batch 2 quick gate")
    mode.add_argument("--full", action="store_true", help="Run full evaluation report")
    args = parser.parse_args()
    return _run_quick() if args.quick else _run_full()


if __name__ == "__main__":
    raise SystemExit(main())
