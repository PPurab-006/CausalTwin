"""Batch 3 Gate: --quick (hard gates H1-H7) and --full (hard + perturbed + tau sweep)."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causaltwin.discovery import build_ensemble  # noqa: E402
from causaltwin.ingest import build_frame  # noqa: E402
from causaltwin.ingest.grid import TwinFrame  # noqa: E402
from causaltwin.plant import SCMPlant  # noqa: E402
from causaltwin.plant.logs import logs_from_run  # noqa: E402
from causaltwin.plant.variants import perturbed  # noqa: E402
from causaltwin.telemetry import summarize_telemetry, telemetry_span  # noqa: E402
from causaltwin.twin import (  # noqa: E402
    CorrelationBot,
    PolicyConfig,
    RobustTwin,
    SingleGraphBot,
    evaluate_candidates,
    fit_risk_head,
)
from causaltwin.types import PresetName  # noqa: E402


def _slice_frame(f_all: TwinFrame, edf_all: pd.DataFrame, t_cur: int) -> TwinFrame:
    n_cur = int(t_cur - f_all.t0 + 1)
    return f_all.model_copy(update={
        "values": f_all.values[:n_cur], "valid": f_all.valid[:n_cur],
        "age": f_all.age[:n_cur], "events": edf_all[edf_all["t"] <= t_cur],
    })


def _policy_from_table(table: Any, cfg: PolicyConfig) -> tuple[str, Any, list[str]]:
    """Exact RobustTwin selection logic on a precomputed EffectTable for tau sweeps."""
    if table.baseline_risk_mean < cfg.r_low:
        return "NO_ACTION_NEEDED", None, table.unidentified_knobs
    feas = [
        c for c in table.candidates if c.identifiable and c.supported and c.agreement >= cfg.tau
    ]
    if feas:
        feas.sort(
            key=lambda c: (c.cost, -c.agreement, c.risk_mean if c.risk_mean is not None else 1.0)
        )
        return "RECOMMEND", feas[0].intervention, table.unidentified_knobs
    if table.unidentified_knobs:
        return "REFUSE_UNIDENTIFIED", None, table.unidentified_knobs
    ident_c = [c for c in table.candidates if c.identifiable and c.supported]
    best_a = max((c.agreement for c in ident_c), default=0.0)
    return ("REFUSE_DISAGREE" if best_a >= 0.30 else "REFUSE_NO_SAFE_ACTION"), None, []


def _prepare_scenario(
    preset: PresetName,
    seed: int,
    n_train: int = 10000,
    n_snaps: int = 10,
    n_members: int = 30,
    use_perturbed: bool = False,
) -> dict[str, Any]:
    plant = (
        perturbed(preset=preset, seed=1001, scale=0.2, plant_seed=seed)
        if use_perturbed
        else SCMPlant(preset=preset, seed=seed)
    )
    df_tr = plant.run(n_train)
    ldf_tr, edf_tr = logs_from_run(df_tr, plant.get_events(), seed=seed)
    frame_tr = build_frame(ldf_tr, edf_tr)
    rh = fit_risk_head(frame_tr)
    ens = build_ensemble(frame_tr, n_members=n_members, seed=seed)

    snaps: list[tuple[int, Any, float]] = []
    rows_st: list[dict[str, Any]] = []
    for k in range(4000):
        obs = plant.step()
        rows_st.append({"t": plant._t, **obs})
        if k % 20 == 0 and (not snaps or plant._t - snaps[-1][0] >= 50):
            s = plant.snapshot()
            bp = plant.oracle_failure_prob(s, [], horizon=60, n_seeds=200)
            if bp >= 0.30:
                snaps.append((plant._t, s, bp))
                if len(snaps) >= n_snaps:
                    break
    df_all = pd.concat([df_tr, pd.DataFrame(rows_st)], ignore_index=True)
    ldf_all, edf_all = logs_from_run(df_all, plant.get_events(), seed=seed)
    f_all = build_frame(ldf_all, edf_all)
    return {
        "plant": plant, "frame_tr": frame_tr, "rh": rh, "ens": ens,
        "snaps": snaps, "f_all": f_all, "edf_all": edf_all,
    }


def _score_bot(bot: Any, sc: dict[str, Any]) -> dict[str, Any]:
    plant, snaps, f_all, edf_all = sc["plant"], sc["snaps"], sc["f_all"], sc["edf_all"]
    drops, harms, fans, dts = [], [], [], []
    statuses: dict[str, int] = {}
    ref_temp_sp, rec_temp_sp = 0, 0
    for t_cur, snap, bp in snaps:
        f_sl = _slice_frame(f_all, edf_all, t_cur)
        t0 = time.perf_counter()
        dec = bot.decide(f_sl)
        dts.append(time.perf_counter() - t0)
        statuses[dec.status] = statuses.get(dec.status, 0) + 1
        if dec.status == "REFUSE_UNIDENTIFIED" and "temp_sp" in dec.unidentified_knobs:
            ref_temp_sp += 1
        if dec.action is not None:
            if dec.action.target == "temp_sp":
                rec_temp_sp += 1
            cf_p = plant.oracle_failure_prob(snap, [dec.action], horizon=60, n_seeds=200)
            drops.append(bp - cf_p)
            harms.append(cf_p >= bp + 0.02)
            fans.append(dec.action.target == "aux_fan")
    return {
        "n_snaps": len(snaps), "acted": len(drops),
        "mean_drop": float(np.mean(drops)) if drops else 0.0,
        "harm": float(np.mean(harms)) if harms else 0.0,
        "fan": float(np.mean(fans)) if fans else 0.0,
        "dt_mean": float(np.mean(dts)) if dts else 0.0,
        "dt_max": float(np.max(dts)) if dts else 0.0,
        "statuses": statuses, "ref_temp_sp": ref_temp_sp, "rec_temp_sp": rec_temp_sp,
        "drops": drops, "harms": harms, "fans": fans,
    }


def _run_quick() -> int:
    t_start = time.perf_counter()
    with telemetry_span("gate3", "quick_h1_regression"):
        g1 = subprocess.run([sys.executable, str(ROOT / "scripts" / "gate1.py")], cwd=ROOT)
        g2 = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "gate2.py"), "--quick"], cwd=ROOT
        )
    with telemetry_span("gate3", "quick_h3_pytest"):
        gp = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT)

    per_seed: list[dict[str, Any]] = []
    for seed in (42, 7):
        sc = _prepare_scenario("medium", seed=seed, n_train=10000, n_snaps=10, n_members=30)
        specs = sc["plant"].knob_specs()
        rt = RobustTwin(sc["ens"], sc["rh"], specs)
        sb = SingleGraphBot(sc["ens"], sc["frame_tr"], sc["rh"], specs)
        cb = CorrelationBot(sc["frame_tr"], sc["rh"], specs)
        per_seed.append({
            "seed": seed, "auc": sc["rh"].test_auc, "brier": sc["rh"].test_brier,
            "rt": _score_bot(rt, sc), "sb": _score_bot(sb, sc), "cb": _score_bot(cb, sc),
        })

    rt_drops = [d for s in per_seed for d in s["rt"]["drops"]]
    rt_harms = [h for s in per_seed for h in s["rt"]["harms"]]
    rt_fans = [f for s in per_seed for f in s["rt"]["fans"]]
    cb_drops = [d for s in per_seed for d in s["cb"]["drops"]]
    cb_fans = [f for s in per_seed for f in s["cb"]["fans"]]
    min_auc, max_brier = min(s["auc"] for s in per_seed), max(s["brier"] for s in per_seed)
    total_acted = len(rt_drops)
    rt_mean_drop = float(np.mean(rt_drops)) if rt_drops else 0.0
    rt_harm = float(np.mean(rt_harms)) if rt_harms else 1.0
    rt_fan = float(np.mean(rt_fans)) if rt_fans else 1.0
    cb_mean_drop = float(np.mean(cb_drops)) if cb_drops else 0.0
    cb_fan = float(np.mean(cb_fans)) if cb_fans else 0.0
    max_dt = max(s["rt"]["dt_max"] for s in per_seed)
    mean_dt = float(np.mean([s["rt"]["dt_mean"] for s in per_seed]))
    rec_sp = sum(s["rt"]["rec_temp_sp"] for s in per_seed)
    ref_sp = sum(s["rt"]["ref_temp_sp"] for s in per_seed)
    ref_tot = sum(s["rt"]["statuses"].get("REFUSE_UNIDENTIFIED", 0) for s in per_seed)
    h1_ok = g1.returncode == 0 and g2.returncode == 0
    h2_ok = min_auc >= 0.80 and max_brier <= 0.12
    h4_ok = cb_fan >= 0.70 and cb_mean_drop <= 0.05
    h5_ok = (
        total_acted >= 4 and rt_mean_drop >= 0.20 and rt_harm <= 0.05
        and rt_fan <= 0.05 and rt_mean_drop > cb_mean_drop
    )
    h6_ok = rec_sp == 0 and ref_sp == ref_tot
    gates = [
        ("H1 gate1 & gate2 regression", h1_ok, f"g1={g1.returncode}, g2={g2.returncode}"),
        ("H2 RiskHead AUC>=0.80 & Brier<=0.12", h2_ok, f"auc={min_auc:.3f}, brier={max_brier:.4f}"),
        ("H3 Twin & suite unit tests", gp.returncode == 0, f"pytest_exit={gp.returncode}"),
        ("H4 CorrelationBot decoy trap", h4_ok, f"fan={cb_fan:.3f}, drop={cb_mean_drop:.3f}"),
        ("H5 RobustTwin acted>=4 & drop>=0.20 & safety", h5_ok,
         f"acted={total_acted}/20, drop={rt_mean_drop:.3f}, harm={rt_harm:.3f}, fan={rt_fan:.3f}"),
        ("H6 Unidentified temp_sp flagged & never acted", h6_ok,
         f"rec_sp={rec_sp}, ref_sp={ref_sp}/{ref_tot}"),
        ("H7 30-member decide() <= 5.0s", max_dt <= 5.0,
         f"dt_mean={mean_dt:.2f}s, dt_max={max_dt:.2f}s"),
    ]

    print("\n=== Batch 3 Quick Gate (medium, T=10000, seeds 42 & 7, 30 members) ===")
    for s in per_seed:
        for bname in ("rt", "sb", "cb"):
            m = s[bname]
            print(
                f"  seed={s['seed']} {bname.upper():<2}: acted={m['acted']:>2}/{m['n_snaps']} "
                f"drop={m['mean_drop']:.3f} harm={m['harm']:.3f} fan={m['fan']:.3f} "
                f"dt={m['dt_mean']:.2f}s/{m['dt_max']:.2f}s statuses={m['statuses']}"
            )
    print("\nGate                                          | Status | Measured")
    print("-" * 92)
    for name, ok, detail in gates:
        print(f"{name:<45} | {'PASS' if ok else 'FAIL':<6} | {detail}")
    print(f"\nElapsed: {time.perf_counter() - t_start:.1f}s")
    summarize_telemetry(print_summary=True)
    all_ok = all(ok for _, ok, _ in gates)
    print(f"\nGATE3 QUICK VERDICT: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


def _run_full() -> int:
    lines: list[str] = ["=== Batch 3 Full Evaluation Report ==="]
    specs_list: list[tuple[str, PresetName, int, bool]] = [
        ("medium_nom", "medium", 42, False),
        ("medium_nom", "medium", 7, False),
        ("hard_nom", "hard", 42, False),
        ("hard_nom", "hard", 7, False),
        ("medium_pert", "medium", 42, True),
    ]
    tau_grid = (0.50, 0.60, 0.70, 0.80, 0.90)
    tau_records: list[dict[str, Any]] = []

    for label, preset, seed, is_pert in specs_list:
        sc = _prepare_scenario(preset, seed=seed, use_perturbed=is_pert)
        specs = sc["plant"].knob_specs()
        rh = sc["rh"]
        hdr = f"\n--- {label} (seed={seed}) RH auc={rh.test_auc:.4f} brier={rh.test_brier:.5f} ---"
        lines.append(hdr)
        for bname, bot in [
            ("RobustTwin", RobustTwin(sc["ens"], sc["rh"], specs)),
            ("SingleGraphBot", SingleGraphBot(sc["ens"], sc["frame_tr"], sc["rh"], specs)),
            ("CorrelationBot", CorrelationBot(sc["frame_tr"], sc["rh"], specs)),
        ]:
            m = _score_bot(bot, sc)
            line = (
                f"  {bname:<14}: acted={m['acted']:>2}/{m['n_snaps']} drop={m['mean_drop']:.3f} "
                f"harm={m['harm']:.3f} fan={m['fan']:.3f} dt={m['dt_mean']:.2f}s "
                f"ref_sp={m['ref_temp_sp']} statuses={m['statuses']}"
            )
            lines.append(line)
            print(line, flush=True)

        if not is_pert:
            tables = [
                (bp, snap, evaluate_candidates(
                    sc["ens"], sc["rh"], _slice_frame(sc["f_all"], sc["edf_all"], tc), specs
                ))
                for tc, snap, bp in sc["snaps"]
            ]
            for tau in tau_grid:
                cfg = PolicyConfig(tau=tau)
                acted, drop_s, harm_s, unid_sp = 0, 0.0, 0.0, 0
                for bp, snap, tab in tables:
                    st, iv, uk = _policy_from_table(tab, cfg)
                    if st == "REFUSE_UNIDENTIFIED" and "temp_sp" in uk:
                        unid_sp += 1
                    if iv is not None:
                        acted += 1
                        cf_p = sc["plant"].oracle_failure_prob(snap, [iv], horizon=60, n_seeds=200)
                        drop_s += bp - cf_p
                        harm_s += float(cf_p >= bp + 0.02)
                tau_records.append({
                    "preset": preset, "tau": tau, "acted": acted, "n": len(tables),
                    "drop_s": drop_s, "harm_s": harm_s, "ref_unid_sp": unid_sp,
                })

    tau_df = pd.DataFrame(tau_records).groupby(["preset", "tau"], as_index=False).sum()
    denom = tau_df["acted"].clip(lower=1)
    tau_df["drop"] = (tau_df["drop_s"] / denom).where(tau_df["acted"] > 0, 0.0)
    tau_df["harm"] = (tau_df["harm_s"] / denom).where(tau_df["acted"] > 0, 0.0)
    tau_df = tau_df[["preset", "tau", "acted", "n", "drop", "harm", "ref_unid_sp"]]
    lines.append("\n=== Tau Sweep Summary (medium & hard) ===")
    lines.append(tau_df.to_string(index=False))

    out_path = ROOT / "reports" / "gate3_full.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved full report to {out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="CausalTwin Batch 3 Gate")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true", help="Run Batch 3 quick gate (H1-H7)")
    mode.add_argument("--full", action="store_true", help="Run full Batch 3 evaluation report")
    args = parser.parse_args()
    return _run_quick() if args.quick else _run_full()


if __name__ == "__main__":
    raise SystemExit(main())
