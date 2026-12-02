"""Batch 5 Gate: --quick (K1-K7), --full (DEV-1+DEV-2 + sweeps), --sealed (human only)."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from causaltwin.eval import (  # noqa: E402
    PreparedCondition,
    ScenarioEvalResult,
    ScenarioSpec,
    evaluate_condition,
    pool_condition_results,
    prepare_condition,
    prepare_passive_base,
    sweep_v2_sensitivity,
)
from causaltwin.telemetry import telemetry_span  # noqa: E402
from gate5_reports import (  # noqa: E402
    check_k6_temp_sp,
    format_pool_table,
    format_scarcity_table,
    format_sweep_table,
    make_sealed_specs,
    pool_by_preset_condition,
    summarize_explore_reports,
    write_b5_findings_md,
)


def _run_regression_cmds() -> tuple[bool, bool, dict[str, int]]:
    cmds = {
        "gate1": [sys.executable, str(ROOT / "scripts" / "gate1.py")],
        "gate2": [sys.executable, str(ROOT / "scripts" / "gate2.py"), "--quick"],
        "gate3": [sys.executable, str(ROOT / "scripts" / "gate3.py"), "--quick"],
        "pytest": [sys.executable, "-m", "pytest", "-q"],
    }
    codes: dict[str, int] = {}
    for name, cmd in cmds.items():
        t_c = time.perf_counter()
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        codes[name] = res.returncode
        print(f"  [reg] {name}: rc={res.returncode} ({time.perf_counter() - t_c:.1f}s)", flush=True)
        if res.returncode != 0:
            print(f"[REGRESSION FAIL {name}] rc={res.returncode}\n{res.stdout}\n{res.stderr}")
    k1 = codes["gate1"] == 0 and codes["gate2"] == 0 and codes["gate3"] == 0
    k2 = codes["pytest"] == 0
    return k1, k2, codes


def _run_quick() -> int:
    t0 = time.perf_counter()
    with telemetry_span("gate5", "quick"):
        k1_ok, k2_ok, reg_codes = _run_regression_cmds()
        conds: list[PreparedCondition] = []
        results: list[ScenarioEvalResult] = []
        for s in (42, 7):
            spec = ScenarioSpec(
                preset="medium", seed=s, n_train=10000, n_eval=12, n_members=30
            )
            t_s = time.perf_counter()
            base = prepare_passive_base(spec)
            cond_x = prepare_condition(base, "X")
            res_x = evaluate_condition(cond_x)
            print(f"  [quick] seed={s} done ({time.perf_counter() - t_s:.1f}s)", flush=True)
            conds.append(cond_x)
            results.append(res_x)

        pooled = pool_condition_results(results, seed=42)
        k6 = check_k6_temp_sp(conds, n_seeds=200)
        s_v2 = pooled["summaries"]["Twin-v2"]
        s_v1 = pooled["summaries"]["Twin-v1"]
        max_decide = max(s_v2.latency_max_s, s_v1.latency_max_s)
        max_exp = max(
            (r.explore_report.timings_ms.get("total_ms", 0.0) / 1000.0)
            for r in results
            if r.explore_report is not None
        )

        gates = [
            (
                "K1",
                "gate1, gate2 --quick, gate3 --quick pass",
                k1_ok,
                f"rc={ {k: reg_codes[k] for k in ('gate1', 'gate2', 'gate3')} }",
            ),
            (
                "K2",
                "all unit tests pass",
                k2_ok,
                f"pytest rc={reg_codes['pytest']}",
            ),
            (
                "K3",
                "Twin-v2 capture ratio >= 0.50",
                s_v2.capture_ratio >= 0.50,
                f"capture={s_v2.capture_ratio:.3f}",
            ),
            (
                "K4",
                "Twin-v2 harm rate <= 0.10 and aux_fan share <= 0.10",
                s_v2.harm_rate <= 0.10 and s_v2.aux_fan_share <= 0.10,
                f"harm={s_v2.harm_rate:.3f}, aux_fan={s_v2.aux_fan_share:.3f}",
            ),
            (
                "K5",
                "Twin-v2 mean benefit > 0 with 95% CI lo > 0, and > Twin-v1",
                (
                    s_v2.mean_benefit > 0.0
                    and s_v2.benefit_ci_lo > 0.0
                    and s_v2.mean_benefit > s_v1.mean_benefit
                ),
                (
                    f"v2={s_v2.mean_benefit:+.3f} "
                    f"[{s_v2.benefit_ci_lo:+.3f},{s_v2.benefit_ci_hi:+.3f}] "
                    f"vs v1={s_v1.mean_benefit:+.3f}"
                ),
            ),
            (
                "K6",
                "temp_sp ident + sign >=80% and mag (40% or 0.05) >=60%",
                k6["ident_ok"] and k6["sign_frac"] >= 0.80 and k6["mag_frac"] >= 0.60,
                (
                    f"ident={k6['ident_ok']}, sign={k6['sign_ok']}/{k6['n_states']} "
                    f"({k6['sign_frac']:.2f}), mag={k6['mag_ok']}/{k6['n_states']} "
                    f"({k6['mag_frac']:.2f})"
                ),
            ),
            (
                "K7",
                "decide() <= 5s/state (30 members) & exploration <= 90s",
                max_decide <= 5.0 and max_exp <= 90.0,
                f"max_decide={max_decide:.3f}s, max_explore={max_exp:.2f}s",
            ),
        ]

        print("=== GATE 5 --quick (Cond X, DEV-1 medium {42,7}, 12 states/seed, 30 members) ===")
        for line in summarize_explore_reports(results):
            print("EXP:", line)
        for line in format_pool_table("DEV-1 medium Condition X pooled", pooled):
            print(line)
        print("\n--- K1-K7 CHECKLIST ---")
        for gid, gdef, gpass, gval in gates:
            print(f"{gid} [{'PASS' if gpass else 'FAIL'}] ({gdef}): {gval}")
        print(f"Elapsed: {time.perf_counter() - t0:.1f}s")
        return 0 if all(g[2] for g in gates) else 1


def _run_scarcity_sweep(dev1_n_10k: list[ScenarioEvalResult]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    specs_10k = {(r.spec.preset, r.spec.seed): r for r in dev1_n_10k}
    for preset in ("medium", "hard"):
        for n_train in (3000, 6000, 10000):
            res_t: list[ScenarioEvalResult] = []
            for seed in (42, 7):
                if n_train == 10000 and (preset, seed) in specs_10k:
                    res_t.append(specs_10k[(preset, seed)])
                else:
                    sp = ScenarioSpec(
                        preset=preset, seed=seed, n_train=n_train, n_eval=12, n_members=30
                    )
                    base = prepare_passive_base(sp)
                    res_t.append(evaluate_condition(prepare_condition(base, "N")))
            pooled = pool_condition_results(res_t, seed=42)
            for p_name in ("SingleGraphBot", "Twin-v2"):
                s = pooled["summaries"][p_name]
                rows.append(
                    {
                        "preset": preset, "T": n_train, "policy": p_name,
                        "n_states": s.n_states, "acted_frac": s.acted_frac,
                        "mean_benefit": s.mean_benefit, "harm_rate": s.harm_rate,
                    }
                )
    return rows


def _run_full() -> int:
    t0 = time.perf_counter()
    scenario_tuples: list[tuple[str, int, bool, int]] = [
        ("medium", 42, False, 1001),
        ("medium", 7, False, 1001),
        ("medium", 11, False, 1001),
        ("medium", 12, False, 1001),
        ("medium", 13, False, 1001),
        ("hard", 42, False, 1001),
        ("hard", 7, False, 1001),
        ("hard", 21, False, 1001),
        ("hard", 22, False, 1001),
        ("medium", 11, True, 2001),
    ]
    all_results: list[ScenarioEvalResult] = []
    conds_x: list[PreparedCondition] = []
    oracle_x_means: list[float] = []
    dev1_n_10k: list[ScenarioEvalResult] = []

    for preset, seed, pert, p_seed in scenario_tuples:
        sp = ScenarioSpec(
            preset=preset, seed=seed, n_train=10000, n_eval=12, n_members=30,  # type: ignore[arg-type]
            use_perturbed=pert, perturb_seed=p_seed,
        )
        base = prepare_passive_base(sp)
        cn = prepare_condition(base, "N")
        rn = evaluate_condition(cn)
        cx = prepare_condition(base, "X")
        rx = evaluate_condition(cx)
        all_results.extend([rn, rx])
        conds_x.append(cx)
        oracle_x_means.append(rx.summaries["OracleBest"].mean_benefit)
        if not pert and seed in (42, 7):
            dev1_n_10k.append(rn)

    group_tables = pool_by_preset_condition(all_results, seed=42)
    sweep_rows = sweep_v2_sensitivity(conds_x, oracle_means=oracle_x_means, seed=42)
    scarcity_rows = _run_scarcity_sweep(dev1_n_10k)
    explore_logs = summarize_explore_reports([r for r in all_results if r.condition == "X"])

    lines: list[str] = ["=== GATE 5 --full (DEV-1 + DEV-2, Condition N & X) ==="]
    lines.extend(explore_logs)
    lines.append("")
    for title, pooled in group_tables:
        lines.extend(format_pool_table(title, pooled))
        lines.append("")
    lines.extend(format_sweep_table(sweep_rows))
    lines.append("")
    lines.extend(format_scarcity_table(scarcity_rows))
    lines.append(f"\nElapsed: {time.perf_counter() - t0:.1f}s")

    out_txt = "\n".join(lines) + "\n"
    rep_dir = ROOT / "reports"
    rep_dir.mkdir(exist_ok=True)
    (rep_dir / "gate5_full.txt").write_text(out_txt)
    write_b5_findings_md(
        rep_dir / "B5_findings.md", group_tables, sweep_rows, scarcity_rows, explore_logs
    )
    print(out_txt)
    return 0


def _run_sealed() -> int:
    rep_dir = ROOT / "reports"
    allow_file = rep_dir / ".allow_sealed2"
    ran_file = rep_dir / ".sealed2_ran"
    if ran_file.exists():
        print("REFUSED: reports/.sealed2_ran already exists (sealed eval runs at most once).")
        return 1
    if not allow_file.exists():
        print("REFUSED: missing reports/.allow_sealed2 (human authorization file required).")
        return 1
    ran_file.write_text("SEALED-2 evaluation started.\n")

    all_results: list[ScenarioEvalResult] = []
    for preset, seed, pert, p_seed in make_sealed_specs():
        sp = ScenarioSpec(
            preset=preset, seed=seed, n_train=10000, n_eval=12, n_members=30,  # type: ignore[arg-type]
            use_perturbed=pert, perturb_seed=p_seed,
        )
        base = prepare_passive_base(sp)
        for cond in ("N", "X"):
            all_results.append(evaluate_condition(prepare_condition(base, cond)))

    lines = ["=== GATE 5 --sealed (SEALED-2) ==="]
    for cond in ("N", "X"):
        sub = [r for r in all_results if r.condition == cond]
        lines.extend(format_pool_table(f"SEALED-2 POOLED Cond {cond}", pool_condition_results(sub)))
    out_txt = "\n".join(lines) + "\n"
    (rep_dir / "gate5_sealed2.txt").write_text(out_txt)
    ran_file.write_text("SEALED-2 evaluation completed.\n")
    print(out_txt)
    return 0


def main() -> int:
    """CLI entrypoint supporting --quick, --full, and --sealed modes."""
    parser = argparse.ArgumentParser(description="CausalTwin Batch 5 evaluation gate.")
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--quick", action="store_true")
    grp.add_argument("--full", action="store_true")
    grp.add_argument("--sealed", action="store_true")
    args = parser.parse_args()
    if args.quick:
        return _run_quick()
    if args.full:
        return _run_full()
    return _run_sealed()


if __name__ == "__main__":
    raise SystemExit(main())
