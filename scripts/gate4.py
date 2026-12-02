"""Batch 4 Gate: --quick (J1-J8), --full (dev evaluation & sweep), --heldout (sealed)."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from causaltwin.telemetry import summarize_telemetry, telemetry_span  # noqa: E402
from causaltwin.twin import (  # noqa: E402
    CorrelationBot,
    PolicyConfig,
    ProbePlannerConfig,
    RobustTwin,
    SingleGraphBot,
)
from causaltwin.types import PresetName  # noqa: E402
from gate4_eval import (  # noqa: E402
    bootstrap_mean_ci,
    eval_oracle_best,
    eval_probe_then_act,
    eval_static_policy,
    prepare_b4_scenario,
)
from gate4_jchecks import check_j3_temp_sp_counterfactuals, check_j4_aux_fan_decoy  # noqa: E402


def _pool_stats(stats_list: list[dict[str, Any]]) -> dict[str, Any]:
    bens = [b for s in stats_list for b in s["benefits"]]
    mean_b, ci_lo, ci_hi = bootstrap_mean_ci(bens, n_boot=1000, seed=42)
    n_tot = sum(int(s["n_states"]) for s in stats_list)
    acted = sum(int(s["acted"]) for s in stats_list)
    harm_num = sum(float(s["harm"]) * int(s["acted"]) for s in stats_list)
    fan_num = sum(float(s["fan"]) * int(s["acted"]) for s in stats_list)
    return {
        "n_states": n_tot,
        "acted": acted,
        "acted_frac": acted / max(1, n_tot),
        "mean_benefit": mean_b,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "harm": harm_num / max(1, acted) if acted > 0 else 0.0,
        "fan": fan_num / max(1, acted) if acted > 0 else 0.0,
        "dt_max": max((float(s["dt_max"]) for s in stats_list), default=0.0),
    }


def _run_quick() -> int:
    t0 = time.perf_counter()
    with telemetry_span("gate4", "quick_j1_regression"):
        g1 = subprocess.run([sys.executable, str(ROOT / "scripts" / "gate1.py")], cwd=ROOT)
        g2 = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "gate2.py"), "--quick"], cwd=ROOT
        )
        g3 = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "gate3.py"), "--quick"], cwd=ROOT
        )
        gp = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT)

    j4 = check_j4_aux_fan_decoy(seed=42, n_members=12)
    scenarios = [
        prepare_b4_scenario("medium", s, n_train=10000, n_snaps=12, n_members=12)
        for s in (42, 7)
    ]
    j3 = check_j3_temp_sp_counterfactuals(scenarios)

    rt_l, pa_l, cb_l, sb_l = [], [], [], []
    for sc in scenarios:
        specs, s_id = sc["plant"].knob_specs(), int(sc["seed"])
        rt_bot = RobustTwin(sc["ens"], sc["rh"], specs, PolicyConfig(seed=s_id))
        cb_bot = CorrelationBot(sc["frame_tr"], sc["rh"], specs)
        sb_bot = SingleGraphBot(sc["ens"], sc["frame_tr"], sc["rh"], specs)
        rt_l.append(eval_static_policy(rt_bot, sc))
        cb_l.append(eval_static_policy(cb_bot, sc))
        sb_l.append(eval_static_policy(sb_bot, sc))
        pa_s, _ = eval_probe_then_act(sc)
        pa_l.append(pa_s)

    rt_p, pa_p = _pool_stats(rt_l), _pool_stats(pa_l)
    cb_p, sb_p = _pool_stats(cb_l), _pool_stats(sb_l)
    max_upd = max([j4["dt_update"]] + [float(s["update_dt_max"]) for s in pa_l])
    max_ep = pa_p["dt_max"]

    j1_ok = g1.returncode == 0 and g2.returncode == 0 and g3.returncode == 0 and gp.returncode == 0
    j3_ok = (
        j3["n_probed"] > 0
        and j3["ident_ok"] == j3["n_probed"]
        and (j3["mag_ok"] / max(1, j3["n_probed"])) >= 0.80
    )
    j4_ok = j4["pre_fan_edge"] >= 0.40 and j4["post_fan_edge"] <= 0.15 and j4["max_abs_eff"] <= 0.03
    j5_ok = (
        pa_p["acted_frac"] >= rt_p["acted_frac"] + 0.15
        and pa_p["harm"] <= 0.10
        and pa_p["fan"] <= 0.10
        and pa_p["mean_benefit"] > rt_p["mean_benefit"] > 0.0
    )
    j6_ok = (
        cb_p["fan"] >= 0.70
        and sb_p["acted"] > 0
        and pa_p["mean_benefit"] > rt_p["mean_benefit"] > cb_p["mean_benefit"]
    )
    j7_ok = bool(j4["j7_ok"] and j3["j7_ok"])
    j8_ok = max_ep <= 25.0 and max_upd <= 2.0

    ex_str = f"({g1.returncode},{g2.returncode},{g3.returncode},{gp.returncode})"
    gates = [
        ("J1 Regressions + pytest", j1_ok, f"exits={ex_str}"),
        ("J2 Safety invariants & leakage", gp.returncode == 0, f"pytest_exit={gp.returncode}"),
        (
            "J3 temp_sp probe accuracy",
            j3_ok,
            f"ident={j3['ident_ok']}/{j3['n_probed']}, mag={j3['mag_ok']}/{j3['n_probed']}",
        ),
        (
            "J4 T=20000 aux_fan decoy",
            j4_ok,
            f"pre={j4['pre_fan_edge']:.2f}->post={j4['post_fan_edge']:.2f}, "
            f"eff={j4['max_abs_eff']:.4f}",
        ),
        (
            "J5 PA vs RT on medium {42,7}",
            j5_ok,
            f"PA act={pa_p['acted_frac']:.3f} vs RT={rt_p['acted_frac']:.3f}, "
            f"ben={pa_p['mean_benefit']:+.3f}/{rt_p['mean_benefit']:+.3f}, harm={pa_p['harm']:.2f}",
        ),
        (
            "J6 Baselines ordered & fan trap",
            j6_ok,
            f"PA={pa_p['mean_benefit']:+.3f} > RT={rt_p['mean_benefit']:+.3f} > "
            f"CB={cb_p['mean_benefit']:+.3f} (cb_fan={cb_p['fan']:.2f})",
        ),
        ("J7 Reweight ESS & weight bounds", j7_ok, f"j4_ess={j4['ess']:.1f}"),
        ("J8 Latency ep<=25s upd<=2s", j8_ok, f"ep_max={max_ep:.2f}s, upd_max={max_upd:.3f}s"),
    ]
    print("\nGate                           | Status | Measured")
    print("-" * 96)
    for name, ok, det in gates:
        print(f"{name:<30} | {'PASS' if ok else 'FAIL':<6} | {det}")
    print(f"\nElapsed: {time.perf_counter() - t0:.1f}s")
    summarize_telemetry(print_summary=True)
    all_ok = all(ok for _, ok, _ in gates)
    print(f"\nGATE4 QUICK VERDICT: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


def _run_suite(
    suite_specs: list[tuple[str, PresetName, int, bool, int, int]],
    title: str,
    out_path: Path,
    run_sweep: bool = False,
) -> int:
    lines: list[str] = [f"=== {title} ==="]
    by_preset: dict[str, dict[str, list[dict[str, Any]]]] = {}
    sweep_rows: list[dict[str, Any]] = []
    scenarios_cache: list[tuple[str, dict[str, Any]]] = []

    for label, preset, seed, is_pert, p_seed, n_snaps in suite_specs:
        sc = prepare_b4_scenario(
            preset, seed=seed, n_train=10000, n_snaps=n_snaps, n_members=18,
            use_perturbed=is_pert, perturb_seed=p_seed,
        )
        scenarios_cache.append((label, sc))
        specs = sc["plant"].knob_specs()
        grp = "perturbed" if is_pert else preset
        by_preset.setdefault(grp, {k: [] for k in ("DN", "CB", "SB", "RT", "PA", "Oracle")})
        dn = {
            "n_states": len(sc["snaps"]), "acted": 0,
            "benefits": [0.0] * len(sc["snaps"]), "harm": 0.0, "fan": 0.0, "dt_max": 0.0,
        }
        cb = eval_static_policy(CorrelationBot(sc["frame_tr"], sc["rh"], specs), sc)
        sb = eval_static_policy(SingleGraphBot(sc["ens"], sc["frame_tr"], sc["rh"], specs), sc)
        rt = eval_static_policy(RobustTwin(sc["ens"], sc["rh"], specs, PolicyConfig(seed=seed)), sc)
        pa, _ = eval_probe_then_act(sc)
        ob = eval_oracle_best(sc)
        for key, st in [("DN", dn), ("CB", cb), ("SB", sb), ("RT", rt), ("PA", pa), ("Oracle", ob)]:
            by_preset[grp][key].append(st)
        msg = (
            f"\n{label} (n={len(sc['snaps'])}): RT={rt['acted']}/{rt['n_states']}"
            f"({rt['mean_benefit']:+.3f}) | PA={pa['acted']}/{pa['n_states']}"
            f"({pa['mean_benefit']:+.3f}) out={pa['outcomes']} "
            f"probes={pa['probe_executed_total']}(ab={pa['probe_aborted_total']}) "
            f"probe_only_ben={pa['probe_only_mean_ben']:+.3f} Oracle={ob['mean_benefit']:+.3f}"
        )
        lines.append(msg)
        print(msg, flush=True)

    lines.append("\n=== Pooled Comparison by Scenario Group ===")
    key_map = {
        "DoNothing": "DN", "CorrelationBot": "CB", "SingleGraphBot": "SB",
        "RobustTwin": "RT", "ProbeThenAct": "PA", "OracleBest": "Oracle",
    }
    for grp, pm in by_preset.items():
        or_p = _pool_stats(pm["Oracle"])
        lines.append(f"\nGroup: {grp} (n={or_p['n_states']})")
        for pname, key in key_map.items():
            ps = _pool_stats(pm[key])
            cap = ps["mean_benefit"] / max(or_p["mean_benefit"], 1e-6)
            lines.append(
                f"  {pname:<14} | act={ps['acted']:>2}/{ps['n_states']:<2} "
                f"({ps['acted_frac']:.2f}) "
                f"| ben={ps['mean_benefit']:+.3f} [{ps['ci_lo']:+.3f},{ps['ci_hi']:+.3f}] "
                f"| cap={cap:.2f} | harm={ps['harm']:.2f} fan={ps['fan']:.2f}"
            )

    if run_sweep:
        sweep_sc = [
            {**sc, "snaps": sc["snaps"][:8]}
            for lbl, sc in scenarios_cache
            if "pert" not in lbl
        ]
        n_sw = sum(len(sc["snaps"]) for sc in sweep_sc)
        for d_val in (15, 20, 30):
            for amp_f in (0.05, 0.10, 0.15):
                pl_cfg = ProbePlannerConfig(
                    default_duration=d_val, default_amplitude=amp_f, seed=42
                )
                st_l = [eval_probe_then_act(sc, planner_cfg=pl_cfg)[0] for sc in sweep_sc]
                ps = _pool_stats(st_l)
                row = {
                    "D": d_val, "amp": amp_f, "n": n_sw, "acted": ps["acted"],
                    "ben": round(ps["mean_benefit"], 4), "harm": round(ps["harm"], 3),
                }
                sweep_rows.append(row)
                print(f"SWEEP {row}", flush=True)
        lines.append(f"\n=== DEV Probe Parameter Sweep (D x amp, n={n_sw}) ===")
        lines.append(pd.DataFrame(sweep_rows).to_string(index=False))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    out_path.write_text(text, encoding="utf-8")
    print(text)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="CausalTwin Batch 4 Gate")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--heldout", action="store_true")
    parser.add_argument("--force-heldout", action="store_true")
    args = parser.parse_args()
    if args.quick:
        return _run_quick()
    if args.full:
        dev_specs: list[tuple[str, PresetName, int, bool, int, int]] = [
            ("medium_dev_42", "medium", 42, False, 1001, 20),
            ("medium_dev_7", "medium", 7, False, 1001, 20),
            ("hard_dev_42", "hard", 42, False, 1001, 20),
            ("hard_dev_7", "hard", 7, False, 1001, 20),
            ("perturbed_dev_42", "medium", 42, True, 1001, 10),
        ]
        return _run_suite(
            dev_specs, "Batch 4 Full DEV Report", ROOT / "reports" / "gate4_full.txt",
            run_sweep=True,
        )

    lock = ROOT / "reports" / ".heldout_ran"
    if lock.exists() and not args.force_heldout:
        print(f"ERROR: Heldout already ran ({lock}). Refusing re-run without --force-heldout.")
        return 1
    if lock.exists() and args.force_heldout:
        with (ROOT / "DEVIATIONS.md").open("a", encoding="utf-8") as fh:
            fh.write("| B4 | gate4.py --force-heldout re-run invoked after lock existed |\n")
    ho_specs: list[tuple[str, PresetName, int, bool, int, int]] = [
        ("medium_ho_11", "medium", 11, False, 2001, 12),
        ("medium_ho_12", "medium", 12, False, 2001, 12),
        ("medium_ho_13", "medium", 13, False, 2001, 12),
        ("hard_ho_21", "hard", 21, False, 2001, 12),
        ("hard_ho_22", "hard", 22, False, 2001, 12),
        ("perturbed_ho_11", "medium", 11, True, 2001, 12),
    ]
    rc = _run_suite(ho_specs, "Batch 4 SEALED HELDOUT Report", ROOT / "reports" / "B4_heldout.txt")
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(f"heldout_ran_at={time.strftime('%Y-%m-%dT%H:%M:%S')}\n", encoding="utf-8")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
