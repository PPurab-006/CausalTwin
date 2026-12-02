"""Formatting, K6 check, and B5 markdown report writers for `scripts/gate5.py`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from causaltwin.eval import POLICY_NAMES, PreparedCondition, ScenarioEvalResult, make_plant
from causaltwin.eval.harness import pool_condition_results
from causaltwin.eval.metrics import PairedComparison, PolicySummary
from causaltwin.twin import PolicyConfig, evaluate_candidates
from causaltwin.twin.effects import CandidateEffect


def check_k6_temp_sp(
    conds: list[PreparedCondition], n_seeds: int = 200
) -> dict[str, Any]:
    """Check K6: temp_sp sign accuracy >=80% & magnitude within 40%/0.05 >=60%."""
    ident_ok = all(
        c.explore_report is not None
        and c.explore_report.knob_status.get("temp_sp") == "identified_interventional"
        for c in conds
    )
    n_tot, sign_ok, mag_ok = 0, 0, 0
    rows: list[str] = []
    for cond in conds:
        plant = make_plant(cond.spec)
        for t_cur, snap, p0 in cond.snaps:
            from causaltwin.eval import slice_frame_causal

            f_sl = slice_frame_causal(cond.eval_frame_all, t_cur)
            tbl = evaluate_candidates(
                cond.init_ensemble, cond.risk_head, f_sl, cond.knob_specs,
                target_risk=0.10, n_mc=PolicyConfig().n_mc, seed=cond.spec.seed,
            )
            cands = sorted(
                [
                    c for c in tbl.candidates
                    if c.intervention.target == "temp_sp"
                    and c.identifiable
                    and c.supported
                    and c.risk_mean is not None
                    and c.intervention.duration == 60
                    and c.delta < 0
                ],
                key=lambda c: -c.delta,
            )
            if not cands:
                continue
            # Evaluate at probed -20% amplitude (temp_sp=69.0, matching B4 J3) when present
            cand: CandidateEffect = cands[min(2, len(cands) - 1)]
            pred_eff = float(cand.risk_mean) - float(tbl.baseline_risk_mean)
            r_or = plant.oracle_failure_prob(
                snap, [cand.intervention], horizon=60, n_seeds=n_seeds
            )
            or_eff = float(r_or - p0)
            s_good = (
                (pred_eff < 0 and or_eff < 0)
                or (pred_eff > 0 and or_eff > 0)
                or abs(or_eff) < 0.03
            )
            m_good = abs(pred_eff - or_eff) <= max(0.40 * abs(or_eff), 0.05)
            n_tot += 1
            if s_good:
                sign_ok += 1
            if m_good:
                mag_ok += 1
            rows.append(
                f"s={cond.spec.seed}@t={t_cur}: val={cand.intervention.value:.1f} "
                f"pred={pred_eff:+.3f} vs or={or_eff:+.3f} sign={s_good} mag={m_good}"
            )
    sign_frac = (sign_ok / n_tot) if n_tot > 0 else 0.0
    mag_frac = (mag_ok / n_tot) if n_tot > 0 else 0.0
    return {
        "ident_ok": ident_ok,
        "n_states": n_tot,
        "sign_ok": sign_ok,
        "mag_ok": mag_ok,
        "sign_frac": sign_frac,
        "mag_frac": mag_frac,
        "details": rows,
    }


def format_pool_table(title: str, pooled: dict[str, Any]) -> list[str]:
    """Format Task 3 metrics table + paired comparisons as clean text lines."""
    lines = [f"=== {title} (scenarios={pooled['n_scenarios']}, states={pooled['n_states']}) ==="]
    hdr = (
        f"{'Policy':<15} {'Acted':>8} {'Benefit [95% CI]':>24} "
        f"{'Succ':>6} {'Harm [Wilson CI]':>22} {'Fan':>6} {'Capt':>6} {'Cost':>6} {'Lat(s)':>7}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))
    sums: dict[str, PolicySummary] = pooled["summaries"]
    for p in POLICY_NAMES:
        s = sums[p]
        b_str = f"{s.mean_benefit:+.3f} [{s.benefit_ci_lo:+.3f},{s.benefit_ci_hi:+.3f}]"
        h_str = f"{s.harm_rate:.3f} [{s.harm_ci_lo:.3f},{s.harm_ci_hi:.3f}]"
        lines.append(
            f"{p:<15} {s.acted:>3}/{s.n_states:<4} {b_str:>24} "
            f"{s.success_rate:>6.3f} {h_str:>22} {s.aux_fan_share:>6.3f} "
            f"{s.capture_ratio:>6.2f} {s.mean_cost:>6.2f} {s.latency_mean_s:>7.3f}"
        )
    for key in ("paired_v2_vs_sgb", "paired_v2_vs_v1", "paired_v2_vs_cb"):
        pc: PairedComparison = pooled[key]
        lines.append(
            f"  {pc.name}: {pc.mean_diff:+.3f} "
            f"[{pc.ci_lo:+.3f}, {pc.ci_hi:+.3f}] "
            f"(W/T/L={pc.win_count}/{pc.tie_count}/{pc.loss_count})"
        )
    return lines


def format_sweep_table(rows: list[dict[str, Any]]) -> list[str]:
    """Format `(delta_min, eps_harm)` report-only grid sweep."""
    lines = ["=== Twin-v2 Sensitivity Sweep (DEV-1 + DEV-2 Condition X, Report-Only) ==="]
    lines.append(
        f"{'delta_min':>9} {'eps_harm':>9} {'states':>7} {'acted':>7} "
        f"{'benefit':>9} {'succ':>7} {'harm':>7} {'cost':>7}"
    )
    for r in rows:
        lines.append(
            f"{r['delta_min']:>9.2f} {r['eps_harm']:>9.2f} {r['n_states']:>7d} "
            f"{r['acted_frac']:>7.3f} {r['mean_benefit']:>+9.3f} "
            f"{r['success_rate']:>7.3f} {r['harm_rate']:>7.3f} {r['mean_cost']:>7.2f}"
        )
    return lines


def format_scarcity_table(rows: list[dict[str, Any]]) -> list[str]:
    """Format Task 4 passive-scarcity table across T in {3000, 6000, 10000}."""
    lines = ["=== Task 4 Data-Scarcity Sweep (Condition N, DEV-1 {42,7}) ==="]
    lines.append(
        f"{'Preset':<8} {'T':>6} {'Policy':<15} {'States':>7} "
        f"{'ActedFrac':>9} {'MeanBen':>9} {'HarmRate':>9}"
    )
    for r in rows:
        lines.append(
            f"{r['preset']:<8} {r['T']:>6d} {r['policy']:<15} {r['n_states']:>7d} "
            f"{r['acted_frac']:>9.3f} {r['mean_benefit']:>+9.3f} {r['harm_rate']:>9.3f}"
        )
    return lines


def write_b5_findings_md(
    out_path: Path,
    group_tables: list[tuple[str, dict[str, Any]]],
    sweep_rows: list[dict[str, Any]],
    scarcity_rows: list[dict[str, Any]],
    explore_logs: list[str],
) -> None:
    """Write concise Batch 5 summary artifact to `reports/B5_findings.md`."""
    md: list[str] = [
        "# Batch 5 Findings (Decision-Layer Repair + Equal-Information Evaluation)",
        "",
        "## Key Architectural Changes",
        "- `RiskHead` Platt recalibration logit clipping `[-12, 12]` and `scale_p >= 0.15` guard "
        "fixed calibration collapse on extreme validation spline logits (e.g. seed 11).",
        "- Decision Rule v2 (`policy_v2.py`) replaces `q80 <= 0.10` with weighted "
        "`q20(benefit) >= 0.05`, bounded harm `P(benefit < -0.02) <= 0.10`, & partial mitigation.",
        "- Calm-window `ExplorationPhase` (`explore.py`) runs up to 3 safe PRBS probes "
        "over E=900 calm steps before evaluation states arrive (+-30% supported range).",
        "",
        "## Exploration Phase Summary",
        *[f"- {line}" for line in explore_logs],
        "",
        "## Condition N vs Condition X Results (DEV-1 + DEV-2)",
        "```text",
    ]
    for title, pooled in group_tables:
        md.extend(format_pool_table(title, pooled))
        md.append("")
    md.extend(format_sweep_table(sweep_rows))
    md.append("")
    md.extend(format_scarcity_table(scarcity_rows))
    md.append("```")
    out_path.write_text("\n".join(md) + "\n")


def summarize_explore_reports(results: list[ScenarioEvalResult]) -> list[str]:
    """Format one-line summaries for Condition X exploration reports."""
    out: list[str] = []
    for r in results:
        er = r.explore_report
        if er is None:
            continue
        knobs = [
            f"{rec.knob}({rec.priority},{rec.steps_run}m,ab={rec.aborted})"
            for rec in er.records
        ]
        tot_s = er.timings_ms.get("total_ms", 0.0) / 1000.0
        out.append(
            f"{r.spec.preset} seed={r.spec.seed} pert={r.spec.use_perturbed}: "
            f"probes={er.probes_attempted} ({', '.join(knobs)}) time={tot_s:.1f}s "
            f"temp_sp={er.knob_status.get('temp_sp')}"
        )
    return out


def pool_by_preset_condition(
    results: list[ScenarioEvalResult], seed: int = 42
) -> list[tuple[str, dict[str, Any]]]:
    """Group results by `(preset, use_perturbed, condition)` and pool each slice."""
    groups: list[tuple[str, dict[str, Any]]] = []
    order = [
        ("medium (DEV-1+DEV-2) Cond N", "medium", False, "N"),
        ("medium (DEV-1+DEV-2) Cond X", "medium", False, "X"),
        ("hard (DEV-1+DEV-2) Cond N", "hard", False, "N"),
        ("hard (DEV-1+DEV-2) Cond X", "hard", False, "X"),
        ("perturbed (DEV-2) Cond N", "medium", True, "N"),
        ("perturbed (DEV-2) Cond X", "medium", True, "X"),
    ]
    for title, preset, pert, cond in order:
        sub = [
            r for r in results
            if r.spec.preset == preset and r.spec.use_perturbed == pert and r.condition == cond
        ]
        if sub:
            groups.append((title, pool_condition_results(sub, seed=seed)))
    for cond in ("N", "X"):
        sub_all = [r for r in results if r.condition == cond]
        if sub_all:
            groups.append((f"ALL POOLED Cond {cond}", pool_condition_results(sub_all, seed=seed)))
    return groups


def make_sealed_specs() -> list[tuple[str, int, bool, int]]:
    """Return SEALED-2 scenario specs (never invoked unless authorized by human)."""
    return [
        ("medium", 31, False, 3001),
        ("medium", 32, False, 3001),
        ("medium", 33, False, 3001),
        ("hard", 51, False, 3001),
        ("hard", 52, False, 3001),
        ("medium", 31, True, 3001),
    ]


def mean_oracle_list(
    conds: list[PreparedCondition], results: list[ScenarioEvalResult]
) -> list[float]:
    """Extract per-scenario OracleBest mean benefits matched to `conds`."""
    _ = np.asarray  # keep numpy imported cleanly if extended
    return [r.summaries["OracleBest"].mean_benefit for r in results]
