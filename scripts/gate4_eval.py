"""Shared oracle evaluation helpers for Batch 4 gate scripts (`gate4.py`)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from causaltwin.discovery import build_ensemble
from causaltwin.ingest import TwinFrame, build_frame
from causaltwin.plant import LivePlantSession, SCMPlant
from causaltwin.plant.logs import logs_from_run
from causaltwin.plant.variants import perturbed
from causaltwin.twin import (
    PolicyConfig,
    ProbePlannerConfig,
    ProbeThenActConfig,
    ProbeThenActTwin,
    ProbeUpdateConfig,
    RobustTwin,
    fit_risk_head,
)
from causaltwin.twin.effects import generate_candidates
from causaltwin.types import CommandEntry, Intervention, PresetName


def slice_frame(f_all: TwinFrame, edf_all: pd.DataFrame, t_cur: int) -> TwinFrame:
    """Slice prebuilt TwinFrame strictly causally up to `t_cur`."""
    n_cur = int(t_cur - f_all.t0 + 1)
    return f_all.model_copy(
        update={
            "values": f_all.values[:n_cur],
            "valid": f_all.valid[:n_cur],
            "age": f_all.age[:n_cur],
            "events": edf_all[edf_all["t"] <= t_cur],
        }
    )


def prepare_b4_scenario(
    preset: PresetName,
    seed: int,
    n_train: int = 10000,
    n_snaps: int = 12,
    n_members: int = 18,
    use_perturbed: bool = False,
    perturb_seed: int = 1001,
) -> dict[str, Any]:
    """Run training burn-in, discover ensemble & risk head, and collect high-risk states."""
    plant = (
        perturbed(preset=preset, seed=perturb_seed, scale=0.2, plant_seed=seed)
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
    for k in range(5000):
        obs = plant.step()
        rows_st.append({"t": plant._t, **obs})
        if k % 20 == 0 and (not snaps or plant._t - snaps[-1][0] >= 50):
            s = plant.snapshot()
            bp_fast = plant.oracle_failure_prob(s, [], horizon=60, n_seeds=30)
            if bp_fast >= 0.20:
                bp = plant.oracle_failure_prob(s, [], horizon=60, n_seeds=200)
                if bp >= 0.30:
                    snaps.append((plant._t, s, bp))
                    if len(snaps) >= n_snaps:
                        break
    df_all = pd.concat([df_tr, pd.DataFrame(rows_st)], ignore_index=True)
    ldf_all, edf_all = logs_from_run(df_all, plant.get_events(), seed=seed)
    f_all = build_frame(ldf_all, edf_all)
    return {
        "preset": preset,
        "seed": seed,
        "use_perturbed": use_perturbed,
        "perturb_seed": perturb_seed,
        "plant": plant,
        "frame_tr": frame_tr,
        "rh": rh,
        "ens": ens,
        "snaps": snaps,
        "ldf_all": ldf_all,
        "edf_all": edf_all,
        "f_all": f_all,
    }


def clone_eval_plant(sc: dict[str, Any]) -> SCMPlant:
    """Instantiate fresh matching SCMPlant/perturbed plant for LivePlantSession."""
    if sc["use_perturbed"]:
        return perturbed(
            preset=sc["preset"],
            seed=sc["perturb_seed"],
            scale=0.2,
            plant_seed=sc["seed"],
        )
    return SCMPlant(preset=sc["preset"], seed=sc["seed"])


def commands_to_horizon_interventions(
    commands: list[CommandEntry], t0: int, horizon: int = 60
) -> list[Intervention]:
    """Replay only realized commands strictly within `(t0, t0 + horizon]`."""
    ivs: list[Intervention] = []
    for c in commands:
        rel_start = int(c.t) - int(t0) - 1
        if 0 <= rel_start < horizon:
            ivs.append(
                Intervention(
                    target=c.knob, kind=c.kind, value=float(c.value), start=rel_start, duration=1
                )
            )
    return ivs


def bootstrap_mean_ci(
    vals: list[float], n_boot: int = 1000, seed: int = 42
) -> tuple[float, float, float]:
    """Return `(mean, ci_low, ci_high)` 95% bootstrap percentile CI."""
    if not vals:
        return 0.0, 0.0, 0.0
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    b_means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(b_means, [2.5, 97.5])
    return float(np.mean(arr)), float(lo), float(hi)


def eval_static_policy(bot: Any, sc: dict[str, Any], n_seeds: int = 200) -> dict[str, Any]:
    """Evaluate a non-probing single-shot policy (Correlation/SingleGraph/RobustTwin)."""
    plant, snaps = sc["plant"], sc["snaps"]
    f_all, edf_all = sc["f_all"], sc["edf_all"]
    benefits, drops_acted, harms, fans, dts = [], [], [], [], []
    acted = 0
    statuses: dict[str, int] = {}
    for t_cur, snap, p0 in snaps:
        f_sl = slice_frame(f_all, edf_all, t_cur)
        t0 = time.perf_counter()
        dec = bot.decide(f_sl)
        dts.append(time.perf_counter() - t0)
        statuses[dec.status] = statuses.get(dec.status, 0) + 1
        if dec.action is not None:
            acted += 1
            cf = plant.oracle_failure_prob(snap, [dec.action], horizon=60, n_seeds=n_seeds)
            ben = p0 - cf
            drops_acted.append(ben)
            harms.append(cf >= p0 + 0.02)
            fans.append(dec.action.target == "aux_fan")
        else:
            ben = 0.0
        benefits.append(ben)
    n_s = len(snaps)
    return {
        "n_states": n_s,
        "acted": acted,
        "acted_frac": acted / max(1, n_s),
        "benefits": benefits,
        "mean_benefit": float(np.mean(benefits)) if benefits else 0.0,
        "mean_drop_acted": float(np.mean(drops_acted)) if drops_acted else 0.0,
        "harm": float(np.mean(harms)) if harms else 0.0,
        "fan": float(np.mean(fans)) if fans else 0.0,
        "dt_mean": float(np.mean(dts)) if dts else 0.0,
        "dt_max": float(np.max(dts)) if dts else 0.0,
        "statuses": statuses,
    }


def eval_oracle_best(sc: dict[str, Any], n_seeds: int = 200) -> dict[str, Any]:
    """Evaluate oracle upper bound picking best single intervention per state."""
    plant, snaps = sc["plant"], sc["snaps"]
    f_all, edf_all = sc["f_all"], sc["edf_all"]
    benefits, drops_acted, fans = [], [], []
    acted = 0
    for t_cur, snap, p0 in snaps:
        cands = generate_candidates(slice_frame(f_all, edf_all, t_cur), plant.knob_specs())
        best_r = p0
        best_iv: Intervention | None = None
        for cs in cands:
            r = plant.oracle_failure_prob(snap, [cs.intervention], horizon=60, n_seeds=80)
            if r < best_r - 0.01:
                best_r = r
                best_iv = cs.intervention
        if best_iv is not None:
            r_hi = plant.oracle_failure_prob(snap, [best_iv], horizon=60, n_seeds=n_seeds)
            ben = p0 - r_hi
            acted += 1
            drops_acted.append(ben)
            fans.append(best_iv.target == "aux_fan")
        else:
            ben = 0.0
        benefits.append(ben)
    n_s = len(snaps)
    return {
        "n_states": n_s,
        "acted": acted,
        "acted_frac": acted / max(1, n_s),
        "benefits": benefits,
        "mean_benefit": float(np.mean(benefits)) if benefits else 0.0,
        "mean_drop_acted": float(np.mean(drops_acted)) if drops_acted else 0.0,
        "harm": 0.0,
        "fan": float(np.mean(fans)) if fans else 0.0,
        "dt_mean": 0.0,
        "dt_max": 0.0,
    }


def eval_probe_then_act(
    sc: dict[str, Any],
    planner_cfg: ProbePlannerConfig | None = None,
    pta_cfg: ProbeThenActConfig | None = None,
    update_cfg: ProbeUpdateConfig | None = None,
    policy_cfg: PolicyConfig | None = None,
    n_seeds: int = 200,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run full closed-loop ProbeThenActTwin and return aggregate stats + per-state records."""
    plant, snaps = sc["plant"], sc["snaps"]
    ldf_all, edf_all = sc["ldf_all"], sc["edf_all"]
    pcfg = policy_cfg or PolicyConfig(seed=int(sc["seed"]))
    plcfg = planner_cfg or ProbePlannerConfig(seed=int(sc["seed"]))
    pacfg = pta_cfg or ProbeThenActConfig(seed=int(sc["seed"]))
    ucfg = update_cfg or ProbeUpdateConfig()

    rt = RobustTwin(sc["ens"], sc["rh"], plant.knob_specs(), pcfg)
    pta = ProbeThenActTwin(rt, plcfg, pacfg, ucfg)

    benefits, drops_acted, harms, fans, dts, update_dts = [], [], [], [], [], []
    probe_only_bens: list[float] = []
    outcomes: dict[str, int] = {}
    records: list[dict[str, Any]] = []
    acted = 0

    for t_cur, snap, p0 in snaps:
        long_cur = ldf_all[ldf_all["t"] <= float(t_cur) + 0.5].copy()
        ev_cur = edf_all[edf_all["t"] <= t_cur].copy()
        sess = LivePlantSession(
            clone_eval_plant(sc), snap, long_cur, seed=9000 + int(sc["seed"]), base_events=ev_cur
        )
        t0_wall = time.perf_counter()
        tr = pta.run_episode(sess)
        dt = time.perf_counter() - t0_wall
        dts.append(dt)
        update_dts.append(tr.stage_timings_ms.get("update_ms", 0.0) / 1000.0)
        outcomes[tr.final_status] = outcomes.get(tr.final_status, 0) + 1

        ivs_all = commands_to_horizon_interventions(tr.commands, t_cur, horizon=60)
        r_real = plant.oracle_failure_prob(snap, ivs_all, horizon=60, n_seeds=n_seeds)
        ben = p0 - r_real
        benefits.append(ben)

        probe_cmds = [c for c in tr.commands if c.source == "probe"]
        ivs_probe = commands_to_horizon_interventions(probe_cmds, t_cur, horizon=60)
        if ivs_probe:
            r_probe_only = plant.oracle_failure_prob(snap, ivs_probe, horizon=60, n_seeds=n_seeds)
            probe_only_bens.append(p0 - r_probe_only)

        act = tr.final_decision.action if tr.final_decision is not None else None
        if tr.final_status == "ACTED" and act is not None:
            acted += 1
            drops_acted.append(ben)
            harms.append(r_real >= p0 + 0.02)
            fans.append(act.target == "aux_fan")

        records.append({
            "t0": t_cur, "p0": p0, "r_real": r_real, "benefit": ben,
            "trace": tr, "snap": snap,
        })

    n_s = len(snaps)
    return {
        "n_states": n_s,
        "acted": acted,
        "acted_frac": acted / max(1, n_s),
        "benefits": benefits,
        "mean_benefit": float(np.mean(benefits)) if benefits else 0.0,
        "mean_drop_acted": float(np.mean(drops_acted)) if drops_acted else 0.0,
        "harm": float(np.mean(harms)) if harms else 0.0,
        "fan": float(np.mean(fans)) if fans else 0.0,
        "dt_mean": float(np.mean(dts)) if dts else 0.0,
        "dt_max": float(np.max(dts)) if dts else 0.0,
        "update_dt_max": float(np.max(update_dts)) if update_dts else 0.0,
        "outcomes": outcomes,
        "probe_only_mean_ben": float(np.mean(probe_only_bens)) if probe_only_bens else 0.0,
        "probe_executed_total": sum(r["trace"].probes_executed for r in records),
        "probe_aborted_total": sum(r["trace"].probes_aborted for r in records),
    }, records
