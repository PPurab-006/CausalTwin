"""J3 counterfactual accuracy & J4 T=20000 decoy checks for Batch 4 gate4.py."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from causaltwin.discovery import build_ensemble
from causaltwin.ingest import build_frame
from causaltwin.plant import LivePlantSession, SCMPlant
from causaltwin.plant.logs import logs_from_run
from causaltwin.twin import (
    PolicyConfig,
    ProbePlan,
    ProbePlannerConfig,
    RobustTwin,
    evaluate_candidates,
    execute_probe,
    fit_risk_head,
    generate_prbs_schedule,
    plan_probe,
    update_ensemble,
)
from causaltwin.twin.risk import prepare_episode_context
from causaltwin.twin.simulate import knob_ident_status, simulate_member_batch
from causaltwin.types import Intervention
from gate4_eval import clone_eval_plant, slice_frame


def check_j4_aux_fan_decoy(seed: int = 42, n_members: int = 15) -> dict[str, Any]:
    """Run medium T=20000 aux_fan PRBS probe and measure edge removal & max|effect|."""
    plant = SCMPlant(preset="medium", seed=seed)
    run_df = plant.run(20000)
    snap = plant.snapshot()
    long_df, ev_df = logs_from_run(run_df, plant.get_events(), seed=seed)
    frame = build_frame(long_df, ev_df)
    ens = build_ensemble(frame, n_members=n_members, seed=seed)
    rh = fit_risk_head(frame)
    pre_w = np.array([m.weight for m in ens.members], dtype=np.float64)
    pre_w /= np.sum(pre_w)
    pre_fan = sum(
        float(w)
        * (
            1.0
            if any(e.source == "aux_fan" and e.target == "temp_core" for e in m.graph.edges)
            else 0.0
        )
        for w, m in zip(pre_w, ens.members)
    )
    sess = LivePlantSession(plant, snap, long_df, seed=9001, base_events=ev_df)
    spec_fan = plant.knob_specs()["aux_fan"]
    fan_c = float(frame.values[-1, frame.col_index("aux_fan")])
    amp = 0.15 * (spec_fan.safe_max - spec_fan.safe_min)
    sched = generate_prbs_schedule(
        fan_c, amp, 20, spec_fan.safe_min, spec_fan.safe_max, min_dwell=4, seed=seed
    )
    plan = ProbePlan(
        knob="aux_fan",
        amplitude=amp,
        duration=20,
        schedule=sched,
        cost=1.0,
        predicted_safety=0.2,
        expected_information=0.5,
        power_mde=0.1,
        power_se=0.02,
        power_ok=True,
        priority="B",
    )
    pres = execute_probe(sess, plan)
    tu = time.perf_counter()
    rep = update_ensemble(ens, sess.frame(), pres)
    dt_update = time.perf_counter() - tu
    post_w = np.array([m.weight for m in rep.ensemble.members], dtype=np.float64)
    post_w /= np.sum(post_w)
    post_fan = sum(
        float(w)
        * (
            1.0
            if any(e.source == "aux_fan" and e.target == "temp_core" for e in m.graph.edges)
            else 0.0
        )
        for w, m in zip(post_w, rep.ensemble.members)
    )
    tab = evaluate_candidates(
        rep.ensemble, rh, sess.frame(), plant.knob_specs(), n_mc=64, seed=seed
    )
    max_eff = max(
        (
            abs(float(c.risk_mean) - tab.baseline_risk_mean)
            for c in tab.candidates
            if c.intervention.target == "aux_fan" and c.risk_mean is not None
        ),
        default=0.0,
    )
    ess_ok = rep.ess >= 0.5 * len(ens.members) - 1e-6
    w_min_ok = min(rep.weights) >= (0.01 / len(ens.members)) - 1e-6
    w_sum_ok = abs(sum(rep.weights) - 1.0) <= 1e-6
    return {
        "pre_fan_edge": pre_fan,
        "post_fan_edge": post_fan,
        "max_abs_eff": max_eff,
        "ess": rep.ess,
        "dt_update": dt_update,
        "j7_ok": ess_ok and w_min_ok and w_sum_ok,
    }


def check_j3_temp_sp_counterfactuals(scenarios: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure J3 sign & magnitude accuracy across un-aborted temp_sp probes on dev states."""
    probed = 0
    ident_ok = 0
    sign_ok = 0
    mag_ok = 0
    j7_all_ok = True
    details: list[str] = []

    for sc in scenarios:
        seed = int(sc["seed"])
        specs = sc["plant"].knob_specs()
        rt = RobustTwin(sc["ens"], sc["rh"], specs, PolicyConfig(seed=seed))
        for t0, snap, _ in sc["snaps"]:
            f0 = slice_frame(sc["f_all"], sc["edf_all"], t0)
            tc0 = float(f0.values[-1, f0.col_index("temp_core")])
            if tc0 >= 76.8:
                continue
            tab0 = evaluate_candidates(sc["ens"], sc["rh"], f0, specs, n_mc=64, seed=seed)
            dec0 = rt.decide_from_table(tab0)
            plan, _ = plan_probe(
                sc["ens"],
                sc["rh"],
                f0,
                specs,
                tab0,
                dec0,
                ProbePlannerConfig(seed=seed, probe_vs_wait_max_growth=1.0),
            )
            if plan is None or plan.knob != "temp_sp":
                continue
            long_cur = sc["ldf_all"][sc["ldf_all"]["t"] <= float(t0) + 0.5].copy()
            ev_cur = sc["edf_all"][sc["edf_all"]["t"] <= t0].copy()
            sess = LivePlantSession(
                clone_eval_plant(sc), snap, long_cur, seed=9000 + seed, base_events=ev_cur
            )
            pres = execute_probe(sess, plan)
            if pres.steps_run < 8:
                continue
            f1 = sess.frame()
            rep = update_ensemble(sc["ens"], f1, pres)
            n_m = len(rep.ensemble.members)
            if not (
                abs(sum(rep.weights) - 1.0) <= 1e-6
                and min(rep.weights) >= (0.01 / n_m) - 1e-6
                and rep.ess >= 0.5 * n_m - 1e-6
            ):
                j7_all_ok = False
            probed += 1
            st = knob_ident_status(f1).get("temp_sp", "unidentified")
            if st == "identified_interventional":
                ident_ok += 1
            snap1 = sess.snapshot()
            iv_cool = Intervention(
                target="temp_sp", kind="override", value=69.0, start=0, duration=60
            )
            p_base_or = sc["plant"].oracle_failure_prob(snap1, [], horizon=60, n_seeds=200)
            p_cool_or = sc["plant"].oracle_failure_prob(
                snap1, [iv_cool], horizon=60, n_seeds=200
            )
            or_eff = p_cool_or - p_base_or
            ref_v = list(rep.ensemble.members[0].graph.variables)
            ep_ctx = prepare_episode_context(f1, ref_v)
            m_b, m_c = [], []
            for m in rep.ensemble.members:
                pb, _ = simulate_member_batch(
                    m.graph, f1, [[], [iv_cool]], 60, 64, knob_specs=specs
                )
                m_b.append(
                    float(
                        np.mean(
                            sc["rh"].predict_episode_risk_from_paths(
                                f1, pb[0], ref_v, precomputed=ep_ctx
                            )
                        )
                    )
                )
                m_c.append(
                    float(
                        np.mean(
                            sc["rh"].predict_episode_risk_from_paths(
                                f1, pb[1], ref_v, precomputed=ep_ctx
                            )
                        )
                    )
                )
            w = np.asarray(rep.weights, dtype=np.float64)
            w /= np.sum(w)
            pred_eff = float(np.sum(w * (np.asarray(m_c) - np.asarray(m_b))))
            if (pred_eff < 0 and or_eff < 0) or abs(or_eff) < 0.03:
                sign_ok += 1
            if abs(pred_eff - or_eff) <= max(0.40 * abs(or_eff), 0.05):
                mag_ok += 1
            details.append(f"s={seed}@t={t0}: pred={pred_eff:+.3f} vs or={or_eff:+.3f}")
    return {
        "n_probed": probed,
        "ident_ok": ident_ok,
        "sign_ok": sign_ok,
        "mag_ok": mag_ok,
        "j7_ok": j7_all_ok,
        "details": details,
    }
