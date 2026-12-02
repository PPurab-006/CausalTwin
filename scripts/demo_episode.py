"""Batch 4 Demo: Closed-loop Active Probing episode where RobustTwin refused and twin acted."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from causaltwin.plant import LivePlantSession  # noqa: E402
from causaltwin.twin import EpisodeTrace, PolicyConfig, RobustTwin  # noqa: E402
from causaltwin.twin.closedloop import ProbeThenActConfig, ProbeThenActTwin  # noqa: E402
from causaltwin.twin.probe_plan import ProbePlannerConfig  # noqa: E402
from gate4_eval import (  # noqa: E402
    commands_to_horizon_interventions,
    eval_probe_then_act,
    eval_static_policy,
    prepare_b4_scenario,
    slice_frame,
)


def main() -> int:
    """Select first dev state where RobustTwin refuses & ProbeThenAct acts; print & save JSON."""
    rule = (
        "First high-risk state (p0 >= 0.30, ordered by t) across dev seeds "
        "medium {42, 7} where RobustTwin refused and ProbeThenActTwin ACTED."
    )
    print(f"SELECTION RULE: {rule}\n")

    chosen: dict[str, object] | None = None
    agg_rt: dict[str, object] | None = None
    agg_pa: dict[str, object] | None = None

    for seed in (42, 7):
        sc = prepare_b4_scenario("medium", seed=seed, n_train=10000, n_snaps=12, n_members=18)
        rt = RobustTwin(sc["ens"], sc["rh"], sc["plant"].knob_specs(), PolicyConfig(seed=seed))
        pa = ProbeThenActTwin(
            rt, ProbePlannerConfig(seed=seed), ProbeThenActConfig(seed=seed)
        )
        for t0, snap, p0 in sorted(sc["snaps"], key=lambda x: x[0]):
            f_sl = slice_frame(sc["f_all"], sc["edf_all"], t0)
            dec_rt = rt.decide(f_sl)
            if dec_rt.action is not None or dec_rt.status == "NO_ACTION_NEEDED":
                continue
            long_cur = sc["ldf_all"][sc["ldf_all"]["t"] <= float(t0) + 0.5].copy()
            ev_cur = sc["edf_all"][sc["edf_all"]["t"] <= t0].copy()
            live = LivePlantSession(
                sc["plant"].__class__(preset="medium", seed=seed),
                snap,
                long_cur,
                seed=9000 + seed,
                base_events=ev_cur,
            )
            tr = pa.run_episode(live)
            if tr.final_status == "ACTED":
                ivs = commands_to_horizon_interventions(tr.commands, t0, horizon=60)
                r_pa = sc["plant"].oracle_failure_prob(snap, ivs, horizon=60, n_seeds=200)
                agg_rt = eval_static_policy(rt, sc, n_seeds=200)
                agg_pa, _ = eval_probe_then_act(sc, n_seeds=200)
                chosen = {
                    "seed": seed,
                    "t0": t0,
                    "p0": p0,
                    "r_pa": r_pa,
                    "dec_rt": dec_rt,
                    "trace": tr,
                }
                break
        if chosen is not None:
            break

    if chosen is None:
        print("ERROR: No dev-set state matched the selection rule.")
        return 1

    tr = chosen["trace"]
    assert isinstance(tr, EpisodeTrace)
    t0 = int(chosen["t0"])
    seed = int(chosen["seed"])
    p0 = float(chosen["p0"])
    r_pa = float(chosen["r_pa"])

    out_dir = ROOT / "reports" / "episodes"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"demo_medium_seed{seed}_t{t0}.json"
    tr.save(out_path)
    EpisodeTrace.load(out_path)

    print(f"SELECTED EPISODE: preset=medium, seed={seed}, t0={t0}")
    print(f"  Baseline oracle risk p0={p0:.3f} -> Realized oracle risk R={r_pa:.3f} "
          f"(benefit={p0 - r_pa:+.3f})")
    tot_ms = tr.stage_timings_ms.get("total_ms", 0.0)
    print(f"  Probes executed={tr.probes_executed}, aborted={tr.probes_aborted}, "
          f"total commands={len(tr.commands)}, total_ms={tot_ms:.0f}")
    print("\nEPISODE TIMELINE:")
    for ev in tr.events:
        print(f"  [{ev.step_index}] t={ev.t} {ev.kind:10s} | {ev.summary}")
        for rsn in ev.reasons:
            print(f"       reason: {rsn}")

    assert isinstance(agg_rt, dict) and isinstance(agg_pa, dict)
    print(f"\nAGGREGATE DEV SEED={seed} (n={agg_rt['n_states']} high-risk states):")
    print(
        f"  RobustTwin   | acted={agg_rt['acted']}/{agg_rt['n_states']} "
        f"| mean_ben={agg_rt['mean_benefit']:+.3f} | harm={agg_rt['harm']:.3f} "
        f"| fan={agg_rt['fan']:.3f}"
    )
    print(
        f"  ProbeThenAct | acted={agg_pa['acted']}/{agg_pa['n_states']} "
        f"| mean_ben={agg_pa['mean_benefit']:+.3f} | harm={agg_pa['harm']:.3f} "
        f"| fan={agg_pa['fan']:.3f}"
    )
    print(f"\nSaved EpisodeTrace JSON to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
