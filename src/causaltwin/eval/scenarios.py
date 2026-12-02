"""Scenario preparation helpers for Condition N and Condition X evaluation."""

from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict

from causaltwin.discovery import build_ensemble
from causaltwin.discovery.ensemble import GraphEnsemble
from causaltwin.ingest import TwinFrame, build_frame
from causaltwin.plant import LivePlantSession, SCMPlant
from causaltwin.plant.logs import logs_from_run
from causaltwin.plant.variants import perturbed
from causaltwin.twin import (
    ExplorationPhase,
    ExploreConfig,
    ExploreReport,
    PolicyConfig,
    RiskHead,
    TwinState,
    fit_risk_head,
)
from causaltwin.types import KnobSpec, PlantSnapshot, PresetName


class ScenarioSpec(BaseModel):
    """Specification of a single plant evaluation scenario (seed, preset, horizon)."""

    preset: PresetName = "medium"
    seed: int = 42
    n_train: int = 10000
    n_eval: int = 12
    n_members: int = 30
    use_perturbed: bool = False
    perturb_seed: int = 1001
    perturb_scale: float = 0.2
    explore_horizon: int = 900
    oracle_n_seeds: int = 200
    eval_spacing: int = 50
    min_p0: float = 0.30
    max_search_steps: int = 5000


class PassiveBase(BaseModel):
    """Shared passive-phase burn-in, risk head, and initial ensemble."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    spec: ScenarioSpec
    snap_t: PlantSnapshot
    ldf_tr: pd.DataFrame
    edf_tr: pd.DataFrame
    frame_tr: TwinFrame
    risk_head: RiskHead
    ensemble: GraphEnsemble
    knob_specs: dict[str, KnobSpec]


class PreparedCondition(BaseModel):
    """Equal-information setup + evaluation snapshots for Condition N or X."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    condition: Literal["N", "X"]
    spec: ScenarioSpec
    init_frame: TwinFrame
    init_ensemble: GraphEnsemble
    risk_head: RiskHead
    knob_specs: dict[str, KnobSpec]
    eval_frame_all: TwinFrame
    snaps: list[tuple[int, PlantSnapshot, float]]
    explore_report: ExploreReport | None = None


def make_plant(spec: ScenarioSpec) -> SCMPlant:
    """Instantiate unperturbed or perturbed `SCMPlant` for `spec`."""
    if spec.use_perturbed:
        return perturbed(
            preset=spec.preset,
            seed=spec.perturb_seed,
            scale=spec.perturb_scale,
            plant_seed=spec.seed,
        )
    return SCMPlant(preset=spec.preset, seed=spec.seed)


def slice_frame_causal(f_all: TwinFrame, t_cur: int) -> TwinFrame:
    """Slice `TwinFrame` strictly causally up to discrete step `t_cur`."""
    n_cur = int(t_cur - f_all.t0 + 1)
    cmds = (
        f_all.commands[f_all.commands["t"] <= t_cur]
        if not f_all.commands.empty
        else f_all.commands
    )
    return f_all.model_copy(
        update={
            "values": f_all.values[:n_cur],
            "valid": f_all.valid[:n_cur],
            "age": f_all.age[:n_cur],
            "events": f_all.events[f_all.events["t"] <= t_cur],
            "commands": cmds,
        }
    )


def prepare_passive_base(spec: ScenarioSpec) -> PassiveBase:
    """Run passive burn-in `T`, build TwinFrame, fit RiskHead, and discover GraphEnsemble."""
    plant = make_plant(spec)
    df_tr = plant.run(spec.n_train)
    ldf_tr, edf_tr = logs_from_run(df_tr, plant.get_events(), seed=spec.seed)
    frame_tr = build_frame(ldf_tr, edf_tr)
    rh = fit_risk_head(frame_tr)
    ens = build_ensemble(frame_tr, n_members=spec.n_members, seed=spec.seed)
    return PassiveBase(
        spec=spec,
        snap_t=plant.snapshot(),
        ldf_tr=ldf_tr,
        edf_tr=edf_tr,
        frame_tr=frame_tr,
        risk_head=rh,
        ensemble=ens,
        knob_specs=plant.knob_specs(),
    )


def _collect_snaps_from_session(
    sess: LivePlantSession, plant_oracle: SCMPlant, spec: ScenarioSpec
) -> list[tuple[int, PlantSnapshot, float]]:
    snaps: list[tuple[int, PlantSnapshot, float]] = []
    for _ in range(0, spec.max_search_steps, 20):
        sess.advance(20, source="action")
        if not snaps or (sess.t - snaps[-1][0]) >= spec.eval_spacing:
            snap = sess.snapshot()
            bp_fast = plant_oracle.oracle_failure_prob(snap, [], horizon=60, n_seeds=30)
            if bp_fast >= 0.20:
                bp = plant_oracle.oracle_failure_prob(
                    snap, [], horizon=60, n_seeds=spec.oracle_n_seeds
                )
                if bp >= spec.min_p0:
                    snaps.append((int(sess.t), snap, float(bp)))
                    if len(snaps) >= spec.n_eval:
                        break
    return snaps


def prepare_condition(
    base: PassiveBase,
    condition: Literal["N", "X"],
    explore_cfg: ExploreConfig | None = None,
) -> PreparedCondition:
    """Prepare Condition N (passive only) or Condition X (+ exploration phase)."""
    spec = base.spec
    plant_eval = make_plant(spec)
    sess = LivePlantSession(
        plant_eval,
        base.snap_t,
        (base.ldf_tr, base.edf_tr),
        seed=9000 + int(spec.seed),
    )
    report: ExploreReport | None = None
    init_frame = base.frame_tr
    init_ens = base.ensemble.model_copy(deep=True)
    if condition == "X":
        ecfg = explore_cfg or ExploreConfig(horizon=spec.explore_horizon, seed=spec.seed)
        state = TwinState(
            ensemble=init_ens,
            risk_head=base.risk_head,
            knob_specs=base.knob_specs,
            policy_cfg=PolicyConfig(rule="v2", seed=spec.seed),
        )
        report = ExplorationPhase(sess, state, cfg=ecfg).run()
        init_frame = report.frame
        init_ens = report.ensemble

    snaps = _collect_snaps_from_session(sess, plant_eval, spec)
    f_all = sess.frame()
    return PreparedCondition(
        condition=condition,
        spec=spec,
        init_frame=init_frame,
        init_ensemble=init_ens,
        risk_head=base.risk_head,
        knob_specs=base.knob_specs,
        eval_frame_all=f_all,
        snaps=snaps,
        explore_report=report,
    )
