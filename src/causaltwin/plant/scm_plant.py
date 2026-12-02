"""Structural Causal Model (SCM) plant simulator with vectorized CRN rollouts."""

from __future__ import annotations

import copy
from collections.abc import Sequence

import numpy as np
import pandas as pd

from causaltwin.plant.base import Plant
from causaltwin.plant.presets import DEFAULT_KNOB_SPECS, PlantConfig, get_preset_config
from causaltwin.plant.scm_kernel import (
    ALL_VARS,
    HIDDEN_VARS,
    KNOB_VARS,
    MAX_LAG,
    N_NOISE,
    OBSERVED_VARS,
    SENSOR_VARS,
    advance_scm_batch,
    build_true_graph,
)
from causaltwin.types import (
    CausalGraph,
    Intervention,
    KnobSpec,
    PlantEvent,
    PlantSnapshot,
    PresetName,
    RolloutResult,
)

__all__ = ["ALL_VARS", "HIDDEN_VARS", "KNOB_VARS", "OBSERVED_VARS", "SENSOR_VARS", "SCMPlant"]


class SCMPlant(Plant):
    """Discrete-time (1 step = 1 min) SCM plant with hidden confounders and feedback.

    Causal semantics:
    - Hidden `ambient_load` confounds `inlet_temp` and `feed_rate` (except `easy`).
    - `coolant_flow` forms a PI feedback loop with `temp_core` vs `temp_sp`.
    - `aux_fan` reacts to high `temp_core` but has zero true causal effect (decoy).
    - Latent `wear` and `stress` accumulate under high `temp_core` and `feed_rate`,
      triggering observable `failure` events when `stress >= 1.0`.
    """

    def __init__(
        self,
        preset: PresetName = "medium",
        seed: int = 42,
        config: PlantConfig | None = None,
    ) -> None:
        self.config: PlantConfig = config if config is not None else get_preset_config(preset)
        self.preset: PresetName = self.config.preset
        self.seed: int = int(seed)
        self._rng: np.random.Generator = np.random.default_rng(self.seed)
        self._knobs: dict[str, KnobSpec] = dict(DEFAULT_KNOB_SPECS)
        self._t: int = 0
        self._coolant_integral: float = 0.0
        self._history: dict[str, np.ndarray] = self._init_history()
        self._last_feed_action: float = self.config.feed_base
        self._last_fan_action: float = self.config.fan_base
        self._events: list[PlantEvent] = []

    def _init_history(self) -> dict[str, np.ndarray]:
        c = self.config
        num = c.c_feed_fouling * c.feed_base - c.fouling_clean
        fouling_ss = max(0.0, num / (1.0 - c.phi_fouling))
        init_vals = {
            "ambient_load": 0.0,
            "wear": 0.05,
            "stress": 0.05,
            "temp_sp": c.temp_sp_nominal,
            "coolant_flow": c.coolant_base,
            "feed_rate": c.feed_base,
            "aux_fan": c.fan_base,
            "inlet_temp": c.inlet_base,
            "temp_core": c.temp_sp_nominal + 1.0,
            "pressure": c.pressure_base,
            "vibration": c.vib_base,
            "motor_current": c.curr_base,
            "outlet_flow": c.outlet_base,
            "fouling_idx": fouling_ss,
        }
        return {k: np.full(MAX_LAG, float(v), dtype=np.float64) for k, v in init_vals.items()}

    def knob_specs(self) -> dict[str, KnobSpec]:
        return dict(self._knobs)

    def observed_vars(self) -> list[str]:
        return list(OBSERVED_VARS)

    def sensor_vars(self) -> list[str]:
        return list(SENSOR_VARS)

    def knob_vars(self) -> list[str]:
        return list(KNOB_VARS)

    def get_events(self) -> list[PlantEvent]:
        return list(self._events)

    def snapshot(self) -> PlantSnapshot:
        return PlantSnapshot(
            preset=self.preset,
            t=self._t,
            seed=self.seed,
            history={k: v.tolist() for k, v in self._history.items()},
            coolant_integral=float(self._coolant_integral),
            last_feed_action=float(self._last_feed_action),
            last_fan_action=float(self._last_fan_action),
            rng_state=copy.deepcopy(self._rng.bit_generator.state),
            events=[ev.model_copy(deep=True) for ev in self._events],
        )

    def restore(self, snap: PlantSnapshot) -> None:
        self.preset = snap.preset
        self._t = int(snap.t)
        self.seed = int(snap.seed)
        self._history = {k: np.asarray(v, dtype=np.float64).copy() for k, v in snap.history.items()}
        self._coolant_integral = float(snap.coolant_integral)
        self._last_feed_action = float(snap.last_feed_action)
        self._last_fan_action = float(snap.last_fan_action)
        self._rng = np.random.default_rng()
        self._rng.bit_generator.state = copy.deepcopy(snap.rng_state)
        self._events = [ev.model_copy(deep=True) for ev in snap.events]

    def _active_interventions(
        self, interventions: Sequence[Intervention] | None, step_offset: int
    ) -> dict[str, tuple[str, float]]:
        active: dict[str, tuple[str, float]] = {}
        if not interventions:
            return active
        for iv in interventions:
            if iv.start <= step_offset < iv.start + iv.duration:
                if iv.target not in self._knobs:
                    raise ValueError(f"Unknown intervention target '{iv.target}'")
                active[iv.target] = (iv.kind, float(iv.value))
        return active

    def step(self, interventions: Sequence[Intervention] | None = None) -> dict[str, float]:
        """Advance 1 minute; returns observed variables only (never hidden states)."""
        batch_hist = {k: v.reshape(1, MAX_LAG) for k, v in self._history.items()}
        noise = self._rng.standard_normal((1, N_NOISE))
        active = self._active_interventions(interventions, 0)
        self._t += 1
        new_int, failed_arr, maint_arr = advance_scm_batch(
            self.config,
            self._knobs,
            batch_hist,
            np.array([self._coolant_integral]),
            self._t,
            noise,
            active,
        )
        self._coolant_integral = float(new_int[0])
        for k, arr in batch_hist.items():
            self._history[k] = arr[0]

        obs = {k: float(self._history[k][0]) for k in OBSERVED_VARS}
        self._record_events(obs, bool(failed_arr[0]), bool(maint_arr[0]), active)
        return obs

    def _record_events(
        self,
        obs: dict[str, float],
        failed: bool,
        maint: bool,
        active: dict[str, tuple[str, float]],
    ) -> None:
        c = self.config
        for var, attr in (("feed_rate", "_last_feed_action"), ("aux_fan", "_last_fan_action")):
            if var not in active and abs(obs[var] - getattr(self, attr)) >= c.action_event_delta:
                self._events.append(
                    PlantEvent(
                        t=self._t,
                        event_type="operator_action",
                        payload={"var": var, "value": round(obs[var], 3)},
                    )
                )
                setattr(self, attr, obs[var])
        if obs["temp_core"] >= c.alarm_high_temp:
            self._events.append(
                PlantEvent(
                    t=self._t,
                    event_type="alarm_high_temp",
                    payload={"temp_core": round(obs["temp_core"], 3), "limit": c.alarm_high_temp},
                )
            )
        if maint:
            self._events.append(
                PlantEvent(t=self._t, event_type="maintenance", payload={"kind": "scheduled_pm"})
            )
        if failed:
            self._events.append(
                PlantEvent(
                    t=self._t,
                    event_type="failure",
                    payload={"temp_core": round(obs["temp_core"], 3)},
                )
            )

    def run(
        self,
        n_steps: int,
        interventions: Sequence[Intervention] | None = None,
    ) -> pd.DataFrame:
        """Run n_steps and return DataFrame of observed vars + t + failure_event."""
        rows: list[dict[str, float | int | bool]] = []
        for k in range(n_steps):
            step_ivs = [
                Intervention(
                    target=iv.target,
                    kind=iv.kind,
                    value=iv.value,
                    start=0 if iv.start <= k < iv.start + iv.duration else 1,
                    duration=1,
                )
                for iv in (interventions or ())
            ]
            pre_fail_count = sum(1 for e in self._events if e.event_type == "failure")
            obs = self.step(step_ivs)
            post_fail_count = sum(1 for e in self._events if e.event_type == "failure")
            row: dict[str, float | int | bool] = {"t": self._t}
            row.update(obs)
            row["failure_event"] = post_fail_count > pre_fail_count
            rows.append(row)
        return pd.DataFrame(rows)

    def rollout_batch(
        self,
        snap: PlantSnapshot,
        interventions: Sequence[Intervention],
        horizon: int = 60,
        n_seeds: int = 200,
    ) -> RolloutResult:
        """Vectorized counterfactual rollout using Common Random Numbers (CRN)."""
        if horizon <= 0 or n_seeds <= 0:
            raise ValueError("horizon and n_seeds must be positive")
        rng0 = np.random.default_rng()
        rng0.bit_generator.state = copy.deepcopy(snap.rng_state)
        noise = np.empty((horizon, n_seeds, N_NOISE), dtype=np.float64)
        for k in range(horizon):
            noise[k, 0, :] = rng0.standard_normal(N_NOISE)
        if n_seeds > 1:
            batch_rng = np.random.default_rng(np.random.SeedSequence([snap.seed, snap.t]))
            noise[:, 1:, :] = batch_rng.standard_normal((horizon, n_seeds - 1, N_NOISE))

        hist = {
            name: np.broadcast_to(np.asarray(vals, dtype=np.float64), (n_seeds, MAX_LAG)).copy()
            for name, vals in snap.history.items()
        }
        coolant_int = np.full(n_seeds, float(snap.coolant_integral), dtype=np.float64)
        trajs = {name: np.empty((n_seeds, horizon), dtype=np.float64) for name in OBSERVED_VARS}
        failed_any = np.zeros(n_seeds, dtype=bool)
        failure_step = np.full(n_seeds, -1, dtype=np.int32)

        for k in range(horizon):
            active = self._active_interventions(interventions, k)
            coolant_int, failed_now, _ = advance_scm_batch(
                self.config, self._knobs, hist, coolant_int, snap.t + k + 1, noise[k], active
            )
            failure_step = np.where(failed_now & (~failed_any), k + 1, failure_step)
            failed_any |= failed_now
            for name in OBSERVED_VARS:
                trajs[name][:, k] = hist[name][:, 0]

        return RolloutResult(
            horizon=horizon,
            n_seeds=n_seeds,
            trajectories=trajs,
            failed=failed_any,
            failure_step=failure_step,
            failure_prob=float(np.mean(failed_any)),
        )

    def oracle_failure_prob(
        self,
        snap: PlantSnapshot,
        interventions: Sequence[Intervention],
        horizon: int = 60,
        n_seeds: int = 200,
    ) -> float:
        """Monte Carlo ground-truth failure probability over horizon."""
        res = self.rollout_batch(snap, interventions, horizon=horizon, n_seeds=n_seeds)
        return res.failure_prob

    def true_graph(self) -> CausalGraph:
        """Return exact lagged causal graph matching the structural equations."""
        return build_true_graph(self.config)
