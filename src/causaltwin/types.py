"""Core domain types and causal data contracts for CausalTwin."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

InterventionKind = Literal["override", "delta", "setpoint"]
CommandSource = Literal["probe", "action"]
PresetName = Literal["easy", "medium", "hard"]
EventType = Literal["maintenance", "alarm_high_temp", "operator_action", "failure"]


class KnobSpec(BaseModel):
    """Specification of an actionable or controller-managed plant knob.

    Causal semantics: defines physical bounds, safe operating envelope,
    throughput/control unit cost for cost-weighted intervention optimization,
    and whether the variable can be directly modified by an external operator.
    """

    name: str
    min: float
    max: float
    safe_min: float
    safe_max: float
    unit_cost: float = Field(ge=0.0)
    actionable: bool = True

    @model_validator(mode="after")
    def _validate_bounds(self) -> KnobSpec:
        if self.min > self.max:
            raise ValueError(f"Knob {self.name}: min ({self.min}) > max ({self.max})")
        if self.safe_min < self.min or self.safe_max > self.max or self.safe_min > self.safe_max:
            raise ValueError(
                f"Knob {self.name}: invalid safe range [{self.safe_min}, {self.safe_max}] "
                f"within [{self.min}, {self.max}]"
            )
        return self


class Intervention(BaseModel):
    """A structural do-operator intervention applied to a plant variable.

    Causal semantics: represents do(target) over discrete steps
    [start, start + duration) relative to the rollout or run origin.
    - 'override': severs incoming policy/controller parents and clamps target to value.
    - 'delta': adds value to the policy/controller output before physical clipping.
    - 'setpoint': updates the target's controller/policy reference to value.
    """

    target: str
    kind: InterventionKind
    value: float
    start: int = Field(default=0, ge=0)
    duration: int = Field(default=1, ge=0)


class CausalEdge(BaseModel):
    """A directed lagged structural edge in the ground-truth SCM.

    Causal semantics: source[t - lag] -> target[t] with declared sign (+1 or -1)
    and structural linear/threshold sensitivity coefficient. Edges touching or
    mediated by unobserved confounders/latent wear/stress carry hidden_mediated=True.
    """

    source: str
    target: str
    lag: int = Field(ge=1)
    sign: Literal[-1, 1]
    coefficient: float
    hidden_mediated: bool = False


class CausalGraph(BaseModel):
    """Ground-truth lagged causal graph exposed by a Plant simulator.

    Causal semantics: encodes every structural parent-child relation across
    observed knobs/sensors and latent states so downstream discovery and
    intervention verification can evaluate structural faithfulness.
    """

    nodes: list[str]
    observed_nodes: list[str]
    hidden_nodes: list[str]
    edges: list[CausalEdge]

    def edges_to(self, target: str) -> list[CausalEdge]:
        """Return all incoming structural edges into target."""
        return [e for e in self.edges if e.target == target]

    def edges_from(self, source: str) -> list[CausalEdge]:
        """Return all outgoing structural edges from source."""
        return [e for e in self.edges if e.source == source]

    def to_adjacency(self) -> dict[tuple[str, str, int], float]:
        """Map (source, target, lag) -> signed structural coefficient."""
        return {(e.source, e.target, e.lag): float(e.coefficient) for e in self.edges}


class PlantEvent(BaseModel):
    """Discrete observable plant event (maintenance, alarm, action, failure).

    Causal semantics: records endogenous regime shifts and alarms without
    leaking hidden latent variables into observed event payloads.
    """

    t: int = Field(ge=0)
    event_type: EventType
    payload: dict[str, Any] = Field(default_factory=dict)


class PlantSnapshot(BaseModel):
    """Full Markov state snapshot enabling exact deterministic restore and CRN.

    Causal semantics: captures all lagged state histories (observed and latent),
    controller integrator state, event clock, and RNG bit-generator state so
    counterfactual rollouts branch identically from the same state and noise.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    preset: PresetName
    t: int
    seed: int
    history: dict[str, list[float]]
    coolant_integral: float
    last_feed_action: float
    last_fan_action: float
    rng_state: dict[str, Any]
    events: list[PlantEvent] = Field(default_factory=list)


class RolloutResult(BaseModel):
    """Vectorized counterfactual Monte Carlo rollout output over n_seeds.

    Causal semantics: contains future trajectories of observed variables only
    under a common-random-numbers noise stream, plus binary failure indicators
    and failure steps within the horizon.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    horizon: int
    n_seeds: int
    trajectories: dict[str, np.ndarray]
    failed: np.ndarray
    failure_step: np.ndarray
    failure_prob: float


COMMAND_LOG_COLUMNS: tuple[str, ...] = ("t", "knob", "value", "kind", "source")


class CommandEntry(BaseModel):
    """Exogenous intervention command issued by the twin (`probe` or `action`)."""

    t: int = Field(ge=0)
    knob: str
    value: float
    kind: InterventionKind
    source: CommandSource


class CommandLog(BaseModel):
    """Append-only log of exogenous commands issued to a live plant session."""

    entries: list[CommandEntry] = Field(default_factory=list)

    def append(self, entry: CommandEntry) -> None:
        """Append a single command entry."""
        self.entries.append(entry)

    def extend(self, items: list[CommandEntry]) -> None:
        """Extend the command log with multiple entries."""
        self.entries.extend(items)

    def to_dataframe(self) -> pd.DataFrame:
        """Return commands as a DataFrame `[t, knob, value, kind, source]`."""
        if not self.entries:
            return pd.DataFrame(columns=list(COMMAND_LOG_COLUMNS))
        return pd.DataFrame(
            [e.model_dump() for e in self.entries], columns=list(COMMAND_LOG_COLUMNS)
        )
