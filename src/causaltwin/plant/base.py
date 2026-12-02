"""Abstract Plant interface for CausalTwin ground-truth simulators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import pandas as pd

from causaltwin.types import (
    CausalGraph,
    Intervention,
    KnobSpec,
    PlantEvent,
    PlantSnapshot,
    RolloutResult,
)


class Plant(ABC):
    """Abstract causal plant simulator supporting counterfactual rollouts.

    Causal semantics: exposes only observed variables in step/run outputs while
    maintaining latent confounders and failure mechanisms internally, and supports
    exact state snapshotting and common-random-numbers do() evaluation.
    """

    @abstractmethod
    def knob_specs(self) -> dict[str, KnobSpec]:
        """Return specifications for all plant control knobs."""

    @abstractmethod
    def observed_vars(self) -> list[str]:
        """Return names of all observed variables (knobs + sensors)."""

    @abstractmethod
    def sensor_vars(self) -> list[str]:
        """Return names of observed sensor variables."""

    @abstractmethod
    def knob_vars(self) -> list[str]:
        """Return names of observed knob variables."""

    @abstractmethod
    def snapshot(self) -> PlantSnapshot:
        """Capture full Markov state including RNG state for exact restore."""

    @abstractmethod
    def restore(self, snap: PlantSnapshot) -> None:
        """Restore full Markov state including RNG state from a snapshot."""

    @abstractmethod
    def step(self, interventions: Sequence[Intervention] | None = None) -> dict[str, float]:
        """Advance plant by 1 discrete step (1 minute) and return observed state."""

    @abstractmethod
    def run(
        self,
        n_steps: int,
        interventions: Sequence[Intervention] | None = None,
    ) -> pd.DataFrame:
        """Run plant for n_steps and return DataFrame of observed variables."""

    @abstractmethod
    def get_events(self) -> list[PlantEvent]:
        """Return observable plant events recorded since initialization/restore."""

    @abstractmethod
    def rollout_batch(
        self,
        snap: PlantSnapshot,
        interventions: Sequence[Intervention],
        horizon: int = 60,
        n_seeds: int = 200,
    ) -> RolloutResult:
        """Vectorized counterfactual rollout from snap using common random numbers."""

    @abstractmethod
    def oracle_failure_prob(
        self,
        snap: PlantSnapshot,
        interventions: Sequence[Intervention],
        horizon: int = 60,
        n_seeds: int = 200,
    ) -> float:
        """Estimate Monte Carlo ground-truth failure probability over horizon."""

    @abstractmethod
    def true_graph(self) -> CausalGraph:
        """Return the ground-truth lagged causal graph matching the SCM equations."""
