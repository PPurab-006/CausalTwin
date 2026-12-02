"""Live plant closed-loop session with independent heterogeneous log & command streams."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from causaltwin.plant.logs import SAMPLING_PERIODS, VARIABLE_SOURCES
from causaltwin.plant.scm_kernel import OBSERVED_VARS
from causaltwin.plant.scm_plant import SCMPlant
from causaltwin.types import (
    CommandEntry,
    CommandLog,
    CommandSource,
    Intervention,
    KnobSpec,
    PlantEvent,
    PlantSnapshot,
)

if TYPE_CHECKING:
    from causaltwin.ingest.grid import TwinFrame


class LivePlantSession:
    """Interactive live plant wrapper emitting heterogeneous logs & CommandLog rows.

    Causal semantics: restores an independent `SCMPlant` at `snapshot`, advances it
    step-by-step under external interventions (`source` in `{"probe", "action"}`),
    emits heterogeneous multi-rate logs via an independent RNG stream decoupled from
    plant process noise, and rebuilds `TwinFrame` strictly through `build_frame()`.
    """

    def __init__(
        self,
        plant: SCMPlant,
        snapshot: PlantSnapshot,
        base_logs: tuple[pd.DataFrame, pd.DataFrame] | pd.DataFrame,
        seed: int = 9001,
        base_events: pd.DataFrame | None = None,
        base_commands: CommandLog | pd.DataFrame | None = None,
        missing_rate: float = 0.04,
        jitter_std: float = 0.08,
    ) -> None:
        self._plant = SCMPlant(preset=plant.preset, seed=snapshot.seed, config=plant.config)
        self._plant.restore(snapshot)
        self._log_rng = np.random.default_rng(seed)
        self.missing_rate = float(missing_rate)
        self.jitter_std = float(jitter_std)

        if isinstance(base_logs, tuple):
            long_df, ev_df = base_logs
        else:
            long_df = base_logs
            if base_events is not None:
                ev_df = base_events
            else:
                ev_df = pd.DataFrame(
                    [
                        {"t": int(ev.t), "event_type": ev.event_type, "payload": dict(ev.payload)}
                        for ev in snapshot.events
                    ],
                    columns=["t", "event_type", "payload"],
                )
        self._base_long = long_df.copy().reset_index(drop=True)
        self._base_events = ev_df.copy().reset_index(drop=True)
        self._new_log_rows: list[dict[str, Any]] = []
        self._new_event_rows: list[dict[str, Any]] = []
        self._ev_cursor = len(self._plant.get_events())

        if isinstance(base_commands, CommandLog):
            self.command_log = CommandLog(entries=[e.model_copy() for e in base_commands.entries])
        elif isinstance(base_commands, pd.DataFrame) and not base_commands.empty:
            entries = [
                CommandEntry(
                    t=int(r.t),
                    knob=str(r.knob),
                    value=float(r.value),
                    kind=str(r.kind),  # type: ignore[arg-type]
                    source=str(r.source),  # type: ignore[arg-type]
                )
                for r in base_commands.itertuples(index=False)
            ]
            self.command_log = CommandLog(entries=entries)
        else:
            self.command_log = CommandLog()

    @property
    def t(self) -> int:
        """Current discrete plant step."""
        return self._plant._t

    def knob_specs(self) -> dict[str, KnobSpec]:
        """Return plant knob specifications."""
        return self._plant.knob_specs()

    def snapshot(self) -> PlantSnapshot:
        """Capture deterministic plant snapshot at current time `t`."""
        return self._plant.snapshot()

    def advance(
        self,
        n_steps: int,
        commands: Sequence[Intervention] = (),
        source: CommandSource = "action",
    ) -> tuple[pd.DataFrame, list[PlantEvent]]:
        """Advance live plant `n_steps` under `commands`; returns new log rows & events."""
        if n_steps <= 0:
            raise ValueError("n_steps must be positive")
        step_rows: list[dict[str, Any]] = []
        step_events: list[PlantEvent] = []

        for k in range(n_steps):
            step_ivs: list[Intervention] = []
            next_t = self._plant._t + 1
            for iv in commands:
                if iv.start <= k < iv.start + iv.duration:
                    step_ivs.append(
                        Intervention(
                            target=iv.target,
                            kind=iv.kind,
                            value=float(iv.value),
                            start=0,
                            duration=1,
                        )
                    )
                    self.command_log.append(
                        CommandEntry(
                            t=next_t,
                            knob=iv.target,
                            value=float(iv.value),
                            kind=iv.kind,
                            source=source,
                        )
                    )
            obs = self._plant.step(step_ivs)
            cur_t = self._plant._t
            for var in OBSERVED_VARS:
                period = SAMPLING_PERIODS[var]
                if cur_t % period != 0:
                    continue
                jit = (
                    float(self._log_rng.normal(0.0, self.jitter_std))
                    if self.jitter_std > 0
                    else 0.0
                )
                t_jit = float(max(0.0, round(float(cur_t) + jit, 3)))
                is_miss = bool(self._log_rng.random() < self.missing_rate)
                val = float("nan") if is_miss else float(obs[var])
                row = {"t": t_jit, "var": var, "value": val, "source": VARIABLE_SOURCES[var]}
                step_rows.append(row)
                self._new_log_rows.append(row)

            all_evs = self._plant.get_events()
            if len(all_evs) > self._ev_cursor:
                for ev in all_evs[self._ev_cursor :]:
                    step_events.append(ev)
                    self._new_event_rows.append(
                        {"t": int(ev.t), "event_type": ev.event_type, "payload": dict(ev.payload)}
                    )
                self._ev_cursor = len(all_evs)

        return pd.DataFrame(step_rows, columns=["t", "var", "value", "source"]), step_events

    def frame(self) -> TwinFrame:
        """Rebuild aligned `TwinFrame` through `build_frame()` from all logs and commands."""
        from causaltwin.ingest.grid import build_frame

        if self._new_log_rows:
            new_l = pd.DataFrame(self._new_log_rows, columns=["t", "var", "value", "source"])
            long_all = pd.concat([self._base_long, new_l], ignore_index=True)
        else:
            long_all = self._base_long
        if self._new_event_rows:
            new_e = pd.DataFrame(self._new_event_rows, columns=["t", "event_type", "payload"])
            ev_all = pd.concat([self._base_events, new_e], ignore_index=True)
        else:
            ev_all = self._base_events
        return build_frame(long_all, ev_all, step=1, commands_df=self.command_log)
