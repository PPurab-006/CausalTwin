"""Versioned closed-loop EpisodeTrace artifact schema for B5 narration and B6 UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from causaltwin.twin.policy import Decision
from causaltwin.types import CommandEntry

EpisodeEventKind = Literal["decide", "probe_plan", "probe_exec", "update", "action"]
EpisodeFinalStatus = Literal["ACTED", "NO_ACTION_NEEDED", "ESCALATED"]


class EpisodeEvent(BaseModel):
    """Single chronological event inside a closed-loop twin episode."""

    step_index: int = Field(ge=0)
    t: int = Field(ge=0)
    kind: EpisodeEventKind
    summary: str
    reasons: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class EpisodeTrace(BaseModel):
    """Stable JSON-serializable trace of decide -> probe -> update -> decide cycles."""

    schema_version: str = "1.0"
    t0: int
    t_end: int
    preset: str = "unknown"
    seed: int = 0
    events: list[EpisodeEvent] = Field(default_factory=list)
    commands: list[CommandEntry] = Field(default_factory=list)
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)
    final_status: EpisodeFinalStatus
    final_decision: Decision
    probes_executed: int = 0
    probes_aborted: int = 0
    summary_reasons: list[str] = Field(default_factory=list)

    def to_json(self, indent: int = 2) -> str:
        """Serialize episode trace cleanly to JSON."""
        return self.model_dump_json(indent=indent)

    def save(self, path: Path | str) -> None:
        """Save EpisodeTrace JSON to disk."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> EpisodeTrace:
        """Load EpisodeTrace JSON from disk."""
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
