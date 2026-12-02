"""Tests for telemetry logging, hardware probing, and core type contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from causaltwin.telemetry import (
    log_llm_usage,
    probe_hardware,
    summarize_telemetry,
    telemetry_span,
    timed,
)
from causaltwin.types import Intervention, KnobSpec


def test_telemetry_span_decorator_and_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify span context manager, decorator, LLM usage logger, and summary output."""
    with telemetry_span("plant", "init_rollout", extra={"n_seeds": 200}, log_dir=tmp_path) as ctx:
        ctx["horizon"] = 60

    @timed("plant", "custom_op", log_dir=tmp_path)
    def _work(x: int) -> int:
        return x * 2

    assert _work(21) == 42
    log_llm_usage(
        "gemini-test",
        "scen-001",
        prompt_tokens=120,
        completion_tokens=45,
        latency_ms=85.5,
        log_dir=tmp_path,
    )

    spans = [json.loads(line) for line in (tmp_path / "spans.jsonl").read_text().splitlines()]
    assert len(spans) == 2
    assert spans[0]["stage"] == "plant"
    assert spans[0]["name"] == "init_rollout"
    assert spans[0]["extra"]["horizon"] == 60
    assert spans[1]["name"] == "custom_op"

    summary = summarize_telemetry(log_dir=tmp_path, print_summary=True)
    out = capsys.readouterr().out
    assert "plant" in summary["stages"]
    assert summary["tokens_per_scenario"]["scen-001"]["total_tokens"] == 165
    assert "Telemetry Summary" in out
    assert "scen-001" in out


def test_hardware_probe() -> None:
    """Verify hardware probe returns valid CPU/RAM and GPU fields."""
    hw = probe_hardware()
    assert hw["accelerator"] in {"nvidia", "rocm", "cpu"}
    assert hw["ram_total_mb"] > 0
    assert hw["cpu_count_logical"] >= 1


def test_type_validation() -> None:
    """Verify KnobSpec and Intervention Pydantic validation."""
    spec = KnobSpec(name="temp_sp", min=55, max=90, safe_min=65, safe_max=80, unit_cost=1.0)
    assert spec.actionable is True
    with pytest.raises(ValueError):
        KnobSpec(name="bad", min=10, max=5, safe_min=6, safe_max=8, unit_cost=1.0)
    iv = Intervention(target="temp_sp", kind="delta", value=-3.0, start=5, duration=20)
    assert iv.kind == "delta"
