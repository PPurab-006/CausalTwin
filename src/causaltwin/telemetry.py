"""Telemetry logging, hardware probing, and summary reporting for CausalTwin."""

from __future__ import annotations

import functools
import json
import os
import subprocess
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

import numpy as np
import psutil

P = ParamSpec("P")
R = TypeVar("R")

DEFAULT_TELEMETRY_DIR = Path("telemetry")
SPANS_FILENAME = "spans.jsonl"
LLM_FILENAME = "llm_usage.jsonl"


def _resolve_telemetry_dir(log_dir: Path | str | None = None) -> Path:
    if log_dir is not None:
        return Path(log_dir)
    env_dir = os.environ.get("CAUSALTWIN_TELEMETRY_DIR")
    return Path(env_dir) if env_dir else DEFAULT_TELEMETRY_DIR


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=str) + "\n")


@contextmanager
def telemetry_span(
    stage: str,
    name: str,
    extra: dict[str, Any] | None = None,
    log_dir: Path | str | None = None,
) -> Iterator[dict[str, Any]]:
    """Context manager logging {ts, stage, name, duration_ms, extra} to JSONL.

    Causal semantics: purely observational runtime instrumentation; never mutates
    simulator RNG state or causal trajectories.
    """
    extra_payload: dict[str, Any] = dict(extra) if extra is not None else {}
    start_ns = time.perf_counter_ns()
    try:
        yield extra_payload
    finally:
        duration_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "stage": stage,
            "name": name,
            "duration_ms": round(duration_ms, 4),
            "extra": extra_payload,
        }
        _append_jsonl(_resolve_telemetry_dir(log_dir) / SPANS_FILENAME, record)


def timed(
    stage: str,
    name: str | None = None,
    extra: dict[str, Any] | None = None,
    log_dir: Path | str | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator logging function execution latency as a telemetry span."""

    def decorator(fn: Callable[P, R]) -> Callable[P, R]:
        span_name = name or fn.__name__

        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            with telemetry_span(stage=stage, name=span_name, extra=extra, log_dir=log_dir):
                return fn(*args, **kwargs)

        return wrapper

    return decorator


def log_llm_usage(
    model: str,
    scenario_id: str,
    prompt_tokens: int,
    completion_tokens: int,
    latency_ms: float,
    log_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Append an LLM token and latency record to telemetry JSONL."""
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "scenario_id": scenario_id,
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "total_tokens": int(prompt_tokens) + int(completion_tokens),
        "latency_ms": round(float(latency_ms), 4),
    }
    _append_jsonl(_resolve_telemetry_dir(log_dir) / LLM_FILENAME, record)
    return record


def _probe_nvidia() -> dict[str, Any] | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    first_line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 3:
        return None
    try:
        vram_total = float(parts[1])
        vram_used = float(parts[2])
    except ValueError:
        return None
    return {
        "accelerator": "nvidia",
        "gpu_name": parts[0],
        "vram_total_mb": round(vram_total, 2),
        "vram_used_mb": round(vram_used, 2),
    }


def _probe_rocm() -> dict[str, Any] | None:
    try:
        proc = subprocess.run(
            ["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        data = json.loads(proc.stdout)
        first_card = next(iter(data.values()))
        total_bytes = float(first_card.get("VRAM Total Memory (B)", 0.0))
        used_bytes = float(first_card.get("VRAM Total Used Memory (B)", 0.0))
        gpu_name = str(first_card.get("Card series", first_card.get("Card model", "AMD GPU")))
        return {
            "accelerator": "rocm",
            "gpu_name": gpu_name,
            "vram_total_mb": round(total_bytes / (1024.0 * 1024.0), 2),
            "vram_used_mb": round(used_bytes / (1024.0 * 1024.0), 2),
        }
    except (ValueError, StopIteration, AttributeError, TypeError):
        return None


def probe_hardware() -> dict[str, Any]:
    """Probe GPU via nvidia-smi -> rocm-smi -> CPU+RAM fallback via psutil."""
    vm = psutil.virtual_memory()
    cpu_info: dict[str, Any] = {
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "ram_total_mb": round(vm.total / (1024.0 * 1024.0), 2),
        "ram_used_mb": round(vm.used / (1024.0 * 1024.0), 2),
    }
    gpu_info = _probe_nvidia() or _probe_rocm()
    if gpu_info is not None:
        return {**gpu_info, **cpu_info}
    return {
        "accelerator": "cpu",
        "gpu_name": "CPU-only (no GPU)",
        "vram_total_mb": 0.0,
        "vram_used_mb": 0.0,
        **cpu_info,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def summarize_telemetry(
    log_dir: Path | str | None = None,
    *,
    print_summary: bool = True,
) -> dict[str, Any]:
    """Compute and optionally print per-stage latency, LLM tokens, and GPU+VRAM."""
    resolved = _resolve_telemetry_dir(log_dir)
    spans = _read_jsonl(resolved / SPANS_FILENAME)
    llm_rows = _read_jsonl(resolved / LLM_FILENAME)

    by_stage: dict[str, list[float]] = defaultdict(list)
    total_ms = 0.0
    for row in spans:
        dur = float(row.get("duration_ms", 0.0))
        by_stage[str(row.get("stage", "unknown"))].append(dur)
        total_ms += dur

    stage_stats: dict[str, dict[str, float | int]] = {}
    for stage, vals in sorted(by_stage.items()):
        arr = np.asarray(vals, dtype=float)
        stage_stats[stage] = {
            "count": int(arr.size),
            "mean_ms": round(float(np.mean(arr)), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "total_ms": round(float(np.sum(arr)), 4),
        }

    tokens_by_scenario: dict[str, dict[str, int]] = {}
    for row in llm_rows:
        sid = str(row.get("scenario_id", "unknown"))
        bucket = tokens_by_scenario.setdefault(
            sid, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0}
        )
        bucket["prompt_tokens"] += int(row.get("prompt_tokens", 0))
        bucket["completion_tokens"] += int(row.get("completion_tokens", 0))
        bucket["total_tokens"] += int(row.get("total_tokens", 0))
        bucket["calls"] += 1

    hw = probe_hardware()
    summary = {
        "stages": stage_stats,
        "end_to_end_ms": round(total_ms, 4),
        "tokens_per_scenario": tokens_by_scenario,
        "hardware": hw,
    }

    if print_summary:
        print("=== Telemetry Summary ===")
        if stage_stats:
            for stage, st in stage_stats.items():
                print(
                    f"  stage={stage:<14} n={st['count']:<4} "
                    f"mean={st['mean_ms']:.3f}ms  p95={st['p95_ms']:.3f}ms"
                )
        else:
            print("  No span records logged yet.")
        print(f"  end_to_end_latency_ms = {summary['end_to_end_ms']:.3f}ms")
        if tokens_by_scenario:
            for sid, tok in tokens_by_scenario.items():
                print(
                    f"  scenario={sid}: prompt={tok['prompt_tokens']} "
                    f"completion={tok['completion_tokens']} total={tok['total_tokens']}"
                )
        else:
            print("  tokens_per_scenario = none (no LLM calls in Batch 1)")
        print(
            f"  hardware = {hw['gpu_name']} | VRAM {hw['vram_used_mb']:.0f}/"
            f"{hw['vram_total_mb']:.0f} MB | RAM {hw['ram_used_mb']:.0f}/"
            f"{hw['ram_total_mb']:.0f} MB ({hw['accelerator']})"
        )
    return summary
