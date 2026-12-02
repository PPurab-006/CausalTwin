"""Unit tests for narrator FactPack, numeric/variable audit, LLM retries, and core safety."""

from __future__ import annotations

import ast
import os
from pathlib import Path

from causaltwin.narrate import LLMNarrator, TemplateNarrator, audit_narration, build_facts
from causaltwin.twin import Decision, EpisodeEvent, EpisodeTrace
from causaltwin.types import CommandEntry, Intervention


def _sample_trace() -> EpisodeTrace:
    dec = Decision(
        status="RECOMMEND",
        action=Intervention(target="temp_sp", kind="override", value=69.0, start=0, duration=60),
        expected_risk_before=0.450,
        expected_risk_after=0.220,
        risk_after_q80=0.290,
        agreement=0.80,
        cost=4.50,
        robust_benefit_q20=0.140,
        harm_prob=0.000,
        partial=True,
        ranked_alternatives=[
            {"target": "temp_sp", "value": 69.0, "duration": 60, "cost": 4.5, "risk_after": 0.22}
        ],
        reasons=["mitigates but cannot reach target"],
        unidentified_knobs=[],
        contested_edges=[{"edge": "aux_fan->temp_core"}],
    )
    return EpisodeTrace(
        t0=10000,
        t_end=10920,
        preset="medium",
        seed=42,
        events=[
            EpisodeEvent(
                step_index=0, t=10021, kind="probe_exec",
                summary="Explore temp_sp", details={"knob": "temp_sp"},
            )
        ],
        commands=[
            CommandEntry(t=10001, knob="temp_sp", value=69.0, kind="override", source="probe")
        ],
        final_status="ACTED",
        final_decision=dec,
        probes_executed=1,
        probes_aborted=0,
    )


def test_template_narrator_and_facts_grounding() -> None:
    """FactPack extracts grounded numbers & TemplateNarrator passes audit cleanly."""
    tr = _sample_trace()
    sb = {
        "policy": "Twin-v2",
        "mean_benefit": 0.28,
        "benefit_ci_lo": 0.188,
        "benefit_ci_hi": 0.381,
        "harm_rate": 0.0,
    }
    pack = build_facts(tr, tr.final_decision, sb)
    assert any(f.id == "F6" and "K6" in f.text for f in pack.facts)
    res = TemplateNarrator().narrate(pack)
    assert res.audit.passed and res.audit.status == "VERIFIED"
    assert "[F1]" in res.text and "[F6]" in res.text


def test_audit_rejects_fabricated_numbers_and_unknown_vars() -> None:
    """Audit catches ungrounded numbers and domain variables omitted from facts."""
    tr = _sample_trace()
    pack = build_facts(tr, tr.final_decision)
    bad_num = audit_narration("Set temp_sp to 69.0 dropping risk by 0.876 [F2].", pack)
    assert not bad_num.passed and "0.876" in bad_num.unmatched_numbers

    bad_var = audit_narration("Lower temp_sp because fouling_idx spiked [F2].", pack)
    assert not bad_var.passed and "fouling_idx" in bad_var.unknown_vars


def test_llm_narrator_retry_fallback_cache_and_no_key_leak(tmp_path: Path) -> None:
    """Injected fake provider verifies retry, fallback, caching, no-key routing & key secrecy."""
    tr = _sample_trace()
    secret = "sk-ant-SECRET-TEST-KEY-987654"
    prev = os.environ.get("ANTHROPIC_API_KEY")

    # 1. No API key & no provider -> template narrator, zero network
    os.environ.pop("ANTHROPIC_API_KEY", None)
    try:
        t_nar = LLMNarrator(log_dir=tmp_path / "t1")
        r0 = t_nar.narrate(tr, scenario_id="no_key_sc")
        assert r0.mode == "template" and r0.audit.passed

        # 2. Fake provider: fails attempt 1 (fabricated number), succeeds attempt 2 (retry)
        calls: list[str] = []

        def retry_provider(_sys: str, user: str, _model: str) -> tuple[str, int, int]:
            calls.append(user)
            if len(calls) == 1:
                return "Risk drops to 0.12345 right away [F3].", 100, 20
            return (
                "Set temp_sp to 69.00 for 60 minutes reducing risk from 0.450 to 0.220 [F2][F3].",
                110,
                25,
            )

        os.environ["ANTHROPIC_API_KEY"] = secret
        n_retry = LLMNarrator(provider=retry_provider, log_dir=tmp_path / "t2")
        r1 = n_retry.narrate(tr, scenario_id="retry_sc")
        assert len(calls) == 2
        assert r1.mode == "llm" and r1.audit.status == "VERIFIED"
        assert r1.prompt_tokens == 210 and r1.completion_tokens == 45
        assert not r1.cached
        # Cache hit vs refresh bypass
        r1_cached = n_retry.narrate(tr, scenario_id="retry_sc")
        assert r1_cached.cached and len(calls) == 2

        # 3. Twice failing -> FAILED_FALLBACK to TemplateNarrator
        def always_bad(_s: str, _u: str, _m: str) -> tuple[str, int, int]:
            return "Invented number 88.888 on vibration sensor [F1].", 50, 10

        n_fb = LLMNarrator(provider=always_bad, log_dir=tmp_path / "t3")
        r2 = n_fb.narrate(tr, scenario_id="fb_sc")
        assert r2.mode == "template"
        assert not r2.audit.passed and r2.audit.status == "FAILED_FALLBACK"
        assert "[F1]" in r2.text

        # Secret never reaches telemetry files or returned outputs
        for jl in (tmp_path / "t2").glob("*.jsonl"):
            assert secret not in jl.read_text(encoding="utf-8")
        assert secret not in r1.text and secret not in r2.text
    finally:
        if prev is None:
            os.environ.pop("ANTHROPIC_API_KEY", None)
        else:
            os.environ["ANTHROPIC_API_KEY"] = prev


def test_no_llm_or_network_imports_in_frozen_core() -> None:
    """Hard Rule 4: frozen core never imports urllib, http, httpx, requests, anthropic, socket."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "causaltwin"
    banned = {"urllib", "http", "httpx", "requests", "anthropic", "socket"}
    core_files = [src_root / "types.py", src_root / "telemetry.py"]
    for sub in ("plant", "ingest", "discovery", "twin", "eval"):
        core_files.extend(sorted((src_root / sub).rglob("*.py")))

    for path in core_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in banned, f"Banned import {alias.name} in {path}"
            if isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in banned, f"Banned import {node.module} in {path}"
