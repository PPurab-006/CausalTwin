"""Template & Anthropic Messages API narrators with audit-retry and caching."""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from causaltwin.narrate.audit import AuditResult, audit_narration
from causaltwin.narrate.facts import Fact, FactPack, build_facts
from causaltwin.telemetry import log_llm_usage, telemetry_span

DEFAULT_MODEL = "claude-haiku-5-5"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
SYSTEM_PROMPT = (
    "Explain this CausalTwin plant decision to a plant engineer using ONLY the provided facts. "
    "Cite fact IDs like [F1], [F3]. Write 120-180 words. Invent zero numbers, use no unstated "
    "variables, and explicitly state what remains unknown."
)

LLMProvider = Callable[[str, str, str], tuple[str, int, int]]


class NarrateResult(BaseModel):
    """Structured narration response with verification audit & token telemetry."""

    text: str
    mode: Literal["template", "llm"]
    audit: AuditResult
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cached: bool = False
    facts: list[Fact] = Field(default_factory=list)


def _read_api_key_from_env() -> str | None:
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if key:
        return key
    env_file = Path(".env")
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            if k.strip() == "ANTHROPIC_API_KEY":
                clean = v.strip().strip('"').strip("'")
                if clean:
                    return clean
    return None


def _anthropic_urllib_call(
    system_prompt: str, user_prompt: str, model: str
) -> tuple[str, int, int]:
    api_key = _read_api_key_from_env()
    if not api_key:
        raise RuntimeError("Missing ANTHROPIC_API_KEY")
    body = json.dumps(
        {
            "model": model,
            "max_tokens": 350,
            "temperature": 0.0,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        ANTHROPIC_URL,
        data=body,
        method="POST",
        headers={
            "content-type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Anthropic HTTP error {exc.code}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Anthropic network error: {exc.reason}") from None
    blocks = payload.get("content") or []
    txt = "".join(b.get("text", "") for b in blocks if isinstance(b, dict)).strip()
    usage = payload.get("usage") or {}
    return txt, int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))


class TemplateNarrator:
    """Deterministic zero-network narrator grounded directly in `FactPack`."""

    def narrate(self, pack: FactPack) -> NarrateResult:
        """Render verified template explanation citing every fact ID."""
        lines = [f"[{f.id}] {f.text}" for f in pack.facts]
        txt = " ".join(lines)
        audit = audit_narration(txt, pack)
        return NarrateResult(
            text=txt,
            mode="template",
            audit=audit,
            model="template",
            facts=pack.facts,
        )


class LLMNarrator:
    """LLM narrator with strict grounding audit, single retry, and template fallback."""

    def __init__(
        self,
        provider: LLMProvider | None = None,
        model: str | None = None,
        log_dir: Path | str | None = None,
    ) -> None:
        self.provider = provider
        self.model = model or os.environ.get("CAUSALTWIN_LLM_MODEL", "").strip() or DEFAULT_MODEL
        self.log_dir = log_dir
        self._template = TemplateNarrator()
        self._cache: dict[str, NarrateResult] = {}

    def _trace_hash(
        self,
        trace: Any,
        decision: Any,
        scoreboard_row: dict[str, Any] | None,
        mode_tag: str,
    ) -> str:
        raw = json.dumps(
            {
                "trace": trace.model_dump() if hasattr(trace, "model_dump") else trace,
                "decision": decision.model_dump() if hasattr(decision, "model_dump") else decision,
                "scoreboard_row": scoreboard_row,
                "mode": mode_tag,
                "model": self.model,
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def narrate(
        self,
        trace: Any,
        decision: Any = None,
        scoreboard_row: dict[str, Any] | None = None,
        *,
        scenario_id: str = "unknown",
        refresh: bool = False,
    ) -> NarrateResult:
        """Generate grounded narration; retry once on audit failure else fall back cleanly."""
        with telemetry_span("narrate", "LLMNarrator.narrate", extra={"scenario_id": scenario_id}):
            pack = build_facts(trace, decision=decision, scoreboard_row=scoreboard_row)
            has_provider = self.provider is not None or _read_api_key_from_env() is not None
            mode_tag = "llm" if has_provider else "template"
            cache_key = self._trace_hash(trace, decision, scoreboard_row, mode_tag)
            if not refresh and cache_key in self._cache:
                return self._cache[cache_key].model_copy(update={"cached": True})

            if not has_provider:
                res = self._template.narrate(pack)
                self._cache[cache_key] = res
                return res

            call_fn = self.provider if self.provider is not None else _anthropic_urllib_call
            facts_prompt = "\n".join(f"[{f.id}] {f.text}" for f in pack.facts)
            t0 = time.perf_counter()
            pt_tot, ct_tot = 0, 0
            last_audit: AuditResult | None = None
            user_msg = f"Facts:\n{facts_prompt}"

            for attempt in range(2):
                try:
                    raw_text, pt, ct = call_fn(SYSTEM_PROMPT, user_msg, self.model)
                    pt_tot += int(pt)
                    ct_tot += int(ct)
                    audit = audit_narration(raw_text, pack)
                    last_audit = audit
                    if audit.passed:
                        lat_ms = (time.perf_counter() - t0) * 1000.0
                        log_llm_usage(
                            self.model, scenario_id, pt_tot, ct_tot, lat_ms, log_dir=self.log_dir
                        )
                        out = NarrateResult(
                            text=raw_text,
                            mode="llm",
                            audit=audit,
                            model=self.model,
                            prompt_tokens=pt_tot,
                            completion_tokens=ct_tot,
                            latency_ms=round(lat_ms, 2),
                            cached=False,
                            facts=pack.facts,
                        )
                        self._cache[cache_key] = out
                        return out
                    user_msg = (
                        f"Facts:\n{facts_prompt}\n\n"
                        f"Previous draft failed numeric/variable audit: "
                        f"{'; '.join(audit.reasons)}. Rewrite using ONLY exact numbers "
                        f"and variables from the facts above."
                    )
                except Exception as exc:
                    last_audit = AuditResult(
                        passed=False,
                        status="FAILED_FALLBACK",
                        reasons=[f"Provider error on attempt {attempt + 1}: {type(exc).__name__}"],
                    )
                    break

            lat_ms = (time.perf_counter() - t0) * 1000.0
            log_llm_usage(self.model, scenario_id, pt_tot, ct_tot, lat_ms, log_dir=self.log_dir)
            fb = self._template.narrate(pack)
            fb_audit = AuditResult(
                passed=False,
                status="FAILED_FALLBACK",
                numbers_found=last_audit.numbers_found if last_audit else [],
                unmatched_numbers=last_audit.unmatched_numbers if last_audit else [],
                unknown_vars=last_audit.unknown_vars if last_audit else [],
                reasons=(last_audit.reasons if last_audit else []) + ["Fallback to template."],
            )
            out = fb.model_copy(
                update={
                    "mode": "template",
                    "audit": fb_audit,
                    "prompt_tokens": pt_tot,
                    "completion_tokens": ct_tot,
                    "latency_ms": round(lat_ms, 2),
                }
            )
            self._cache[cache_key] = out
            return out
