"""Strict numeric and variable-name grounding audit for generated narrations."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from causaltwin.narrate.facts import KNOWN_DOMAIN_VARS, FactPack

_TOKEN_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])([+-]?\d+(?:\.\d+)?)(%?)")
_FACT_REF_RE = re.compile(r"\[F\d+\]")
# Domain tokens like q20, q80, v1, v2, K6, 95% CI are excluded before numeric extraction
_SAFE_CODE_TOKENS = re.compile(r"\b(?:q20|q80|Twin-v1|Twin-v2|K6|B1|B2|B3|B4|B5|B6)\b")


class AuditResult(BaseModel):
    """Audit outcome checking every emitted number & variable name against FactPack."""

    passed: bool
    status: Literal["VERIFIED", "FAILED_RETRY", "FAILED_FALLBACK"]
    numbers_found: list[str] = Field(default_factory=list)
    unmatched_numbers: list[str] = Field(default_factory=list)
    unknown_vars: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


def _num_matches(val: float, decimals: int, allowed: list[float]) -> bool:
    disp_tol = 0.5 * (10.0 ** (-decimals)) if decimals > 0 else 0.5
    for ref in allowed:
        rel_tol = 0.01 * abs(ref)
        tol = max(rel_tol, disp_tol, 1e-9)
        if abs(val - ref) <= tol:
            return True
    return False


def audit_narration(text: str, pack: FactPack) -> AuditResult:
    """Verify every number and domain variable in `text` exists in `pack`."""
    scrubbed = _FACT_REF_RE.sub("", text)
    scrubbed = _SAFE_CODE_TOKENS.sub("", scrubbed)

    found: list[str] = []
    unmatched: list[str] = []
    for m in _TOKEN_NUM_RE.finditer(scrubbed):
        raw = m.group(1)
        pct = m.group(2)
        tok = f"{raw}{pct}"
        found.append(tok)
        val = float(raw)
        dec = len(raw.split(".")[1]) if "." in raw else 0
        ok = _num_matches(val, dec, pack.allowed_numbers)
        if not ok and pct == "%":
            ok = _num_matches(val / 100.0, dec + 2, pack.allowed_numbers)
        if not ok:
            unmatched.append(tok)

    allowed_v = set(pack.allowed_vars)
    bad_vars: list[str] = []
    for var in KNOWN_DOMAIN_VARS:
        if re.search(rf"\b{re.escape(var)}\b", text) and var not in allowed_v:
            bad_vars.append(var)

    reasons: list[str] = []
    if unmatched:
        reasons.append(f"Unmatched numbers not in FactPack: {unmatched}")
    if bad_vars:
        reasons.append(f"Unknown variables not in FactPack: {bad_vars}")
    passed = not unmatched and not bad_vars
    return AuditResult(
        passed=passed,
        status="VERIFIED" if passed else "FAILED_RETRY",
        numbers_found=found,
        unmatched_numbers=unmatched,
        unknown_vars=bad_vars,
        reasons=reasons,
    )
