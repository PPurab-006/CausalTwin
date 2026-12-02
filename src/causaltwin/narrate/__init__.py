"""Grounded fact extraction, numeric audit, and template/LLM narration for CausalTwin."""

from causaltwin.narrate.audit import AuditResult, audit_narration
from causaltwin.narrate.facts import Fact, FactPack, build_facts
from causaltwin.narrate.narrator import LLMNarrator, NarrateResult, TemplateNarrator

__all__ = [
    "AuditResult",
    "Fact",
    "FactPack",
    "LLMNarrator",
    "NarrateResult",
    "TemplateNarrator",
    "audit_narration",
    "build_facts",
]
