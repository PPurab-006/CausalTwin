"""Grounded engineering fact builder from EpisodeTrace, Decision, and scoreboard."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

KNOWN_DOMAIN_VARS: tuple[str, ...] = (
    "temp_sp",
    "coolant_flow",
    "feed_rate",
    "aux_fan",
    "inlet_temp",
    "temp_core",
    "pressure",
    "vibration",
    "motor_current",
    "outlet_flow",
    "fouling_idx",
    "ambient_load",
    "wear",
    "stress",
)
_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])([+-]?\d+(?:\.\d+)?)")


class Fact(BaseModel):
    """Single grounded engineering fact with explicit cited numbers & variable tokens."""

    id: str
    text: str
    values: list[float] = Field(default_factory=list)
    vars: list[str] = Field(default_factory=list)


class FactPack(BaseModel):
    """Complete grounded fact set used for template/LLM narration and numeric audit."""

    facts: list[Fact] = Field(default_factory=list)
    allowed_numbers: list[float] = Field(default_factory=list)
    allowed_vars: list[str] = Field(default_factory=list)


def _as_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return dict(obj)


def _extract_vars(text: str) -> list[str]:
    return [v for v in KNOWN_DOMAIN_VARS if re.search(rf"\b{re.escape(v)}\b", text)]


def _extract_nums(text: str) -> list[float]:
    cleaned = re.sub(r"\[F\d+\]", "", text)
    out: list[float] = []
    for m in _NUM_RE.finditer(cleaned):
        try:
            out.append(float(m.group(1)))
        except ValueError:
            pass
    return out


def _add_fact(
    facts: list[Fact], fid: str, text: str, extra_vals: list[float] | None = None
) -> None:
    vals = _extract_nums(text)
    if extra_vals:
        vals.extend(float(v) for v in extra_vals)
    facts.append(Fact(id=fid, text=text, values=vals, vars=_extract_vars(text)))


def build_facts(
    trace: Any,
    decision: Any = None,
    scoreboard_row: dict[str, Any] | None = None,
) -> FactPack:
    """Build plain-engineering `FactPack` strictly from twin telemetry (no oracle leakage)."""
    tr = _as_dict(trace)
    dec = _as_dict(decision) if decision is not None else _as_dict(tr.get("final_decision"))
    preset = str(tr.get("preset", "unknown"))
    seed = int(tr.get("seed", 0))
    t0 = int(tr.get("t0", 0))
    t_end = int(tr.get("t_end", t0))
    final_status = str(tr.get("final_status", "UNKNOWN"))
    dec_status = str(dec.get("status", "UNKNOWN"))
    facts: list[Fact] = []

    _add_fact(
        facts,
        "F1",
        f"Scenario preset {preset} (seed {seed}) evaluated from step {t0} to {t_end}: "
        f"episode status is {final_status} with Twin-v2 policy decision {dec_status}.",
        extra_vals=[float(seed), float(t0), float(t_end)],
    )

    act = dec.get("action") or {}
    if isinstance(act, dict) and act.get("target"):
        tgt = str(act["target"])
        val = float(act.get("value", 0.0))
        dur = int(act.get("duration", 0))
        cost = float(dec.get("cost", 0.0))
        part_note = (
            " This action mitigates failure risk but cannot reach the 0.10 target (partial=True)."
            if dec.get("partial")
            else " Expected post-action risk satisfies the 0.10 target."
        )
        _add_fact(
            facts,
            "F2",
            f"Recommended intervention sets {tgt} to {val:.2f} for {dur} minutes "
            f"at cost {cost:.2f}.{part_note}",
            extra_vals=[val, float(dur), cost, 0.10],
        )
    else:
        reasons = "; ".join(str(r) for r in (dec.get("reasons") or [])[:2]) or "no safe action"
        _add_fact(
            facts,
            "F2",
            f"No override action was issued ({dec_status}): {reasons}.",
        )

    r_bef = float(dec.get("expected_risk_before", 0.0))
    r_aft = float(dec.get("expected_risk_after", r_bef))
    r_q80 = float(dec.get("risk_after_q80", r_aft))
    q20_raw = dec.get("robust_benefit_q20")
    q20_b = float(q20_raw) if q20_raw is not None else (r_bef - r_aft)
    harm_raw = dec.get("harm_prob")
    harm_p = float(harm_raw) if harm_raw is not None else 0.0
    agree = float(dec.get("agreement", 0.0))
    _add_fact(
        facts,
        "F3",
        f"Twin baseline risk is {r_bef:.3f} and expected post-action risk is {r_aft:.3f} "
        f"(q80={r_q80:.3f}); worst-20% robust benefit q20 is {q20_b:+.3f}, "
        f"harm probability is {harm_p:.3f}, and ensemble agreement is {agree:.2f}.",
        extra_vals=[r_bef, r_aft, r_q80, q20_b, harm_p, agree],
    )

    events = list(tr.get("events") or [])
    p_exec = int(tr.get("probes_executed", 0))
    p_abort = int(tr.get("probes_aborted", 0))
    probe_knobs: list[str] = []
    for ev in events:
        if isinstance(ev, dict) and str(ev.get("kind", "")).startswith("probe"):
            det = ev.get("details") or {}
            if det.get("knob") and det["knob"] not in probe_knobs:
                probe_knobs.append(str(det["knob"]))
    for cmd in list(tr.get("commands") or []):
        if isinstance(cmd, dict) and cmd.get("source") == "probe" and cmd.get("knob"):
            if cmd["knob"] not in probe_knobs:
                probe_knobs.append(str(cmd["knob"]))
    unid = [str(k) for k in (dec.get("unidentified_knobs") or [])]
    probe_txt = ", ".join(probe_knobs) if probe_knobs else "none"
    unid_txt = ", ".join(unid) if unid else "none"
    _add_fact(
        facts,
        "F4",
        f"Active exploration executed {p_exec} probe(s) ({p_abort} aborted) on knobs: "
        f"{probe_txt}; remaining unidentified actionable knobs: {unid_txt}.",
        extra_vals=[float(p_exec), float(p_abort)],
    )

    contested = list(dec.get("contested_edges") or [])
    cont_labels = [
        str(c.get("edge") or f"{c.get('source')}->{c.get('target')}") for c in contested[:3]
    ]
    cont_txt = ", ".join(cont_labels) if cont_labels else "none flagged"
    _add_fact(
        facts,
        "F5",
        f"Unknowns: latent ambient_load, wear, and stress are never observed directly; "
        f"contested edges at decision time: {cont_txt}. Key sensor monitored is temp_core.",
    )

    involves_tsp = (
        (isinstance(act, dict) and act.get("target") == "temp_sp")
        or ("temp_sp" in probe_knobs)
        or any(str(a.get("target")) == "temp_sp" for a in (dec.get("ranked_alternatives") or []))
    )
    if involves_tsp:
        _add_fact(
            facts,
            "F6",
            "K6 caveat for temp_sp: effect sign/direction is reliable (24/24 cases), "
            "but predicted drop magnitude for large setpoint cuts is underestimated "
            "(within 40% in 88% at -5%, 58% at -10%, 21% at -20%, 12% at -30%).",
            extra_vals=[24.0, 40.0, 88.0, -5.0, 58.0, -10.0, 21.0, -20.0, 12.0, -30.0],
        )

    if scoreboard_row:
        pol = str(scoreboard_row.get("policy", "Twin-v2"))
        sb_ben = float(scoreboard_row.get("mean_benefit", 0.0))
        sb_lo = float(scoreboard_row.get("benefit_ci_lo", 0.0))
        sb_hi = float(scoreboard_row.get("benefit_ci_hi", 0.0))
        sb_harm = float(scoreboard_row.get("harm_rate", 0.0))
        fid = f"F{len(facts) + 1}"
        _add_fact(
            facts,
            fid,
            f"Scenario benchmark aggregate for {pol}: mean benefit {sb_ben:+.3f} "
            f"(95% CI [{sb_lo:+.3f}, {sb_hi:+.3f}]), harm rate {sb_harm:.3f}.",
            extra_vals=[sb_ben, sb_lo, sb_hi, sb_harm, 95.0],
        )

    all_nums: list[float] = []
    all_vars: set[str] = set()
    for f in facts:
        all_nums.extend(f.values)
        all_vars.update(f.vars)
    return FactPack(facts=facts, allowed_numbers=all_nums, allowed_vars=sorted(all_vars))
