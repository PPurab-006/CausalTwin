"""Parser for `gate5_full.txt` pooled tables -> structured scoreboard JSON."""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

HEADER_RE = re.compile(
    r"^=== (?P<title>.*?\bpooled\b.*?)(?: \(scenarios=(?P<n_sc>\d+), states=(?P<n_st>\d+)\))? ===$"
)
POLICY_ROW_RE = re.compile(
    r"^(?P<policy>[A-Za-z0-9_-]+)\s+"
    r"(?P<acted>\d+)/(?P<n_states>\d+)\s+"
    r"(?P<ben>[+-]?\d+\.\d+)\s+\[(?P<b_lo>[+-]?\d+\.\d+)\s*,\s*(?P<b_hi>[+-]?\d+\.\d+)\]\s+"
    r"(?P<succ>\d+\.\d+)\s+"
    r"(?P<harm>\d+\.\d+)\s+\[(?P<h_lo>\d+\.\d+)\s*,\s*(?P<h_hi>\d+\.\d+)\]\s+"
    r"(?P<fan>\d+\.\d+)\s+"
    r"(?P<capt>[+-]?\d+\.\d+)\s+"
    r"(?P<cost>\d+\.\d+)\s+"
    r"(?P<lat>\d+\.\d+)\s*$"
)
PAIRED_RE = re.compile(
    r"^\s+(?P<name>.+?):\s+"
    r"(?P<diff>[+-]?\d+\.\d+)\s+\[(?P<lo>[+-]?\d+\.\d+)\s*,\s*(?P<hi>[+-]?\d+\.\d+)\]"
    r"(?:\s+\(W/T/L=(?P<w>\d+)/(?P<t>\d+)/(?P<l>\d+)\))?\s*$"
)


class ScoreboardPolicyRow(BaseModel):
    """Parsed policy metrics row from a `gate5` pooled table."""

    policy: str
    acted: int
    n_states: int
    acted_frac: float
    mean_benefit: float
    benefit_ci_lo: float
    benefit_ci_hi: float
    success_rate: float
    harm_rate: float
    harm_ci_lo: float
    harm_ci_hi: float
    aux_fan_share: float
    capture_ratio: float
    mean_cost: float
    latency_mean_s: float


class ScoreboardPairedDiff(BaseModel):
    """Parsed paired difference line (e.g. `Twin-v2 - SingleGraphBot`)."""

    name: str
    mean_diff: float
    ci_lo: float
    ci_hi: float
    win_count: int | None = None
    tie_count: int | None = None
    loss_count: int | None = None


class ScoreboardBlock(BaseModel):
    """One scenario/condition table block with policy rows & paired diffs."""

    title: str
    n_scenarios: int | None = None
    n_states: int | None = None
    policies: list[ScoreboardPolicyRow] = Field(default_factory=list)
    paired_diffs: list[ScoreboardPairedDiff] = Field(default_factory=list)


class ScoreboardPayload(BaseModel):
    """Top-level scoreboard JSON contract with explicit empty-state handling."""

    status: str
    reason: str = ""
    source_path: str | None = None
    blocks: list[ScoreboardBlock] = Field(default_factory=list)


def parse_scoreboard_text(text: str, source_path: str | None = None) -> ScoreboardPayload:
    """Parse `gate5_full.txt` table blocks into `ScoreboardPayload`."""
    if not text or not text.strip():
        return ScoreboardPayload(
            status="empty",
            reason="Empty or missing scoreboard source text.",
            source_path=source_path,
        )

    blocks: list[ScoreboardBlock] = []
    cur: ScoreboardBlock | None = None
    for raw_line in text.splitlines():
        line = raw_line.rstrip("\r\n")
        m_hdr = HEADER_RE.match(line.strip())
        if m_hdr:
            if cur is not None and cur.policies:
                blocks.append(cur)
            cur = ScoreboardBlock(
                title=m_hdr.group("title").strip(),
                n_scenarios=int(m_hdr.group("n_sc")) if m_hdr.group("n_sc") else None,
                n_states=int(m_hdr.group("n_st")) if m_hdr.group("n_st") else None,
            )
            continue

        if line.strip().startswith("Policy") and "Benefit [95% CI]" in line:
            if cur is None or cur.policies:
                if cur is not None and cur.policies:
                    blocks.append(cur)
                cur = ScoreboardBlock(title="pooled")
            continue

        m_row = POLICY_ROW_RE.match(line.strip())
        if m_row and cur is not None:
            acted = int(m_row.group("acted"))
            n_st = int(m_row.group("n_states"))
            cur.policies.append(
                ScoreboardPolicyRow(
                    policy=m_row.group("policy"),
                    acted=acted,
                    n_states=n_st,
                    acted_frac=round(acted / max(1, n_st), 6),
                    mean_benefit=float(m_row.group("ben")),
                    benefit_ci_lo=float(m_row.group("b_lo")),
                    benefit_ci_hi=float(m_row.group("b_hi")),
                    success_rate=float(m_row.group("succ")),
                    harm_rate=float(m_row.group("harm")),
                    harm_ci_lo=float(m_row.group("h_lo")),
                    harm_ci_hi=float(m_row.group("h_hi")),
                    aux_fan_share=float(m_row.group("fan")),
                    capture_ratio=float(m_row.group("capt")),
                    mean_cost=float(m_row.group("cost")),
                    latency_mean_s=float(m_row.group("lat")),
                )
            )
            continue

        m_pair = PAIRED_RE.match(line)
        if m_pair and cur is not None:
            cur.paired_diffs.append(
                ScoreboardPairedDiff(
                    name=m_pair.group("name").strip(),
                    mean_diff=float(m_pair.group("diff")),
                    ci_lo=float(m_pair.group("lo")),
                    ci_hi=float(m_pair.group("hi")),
                    win_count=int(m_pair.group("w")) if m_pair.group("w") is not None else None,
                    tie_count=int(m_pair.group("t")) if m_pair.group("t") is not None else None,
                    loss_count=int(m_pair.group("l")) if m_pair.group("l") is not None else None,
                )
            )
            continue

    if cur is not None and cur.policies:
        blocks.append(cur)

    if not blocks:
        return ScoreboardPayload(
            status="empty",
            reason="No valid pooled scoreboard table blocks found in input.",
            source_path=source_path,
        )
    return ScoreboardPayload(status="ready", source_path=source_path, blocks=blocks)


def load_scoreboard(
    json_path: Path | str = Path("data/scoreboard.json"),
    raw_txt_path: Path | str = Path("reports/gate5_full.txt"),
) -> ScoreboardPayload:
    """Load `data/scoreboard.json` if present, else parse `reports/gate5_full.txt` or empty."""
    jp = Path(json_path)
    if jp.exists():
        try:
            return ScoreboardPayload.model_validate_json(jp.read_text(encoding="utf-8"))
        except Exception as exc:
            return ScoreboardPayload(
                status="empty",
                reason=f"Invalid scoreboard JSON: {exc}",
                source_path=str(jp),
            )
    rp = Path(raw_txt_path)
    if rp.exists():
        return parse_scoreboard_text(rp.read_text(encoding="utf-8"), source_path=str(rp))
    return ScoreboardPayload(
        status="empty",
        reason=f"Missing {jp} and {rp}; run gate5 --full and export_scoreboard.py.",
        source_path=None,
    )


def export_scoreboard_file(
    input_path: Path | str = Path("reports/gate5_full.txt"),
    output_path: Path | str = Path("data/scoreboard.json"),
) -> ScoreboardPayload:
    """Parse `input_path` and write `output_path` (`data/scoreboard.json`)."""
    inp = Path(input_path)
    out = Path(output_path)
    if not inp.exists():
        payload = ScoreboardPayload(
            status="empty",
            reason=f"Input report not found: {inp}",
            source_path=str(inp),
        )
    else:
        payload = parse_scoreboard_text(inp.read_text(encoding="utf-8"), source_path=str(inp))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload.model_dump(), indent=2) + "\n", encoding="utf-8")
    return payload
