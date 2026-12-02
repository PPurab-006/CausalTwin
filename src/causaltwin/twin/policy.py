"""Robust ensemble decision policy with explicit abstention modes."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from causaltwin.discovery.ensemble import GraphEnsemble
from causaltwin.ingest.grid import TwinFrame
from causaltwin.telemetry import telemetry_span
from causaltwin.twin.effects import CandidateEffect, evaluate_candidates
from causaltwin.twin.risk import RiskHead
from causaltwin.types import Intervention, KnobSpec

DecisionStatus = Literal[
    "NO_ACTION_NEEDED",
    "RECOMMEND",
    "REFUSE_UNIDENTIFIED",
    "REFUSE_DISAGREE",
    "REFUSE_NO_SAFE_ACTION",
]


class PolicyConfig(BaseModel):
    """Hyperparameters governing RobustTwin recommendation and abstention."""

    rule: Literal["v1", "v2"] = "v1"
    tau: float = 0.70
    target_risk: float = 0.10
    r_low: float = 0.15
    delta_min: float = 0.05
    eps_harm: float = 0.10
    n_mc: int = 128
    seed: int = 42


class Decision(BaseModel):
    """Structured recommendation or refusal produced by RobustTwin."""

    status: DecisionStatus
    action: Intervention | None = None
    expected_risk_before: float
    expected_risk_after: float
    risk_after_q80: float
    agreement: float
    cost: float
    robust_benefit_q20: float | None = None
    harm_prob: float | None = None
    partial: bool = False
    ranked_alternatives: list[dict[str, Any]] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    unidentified_knobs: list[str] = Field(default_factory=list)
    contested_edges: list[dict[str, Any]] = Field(default_factory=list)


def _format_alternatives(cands: list[CandidateEffect], limit: int = 5) -> list[dict[str, Any]]:
    ident = [c for c in cands if c.identifiable and c.supported]
    ident.sort(
        key=lambda c: (-c.agreement, c.cost, c.risk_mean if c.risk_mean is not None else 1.0)
    )
    out: list[dict[str, Any]] = []
    for c in ident[:limit]:
        out.append(
            {
                "target": c.intervention.target,
                "value": round(c.intervention.value, 3),
                "delta": round(c.delta, 3),
                "duration": c.intervention.duration,
                "agreement": round(c.agreement, 3),
                "cost": round(c.cost, 3),
                "risk_after": round(float(c.risk_mean or 0.0), 4),
            }
        )
    return out


class RobustTwin:
    """Ensemble-robust causal decision maker that recommends or safely abstains.

    Causal semantics: never trusts a single discovered graph and never accesses the
    ground-truth plant oracle. Recommends the cheapest identifiable, supported action
    whose target-risk satisfaction holds across >= `tau` fraction of ensemble members;
    otherwise abstains with an explicit diagnostic (`REFUSE_UNIDENTIFIED`,
    `REFUSE_DISAGREE`, or `REFUSE_NO_SAFE_ACTION`).
    """

    def __init__(
        self,
        ensemble: GraphEnsemble,
        risk_head: RiskHead,
        knob_specs: dict[str, KnobSpec],
        config: PolicyConfig | None = None,
    ) -> None:
        self.ensemble = ensemble
        self.risk_head = risk_head
        self.knob_specs = dict(knob_specs)
        self.config = config if config is not None else PolicyConfig()

    def decide(self, frame_slice: TwinFrame) -> Decision:
        """Evaluate current state and return a Recommendation or Refusal Decision."""
        cfg = self.config
        with telemetry_span("policy", "robust_decide", extra={"tau": cfg.tau}):
            table = evaluate_candidates(
                ensemble=self.ensemble,
                risk_head=self.risk_head,
                frame_slice=frame_slice,
                knob_specs=self.knob_specs,
                target_risk=cfg.target_risk,
                n_mc=cfg.n_mc,
                seed=cfg.seed,
            )
            return self.decide_from_table(table)

    def decide_from_table(self, table: Any) -> Decision:
        """Return Recommendation or Refusal Decision from a precomputed EffectTable."""
        cfg = self.config
        if cfg.rule == "v2":
            from causaltwin.twin.policy_v2 import decide_v2

            return decide_v2(table, self.ensemble, cfg)
        r_before = table.baseline_risk_mean
        alts = _format_alternatives(table.candidates)

        if r_before < cfg.r_low:
            return Decision(
                status="NO_ACTION_NEEDED",
                action=None,
                expected_risk_before=r_before,
                expected_risk_after=r_before,
                risk_after_q80=r_before,
                agreement=1.0,
                cost=0.0,
                ranked_alternatives=alts,
                reasons=[
                    f"Baseline episode risk {r_before:.3f} is below r_low ({cfg.r_low:.3f})."
                ],
                unidentified_knobs=table.unidentified_knobs,
                contested_edges=[],
            )

        feasible = [
            c
            for c in table.candidates
            if c.identifiable and c.supported and c.agreement >= cfg.tau
        ]
        if feasible:
            feasible.sort(
                key=lambda c: (
                    c.cost,
                    -c.agreement,
                    c.risk_mean if c.risk_mean is not None else 1.0,
                )
            )
            best = feasible[0]
            return Decision(
                status="RECOMMEND",
                action=best.intervention,
                expected_risk_before=r_before,
                expected_risk_after=float(best.risk_mean or 0.0),
                risk_after_q80=float(best.risk_q80 or 0.0),
                agreement=best.agreement,
                cost=best.cost,
                ranked_alternatives=alts,
                reasons=[
                    f"Recommended {best.intervention.target}={best.intervention.value:.2f} "
                    f"for {best.intervention.duration}m (cost={best.cost:.2f}, "
                    f"agreement={best.agreement:.2f} >= tau={cfg.tau:.2f})."
                ],
                unidentified_knobs=table.unidentified_knobs,
                contested_edges=table.disagreement_attribution,
            )

        # No candidate meets tau: determine exact refusal reason
        ident_cands = [c for c in table.candidates if c.identifiable and c.supported]
        best_agree = max((c.agreement for c in ident_cands), default=0.0)
        best_after = (
            min((float(c.risk_mean or r_before) for c in ident_cands), default=r_before)
        )
        best_q80 = (
            min((float(c.risk_q80 or r_before) for c in ident_cands), default=r_before)
        )

        if table.unidentified_knobs:
            un_list = ", ".join(table.unidentified_knobs)
            return Decision(
                status="REFUSE_UNIDENTIFIED",
                action=None,
                expected_risk_before=r_before,
                expected_risk_after=r_before,
                risk_after_q80=r_before,
                agreement=best_agree,
                cost=0.0,
                ranked_alternatives=alts,
                reasons=[
                    f"No identifiable, supported action reaches agreement >= {cfg.tau:.2f} "
                    f"(best={best_agree:.2f}).",
                    f"Actionable knob(s) [{un_list}] never varied in observational logs "
                    "(unidentified); the cheapest fix may be among them.",
                ],
                unidentified_knobs=table.unidentified_knobs,
                contested_edges=table.disagreement_attribution,
            )

        if best_agree >= 0.30:
            return Decision(
                status="REFUSE_DISAGREE",
                action=None,
                expected_risk_before=r_before,
                expected_risk_after=best_after,
                risk_after_q80=best_q80,
                agreement=best_agree,
                cost=0.0,
                ranked_alternatives=alts,
                reasons=[
                    f"Ensemble members disagree on action efficacy (best agreement="
                    f"{best_agree:.2f} in [0.30, {cfg.tau:.2f})).",
                    f"Contested candidate: {table.contested_candidate}.",
                ],
                unidentified_knobs=[],
                contested_edges=table.disagreement_attribution,
            )

        return Decision(
            status="REFUSE_NO_SAFE_ACTION",
            action=None,
            expected_risk_before=r_before,
            expected_risk_after=best_after,
            risk_after_q80=best_q80,
            agreement=best_agree,
            cost=0.0,
            ranked_alternatives=alts,
            reasons=[
                f"No identifiable, supported candidate achieved agreement >= 0.30 "
                f"(best={best_agree:.2f})."
            ],
            unidentified_knobs=[],
            contested_edges=table.disagreement_attribution,
        )
