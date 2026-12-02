"""Baseline decision policies (CorrelationBot and SingleGraphBot) for comparison."""

from __future__ import annotations

import numpy as np

from causaltwin.discovery.ensemble import GraphEnsemble
from causaltwin.discovery.graph import LaggedGraph
from causaltwin.ingest.grid import TwinFrame
from causaltwin.ingest.labels import failure_within
from causaltwin.twin.effects import compute_intervention_cost, evaluate_candidates
from causaltwin.twin.features import features_batch_at_offset
from causaltwin.twin.policy import Decision, PolicyConfig, _format_alternatives
from causaltwin.twin.risk import RiskHead
from causaltwin.types import Intervention, KnobSpec


def _baseline_risk_no_sim(risk_head: RiskHead, frame_slice: TwinFrame) -> float:
    """Compute baseline risk from current history (or simulated 1-member baseline)."""
    obs_vars = [c for c in frame_slice.columns if frame_slice.meta[c].kind in ("knob", "sensor")]
    hist_tail = frame_slice.values[-60:, [frame_slice.col_index(v) for v in obs_vars]]
    last_i = len(frame_slice) - 1
    from causaltwin.twin.features import _steps_since_one, _steps_since_zero

    vals = frame_slice.values
    b_maint = _steps_since_zero(vals[:, frame_slice.col_index("maint_recent")], last_i)
    b_fail = _steps_since_one(vals[:, frame_slice.col_index("failure_event")], last_i)
    b_alarms = vals[-60:, frame_slice.col_index("alarm_flag")]
    feats = features_batch_at_offset(
        hist_tail=hist_tail,
        sim_paths=np.empty((1, 0, len(obs_vars)), dtype=np.float64),
        step_offset=0,
        col_names=obs_vars,
        base_maint=b_maint,
        base_fail=b_fail,
        base_alarms_hist=b_alarms,
        alarm_temp_threshold=risk_head.alarm_temp_threshold,
    )
    r_block = float(risk_head.predict_block_prob(feats)[0])
    return float(1.0 - (1.0 - r_block) ** 4)


class CorrelationBot:
    """Naive correlational baseline: moves highest-|corr| knob opposite its failure correlation."""

    def __init__(
        self,
        train_frame: TwinFrame,
        risk_head: RiskHead,
        knob_specs: dict[str, KnobSpec],
        config: PolicyConfig | None = None,
    ) -> None:
        self.risk_head = risk_head
        self.knob_specs = dict(knob_specs)
        self.config = config if config is not None else PolicyConfig()

        labels = failure_within(train_frame, H=60)
        valid_lbl = np.isfinite(labels)
        best_knob: str | None = None
        best_corr = 0.0
        for name, spec in self.knob_specs.items():
            if not spec.actionable or name not in train_frame.columns:
                continue
            col = train_frame.values[:, train_frame.col_index(name)]
            # 15-step causal rolling mean
            roll = np.convolve(np.nan_to_num(col, nan=0.0), np.ones(15) / 15.0, mode="full")[
                : len(col)
            ]
            mask = valid_lbl & np.isfinite(col)
            mask[:14] = False
            if (
                int(np.sum(mask)) < 30
                or float(np.std(roll[mask])) < 1e-10
                or float(np.std(labels[mask])) < 1e-10
            ):
                continue
            r = float(np.corrcoef(roll[mask], labels[mask])[0, 1])
            if np.isfinite(r) and abs(r) > abs(best_corr):
                best_corr = r
                best_knob = name

        self.chosen_knob = best_knob
        self.chosen_corr = best_corr

    def decide(self, frame_slice: TwinFrame) -> Decision:
        """Recommend 20%-of-safe-range move opposite correlation sign; never refuses."""
        r_before = _baseline_risk_no_sim(self.risk_head, frame_slice)
        if r_before < self.config.r_low or self.chosen_knob is None:
            return Decision(
                status="NO_ACTION_NEEDED",
                action=None,
                expected_risk_before=r_before,
                expected_risk_after=r_before,
                risk_after_q80=r_before,
                agreement=1.0,
                cost=0.0,
                reasons=["CorrelationBot: risk below r_low or no varying actionable knob."],
            )

        spec = self.knob_specs[self.chosen_knob]
        col = frame_slice.values[:, frame_slice.col_index(self.chosen_knob)]
        cur_val = float(col[np.isfinite(col)][-1])
        direction = -1.0 if self.chosen_corr >= 0 else 1.0
        raw_delta = direction * 0.20 * (spec.safe_max - spec.safe_min)
        target_val = float(np.clip(cur_val + raw_delta, spec.safe_min, spec.safe_max))
        eff_delta = target_val - cur_val
        iv = Intervention(
            target=self.chosen_knob, kind="override", value=target_val, start=0, duration=60
        )
        cost = compute_intervention_cost(spec, eff_delta, 60)
        return Decision(
            status="RECOMMEND",
            action=iv,
            expected_risk_before=r_before,
            expected_risk_after=r_before,
            risk_after_q80=r_before,
            agreement=1.0,
            cost=cost,
            reasons=[
                f"CorrelationBot: {self.chosen_knob} has max |corr|={abs(self.chosen_corr):.3f}; "
                f"moving to {target_val:.2f} for 60m."
            ],
        )


class SingleGraphBot:
    """Single-consensus-graph baseline using the same simulation engine without abstention."""

    def __init__(
        self,
        ensemble: GraphEnsemble,
        train_frame: TwinFrame,
        risk_head: RiskHead,
        knob_specs: dict[str, KnobSpec],
        config: PolicyConfig | None = None,
        consensus_threshold: float = 0.5,
    ) -> None:
        self.risk_head = risk_head
        self.knob_specs = dict(knob_specs)
        self.config = config if config is not None else PolicyConfig()
        consensus: LaggedGraph = ensemble.consensus_graph(
            threshold=consensus_threshold, frame=train_frame
        )
        from causaltwin.discovery.ensemble import EnsembleMember

        self.single_ensemble = GraphEnsemble(
            members=[
                EnsembleMember(
                    member_id=0,
                    seed=ensemble.seed,
                    config=consensus.config,
                    graph=consensus,
                    oob_loglik=0.0,
                    weight=1.0,
                )
            ],
            variables=ensemble.variables,
            seed=ensemble.seed,
            cadences=ensemble.cadences,
        )

    def decide(self, frame_slice: TwinFrame) -> Decision:
        """Pick cheapest supported identifiable action meeting target_risk, else min risk."""
        cfg = self.config
        table = evaluate_candidates(
            ensemble=self.single_ensemble,
            risk_head=self.risk_head,
            frame_slice=frame_slice,
            knob_specs=self.knob_specs,
            target_risk=cfg.target_risk,
            n_mc=cfg.n_mc,
            seed=cfg.seed,
        )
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
                reasons=[f"SingleGraphBot: baseline risk {r_before:.3f} < r_low."],
                unidentified_knobs=table.unidentified_knobs,
            )

        ident_cands = [c for c in table.candidates if c.identifiable and c.supported]
        safe = [c for c in ident_cands if (c.risk_mean or 1.0) <= cfg.target_risk]
        if safe:
            safe.sort(key=lambda c: (c.cost, c.risk_mean or 1.0))
            best = safe[0]
        elif ident_cands:
            ident_cands.sort(key=lambda c: (c.risk_mean or 1.0, c.cost))
            best = ident_cands[0]
        else:
            return Decision(
                status="REFUSE_UNIDENTIFIED",
                action=None,
                expected_risk_before=r_before,
                expected_risk_after=r_before,
                risk_after_q80=r_before,
                agreement=0.0,
                cost=0.0,
                reasons=["SingleGraphBot: no identifiable candidates available."],
                unidentified_knobs=table.unidentified_knobs,
            )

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
                "SingleGraphBot: selected "
                f"{best.intervention.target}={best.intervention.value:.2f}."
            ],
            unidentified_knobs=table.unidentified_knobs,
        )
