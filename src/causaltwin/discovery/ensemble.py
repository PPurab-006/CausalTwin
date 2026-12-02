"""Block-bootstrap graph ensemble discovery and uncertainty quantification."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from causaltwin.discovery.bootstrap import (
    block_bootstrap_indices,
    compute_oob_loglik,
    default_config_grid,
)
from causaltwin.discovery.graph import LaggedEdge, LaggedGraph, refit_graph_ols
from causaltwin.discovery.pcmci import discover_pcmci
from causaltwin.ingest.grid import TwinFrame
from causaltwin.telemetry import telemetry_span

__all__ = [
    "EnsembleMember",
    "GraphEnsemble",
    "block_bootstrap_indices",
    "build_ensemble",
    "default_config_grid",
]


class EnsembleMember(BaseModel):
    """Single bootstrap-and-hyperparameter member in a GraphEnsemble."""

    member_id: int
    seed: int
    config: dict[str, Any]
    graph: LaggedGraph
    oob_loglik: float
    weight: float = 1.0


class GraphEnsemble(BaseModel):
    """Ensemble of plausible lagged causal graphs for robust inference & probing.

    Causal semantics: represents structural and finite-sample uncertainty across
    block-bootstrap resamples and discovery hyperparameters so downstream decision
    makers only act on edges that remain stable across the ensemble.
    """

    members: list[EnsembleMember]
    variables: list[str]
    seed: int
    cadences: dict[str, int] = Field(default_factory=dict)

    def edge_stability(self) -> dict[tuple[str, str, int], tuple[float, int]]:
        """Map (source, target, lag) -> (consistent_sign_stability, majority_sign)."""
        n = len(self.members)
        if n == 0:
            return {}
        votes: dict[tuple[str, str, int], list[int]] = defaultdict(lambda: [0, 0])
        for m in self.members:
            for e in m.graph.edges:
                bucket = votes[(e.source, e.target, e.lag)]
                bucket[0 if e.sign > 0 else 1] += 1
        return {
            key: (max(pos, neg) / float(n), 1 if pos >= neg else -1)
            for key, (pos, neg) in votes.items()
        }

    def lag_agnostic_stability(self, source: str, target: str) -> tuple[float, int]:
        """Fraction of members with source -> target at any lag and consistent sign."""
        n = len(self.members)
        if n == 0:
            return 0.0, 1
        pos = 0
        neg = 0
        for m in self.members:
            matching = [e for e in m.graph.edges if e.source == source and e.target == target]
            if not matching:
                continue
            if sum(e.coef for e in matching) >= 0:
                pos += 1
            else:
                neg += 1
        return max(pos, neg) / float(n), (1 if pos >= neg else -1)

    def edge_table(self) -> pd.DataFrame:
        """Return DataFrame of discovered edges sorted by stability descending."""
        n = len(self.members)
        cols = [
            "source",
            "target",
            "lag",
            "sign",
            "stability",
            "mean_coef",
            "std_coef",
            "low_resolution",
        ]
        if n == 0:
            return pd.DataFrame(columns=cols)

        buckets: dict[tuple[str, str, int], list[LaggedEdge]] = defaultdict(list)
        for m in self.members:
            for e in m.graph.edges:
                buckets[(e.source, e.target, e.lag)].append(e)

        rows: list[dict[str, Any]] = []
        for (src, tgt, lag), edges in buckets.items():
            pos = sum(1 for e in edges if e.sign > 0)
            neg = len(edges) - pos
            maj_sign = 1 if pos >= neg else -1
            stab = max(pos, neg) / float(n)
            coefs = [e.coef for e in edges if e.sign == maj_sign]
            rows.append(
                {
                    "source": src,
                    "target": tgt,
                    "lag": int(lag),
                    "sign": int(maj_sign),
                    "stability": float(stab),
                    "mean_coef": float(np.mean(coefs)),
                    "std_coef": float(np.std(coefs)),
                    "low_resolution": bool(edges[0].low_resolution),
                }
            )
        df = pd.DataFrame(rows, columns=cols)
        if not df.empty:
            df = df.sort_values(
                by=["stability", "source", "target", "lag"],
                ascending=[False, True, True, True],
            ).reset_index(drop=True)
        return df

    def consensus_graph(
        self,
        threshold: float = 0.5,
        frame: TwinFrame | None = None,
        train_fraction: float = 0.8,
    ) -> LaggedGraph:
        """Build a consensus LaggedGraph keeping edges with stability >= threshold."""
        tbl = self.edge_table()
        kept = tbl[tbl["stability"] >= threshold] if not tbl.empty else tbl
        edges = [
            LaggedEdge(
                source=str(r.source),
                target=str(r.target),
                lag=int(r.lag),
                coef=float(r.mean_coef),
                pvalue=0.0,
                sign=1 if int(r.sign) >= 0 else -1,
                low_resolution=bool(r.low_resolution),
            )
            for r in kept.itertuples(index=False)
        ]
        intercepts = {
            var: float(np.mean([m.graph.intercepts.get(var, 0.0) for m in self.members]))
            for var in self.variables
        }
        sigmas = {
            var: float(np.mean([m.graph.sigmas.get(var, 1.0) for m in self.members]))
            for var in self.variables
        }
        max_lag = max((m.graph.max_lag for m in self.members), default=4)
        graph = LaggedGraph(
            variables=list(self.variables),
            edges=edges,
            intercepts=intercepts,
            sigmas=sigmas,
            cadences=dict(self.cadences),
            max_lag=max_lag,
            config={"consensus_threshold": threshold},
        )
        return refit_graph_ols(graph, frame, train_fraction) if frame is not None else graph

    def mean_pairwise_jaccard(self, *, include_low_res: bool = True) -> float:
        """Compute average pairwise Jaccard similarity across member edge sets."""
        if len(self.members) < 2:
            return 1.0
        sets = [m.graph.edge_keys(include_low_res=include_low_res) for m in self.members]
        sims: list[float] = []
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                union = sets[i] | sets[j]
                sims.append(1.0 if not union else float(len(sets[i] & sets[j]) / len(union)))
        return float(np.mean(sims))

    def disagreement_on(
        self,
        edges: Sequence[tuple[str, str] | tuple[str, str, int]],
    ) -> dict[str, dict[str, Any]]:
        """Summarize presence, sign split, and coefficient spread for queried edges."""
        n = max(1, len(self.members))
        out: dict[str, dict[str, Any]] = {}
        for query in edges:
            if len(query) == 2:
                src, tgt = query
                label = f"{src}->{tgt}"
                coefs = [
                    sum(e.coef for e in m.graph.edges if e.source == src and e.target == tgt)
                    for m in self.members
                    if any(e.source == src and e.target == tgt for e in m.graph.edges)
                ]
            else:
                src, tgt, lag = query
                label = f"{src}->{tgt}@lag{lag}"
                coefs = [
                    e.coef
                    for m in self.members
                    for e in m.graph.edges
                    if e.source == src and e.target == tgt and e.lag == lag
                ]
            pos = sum(1 for c in coefs if c >= 0)
            out[label] = {
                "presence_frac": len(coefs) / float(n),
                "pos_frac": pos / float(n),
                "neg_frac": (len(coefs) - pos) / float(n),
                "coef_mean": float(np.mean(coefs)) if coefs else 0.0,
                "coef_std": float(np.std(coefs)) if coefs else 0.0,
            }
        return out

    def save(self, path: Path | str) -> None:
        """Serialize ensemble to JSON."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> GraphEnsemble:
        """Deserialize ensemble from JSON."""
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


def build_ensemble(
    frame: TwinFrame,
    n_members: int = 20,
    seed: int = 42,
    config_grid: list[dict[str, Any]] | None = None,
    variables: list[str] | None = None,
) -> GraphEnsemble:
    """Build a block-bootstrap + multi-config ensemble of lagged causal graphs."""
    if n_members <= 0:
        raise ValueError("n_members must be positive")
    with telemetry_span("ensemble", "build_ensemble", extra={"n_members": n_members, "seed": seed}):
        grid = config_grid if config_grid is not None else default_config_grid()
        if variables is None:
            variables = [c for c in frame.columns if frame.meta[c].kind in ("knob", "sensor")]
        cadences = {v: frame.meta[v].cadence for v in variables}
        n_steps = len(frame)

        root_rng = np.random.default_rng(seed)
        grid_order = root_rng.permutation(len(grid))
        child_seeds = np.random.SeedSequence(seed).spawn(n_members)

        members: list[EnsembleMember] = []
        for idx in range(n_members):
            m_rng = np.random.default_rng(child_seeds[idx])
            m_seed = int(m_rng.integers(0, 2**31 - 1))
            cfg = dict(grid[int(grid_order[idx % len(grid)])])
            max_lag = int(cfg["max_lag"])
            base_rows = np.arange(2 * max_lag, n_steps, dtype=np.int64)
            block_len = max(100, 4 * max_lag)

            boot_pos, oob_pos = block_bootstrap_indices(base_rows.size, block_len, m_rng)
            graph = discover_pcmci(
                frame=frame,
                max_lag=max_lag,
                alpha_pc=float(cfg["alpha_pc"]),
                q_fdr=float(cfg["q_fdr"]),
                max_cond_dim=int(cfg["max_cond_dim"]),
                row_indices=base_rows[boot_pos],
                variables=variables,
            )
            oob_ll = compute_oob_loglik(graph, frame, base_rows[oob_pos])
            members.append(
                EnsembleMember(
                    member_id=idx,
                    seed=m_seed,
                    config=cfg,
                    graph=graph,
                    oob_loglik=oob_ll,
                    weight=1.0 / float(n_members),
                )
            )

        return GraphEnsemble(
            members=members,
            variables=variables,
            seed=int(seed),
            cadences=cadences,
        )
