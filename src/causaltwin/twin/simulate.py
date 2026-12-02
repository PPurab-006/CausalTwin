"""Vectorized CRN forward simulation inside a single LaggedGraph ensemble member."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from causaltwin.discovery.graph import LaggedGraph
from causaltwin.ingest.grid import TwinFrame
from causaltwin.twin.calibrate import calibrate_graph_for_simulation
from causaltwin.types import Intervention, KnobSpec

IdentStatus = Literal["identified_observational", "identified_interventional", "unidentified"]

__all__ = [
    "IdentStatus", "SIM_HORIZON", "SimResult", "UnidentifiedKnobError",
    "calibrate_graph_for_simulation", "identify_knobs", "is_value_supported",
    "knob_ident_status", "prepare_sim_context", "simulate_member", "simulate_member_batch",
]

SIM_HORIZON = 60


class UnidentifiedKnobError(ValueError):
    """Raised when simulating an intervention on an unidentifiable knob."""


class SimResult(BaseModel):
    """Vectorized Monte Carlo trajectory from a single LaggedGraph member.

    Causal semantics: low-cadence variables (`cadence > 1`) are simulated at
    1-step resolution; slow-to-fast knob edges are de-attenuated by refitting
    on fresh knob-update steps rather than stale LOCF plateaus.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    paths: np.ndarray
    variables: list[str]
    horizon: int
    n_mc: int
    unidentified_knobs: list[str]


def prepare_sim_context(
    frame_slice: TwinFrame,
    variables: list[str],
    l_max: int,
    knob_specs: dict[str, KnobSpec] | None = None,
) -> tuple[np.ndarray, list[tuple[float, float]], dict[str, bool]]:
    """Precompute LOCF history tail, bounds, and knob variance map once per state."""
    hist_tail = _prepare_history_tail(frame_slice, variables, l_max)
    obs_bounds: list[tuple[float, float]] = []
    for var in variables:
        if knob_specs is not None and var in knob_specs:
            obs_bounds.append((knob_specs[var].min, knob_specs[var].max))
        else:
            col = frame_slice.values[:, frame_slice.col_index(var)]
            fin = col[np.isfinite(col)]
            if fin.size >= 2:
                span = max(float(np.max(fin) - np.min(fin)), 1.0)
                lo_v, hi_v = float(np.min(fin)) - 2.0 * span, float(np.max(fin)) + 2.0 * span
                obs_bounds.append((lo_v, hi_v))
            else:
                obs_bounds.append((-1e6, 1e6))
    var_ident = identify_knobs(frame_slice, graph=None, knob_specs=knob_specs)
    return hist_tail, obs_bounds, var_ident


def knob_ident_status(
    frame: TwinFrame,
    graph: LaggedGraph | None = None,
    knob_specs: dict[str, KnobSpec] | None = None,
) -> dict[str, IdentStatus]:
    """Return 3-way identification status per knob using probe evidence + obs variance."""
    knob_names = (
        list(knob_specs.keys())
        if knob_specs is not None
        else [c for c in frame.columns if frame.meta[c].kind == "knob"]
    )
    out: dict[str, IdentStatus] = {}
    for k in knob_names:
        cmd = frame.commanded(k, source="probe")
        cmd_fin = cmd[np.isfinite(cmd)]
        if cmd_fin.size >= 4 and float(np.var(cmd_fin)) > 1e-10:
            out[k] = "identified_interventional"
            continue
        if k not in frame.columns:
            out[k] = "unidentified"
            continue
        col = frame.values[:, frame.col_index(k)]
        non_probe = col[np.isfinite(col) & ~np.isfinite(cmd)]
        has_var = non_probe.size >= 2 and float(np.var(non_probe)) > 1e-10
        in_graph = True if graph is None else any(
            e.source == k or e.target == k for e in graph.edges
        )
        out[k] = "identified_observational" if (has_var and in_graph) else "unidentified"
    return out


def identify_knobs(
    frame: TwinFrame,
    graph: LaggedGraph | None = None,
    knob_specs: dict[str, KnobSpec] | None = None,
) -> dict[str, bool]:
    """Return boolean identifiability per knob (interventional or observational)."""
    return {
        k: (st != "unidentified")
        for k, st in knob_ident_status(frame, graph=graph, knob_specs=knob_specs).items()
    }


def is_value_supported(frame_slice: TwinFrame, knob: str, target_val: float) -> bool:
    """Check if `target_val` lies in supported observational or probe-extended range."""
    cmd = frame_slice.commanded(knob, source="probe")
    cmd_fin = cmd[np.isfinite(cmd)]
    has_probe = cmd_fin.size >= 4 and float(np.var(cmd_fin)) > 1e-10
    col = (
        frame_slice.values[:, frame_slice.col_index(knob)]
        if knob in frame_slice.columns
        else np.empty(0)
    )
    fin = col[np.isfinite(col)]
    in_obs = False
    if fin.size > 0:
        lo, hi = float(np.min(fin)), float(np.max(fin))
        pad = 0.10 * max(hi - lo, 1e-6)
        in_obs = (lo - pad) <= target_val <= (hi + pad)
    if has_probe:
        c_lo, c_hi = float(np.min(cmd_fin)), float(np.max(cmd_fin))
        amp = 0.5 * (c_hi - c_lo)
        in_probe = (c_lo - 0.5 * amp - 1e-9) <= target_val <= (c_hi + 0.5 * amp + 1e-9)
        has_obs = fin.size >= 2 and float(np.var(fin)) > 1e-10
        return in_probe or (has_obs and in_obs)
    return in_obs


def _prepare_history_tail(
    frame_slice: TwinFrame,
    variables: list[str],
    l_max: int,
) -> np.ndarray:
    """Extract last `l_max` steps `(l_max, n_vars)` filling NaNs causally via LOCF."""
    n_steps = len(frame_slice)
    n_vars = len(variables)
    out = np.empty((l_max, n_vars), dtype=np.float64)
    start = max(0, n_steps - l_max)
    pad = l_max - (n_steps - start)
    for j, var in enumerate(variables):
        col = frame_slice.values[:, frame_slice.col_index(var)]
        fin = col[np.isfinite(col)]
        fallback = float(fin[0]) if fin.size > 0 else 0.0
        # Walk forward causally from start to fill any leading/gap NaNs
        last_val = fallback
        if start > 0:
            pre_fin = col[:start][np.isfinite(col[:start])]
            if pre_fin.size > 0:
                last_val = float(pre_fin[-1])
        filled = np.empty(n_steps - start, dtype=np.float64)
        for idx, val in enumerate(col[start:n_steps]):
            if np.isfinite(val):
                last_val = float(val)
            filled[idx] = last_val
        if pad > 0:
            out[:pad, j] = filled[0] if filled.size > 0 else fallback
        out[pad:, j] = filled
    return out


def _resolve_sim_setup(
    graph: LaggedGraph,
    frame_slice: TwinFrame,
    knob_specs: dict[str, KnobSpec] | None,
    precomputed_ctx: tuple[np.ndarray, list[tuple[float, float]], dict[str, bool]] | None,
) -> tuple[np.ndarray, list[tuple[float, float]], list[str]]:
    l_max = max(1, graph.max_lag)
    variables = graph.variables
    if precomputed_ctx is not None:
        hist_tail, obs_bounds, var_ident = precomputed_ctx
        if hist_tail.shape[0] != l_max:
            hist_tail = _prepare_history_tail(frame_slice, variables, l_max)
        statuses = knob_ident_status(frame_slice, graph=graph, knob_specs=knob_specs)
        ident = {k: (statuses.get(k, "unidentified") != "unidentified") for k in var_ident}
    else:
        ident = identify_knobs(frame_slice, graph=graph, knob_specs=knob_specs)
        hist_tail, obs_bounds, _ = prepare_sim_context(
            frame_slice, variables, l_max, knob_specs=knob_specs
        )
    return hist_tail, obs_bounds, sorted(k for k, ok in ident.items() if not ok)


def _build_step_overrides(
    interventions_batch: Sequence[Sequence[Intervention]],
    var_to_idx: dict[str, int],
    obs_bounds: list[tuple[float, float]],
    t0_vals: np.ndarray,
    horizon: int,
) -> list[dict[int, tuple[np.ndarray, np.ndarray]]]:
    step_lists: list[dict[int, tuple[list[int], list[float]]]] = [{} for _ in range(horizon)]
    for b_idx, ivs in enumerate(interventions_batch):
        for iv in ivs:
            j = var_to_idx[iv.target]
            lo, hi = obs_bounds[j]
            raw = (
                float(iv.value)
                if iv.kind in ("override", "setpoint")
                else float(t0_vals[j]) + float(iv.value)
            )
            c_val = min(hi, max(lo, raw))
            for h in range(max(0, iv.start), min(horizon, iv.start + iv.duration)):
                bl, vl = step_lists[h].setdefault(j, ([], []))
                bl.append(b_idx)
                vl.append(c_val)
    return [
        {j: (np.asarray(b, np.intp), np.asarray(v, np.float64)) for j, (b, v) in hm.items()}
        for hm in step_lists
    ]


def simulate_member_batch(
    graph: LaggedGraph,
    frame_slice: TwinFrame,
    interventions_batch: Sequence[Sequence[Intervention]],
    horizon: int = SIM_HORIZON,
    n_mc: int = 128,
    noise: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    knob_specs: dict[str, KnobSpec] | None = None,
    precomputed_ctx: tuple[np.ndarray, list[tuple[float, float]], dict[str, bool]] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Simulate a batch of `B` action sets across shared CRN `(n_mc, horizon, n_vars)`."""
    variables = graph.variables
    n_vars, var_to_idx = len(variables), {v: i for i, v in enumerate(variables)}
    l_max = max(1, graph.max_lag)
    hist_tail, obs_bounds, unidentified = _resolve_sim_setup(
        graph, frame_slice, knob_specs, precomputed_ctx
    )
    unid_set = set(unidentified)
    for ivs in interventions_batch:
        for iv in ivs:
            if iv.target in unid_set or iv.target not in var_to_idx:
                raise UnidentifiedKnobError(f"Unidentified knob '{iv.target}'")
    if noise is None:
        noise = (rng if rng is not None else np.random.default_rng(0)).standard_normal(
            (n_mc, horizon, n_vars)
        )
    buf = np.empty((n_vars, l_max + horizon, len(interventions_batch), n_mc), dtype=np.float64)
    buf[:, :l_max, :, :] = hist_tail.T[:, :, None, None]
    step_ov = _build_step_overrides(
        interventions_batch, var_to_idx, obs_bounds, hist_tail[-1, :], horizon
    )
    incoming_idx = [
        [(var_to_idx[e.source], e.lag, e.coef) for e in graph.edges_to(v)] for v in variables
    ]
    intercepts = [float(graph.intercepts.get(v, 0.0)) for v in variables]
    sigmas = [float(graph.sigmas.get(v, 1.0)) for v in variables]
    for h in range(horizon):
        cur_pos = l_max + h
        ov_h = step_ov[h]
        for j in range(n_vars):
            out = buf[j, cur_pos]
            out.fill(intercepts[j])
            for src_j, lag, coef in incoming_idx[j]:
                out += coef * buf[src_j, cur_pos - lag]
            out += (sigmas[j] * noise[:, h, j])[None, :]
            lo, hi = obs_bounds[j]
            np.clip(out, lo, hi, out=out)
            if j in ov_h:
                b_arr, v_arr = ov_h[j]
                out[b_arr, :] = v_arr[:, None]

    return np.ascontiguousarray(np.transpose(buf[:, l_max:, :, :], (2, 3, 1, 0))), unidentified


def simulate_member(
    graph: LaggedGraph,
    frame_slice: TwinFrame,
    interventions: Sequence[Intervention] = (),
    horizon: int = SIM_HORIZON,
    n_mc: int = 128,
    rng: np.random.Generator | None = None,
    noise: np.ndarray | None = None,
    knob_specs: dict[str, KnobSpec] | None = None,
    precomputed_ctx: tuple[np.ndarray, list[tuple[float, float]], dict[str, bool]] | None = None,
) -> SimResult:
    """Simulate `graph` forward `horizon` steps from `frame_slice` using CRN."""
    paths, unidentified = simulate_member_batch(
        graph, frame_slice, [interventions], horizon=horizon, n_mc=n_mc,
        noise=noise, rng=rng, knob_specs=knob_specs, precomputed_ctx=precomputed_ctx,
    )
    return SimResult(
        paths=paths[0], variables=list(graph.variables), horizon=horizon,
        n_mc=n_mc, unidentified_knobs=unidentified,
    )
