"""Vectorized structural transition kernel and causal graph builder for SCMPlant."""

from __future__ import annotations

import numpy as np

from causaltwin.plant.presets import PlantConfig
from causaltwin.types import CausalEdge, CausalGraph, KnobSpec

HIDDEN_VARS: tuple[str, ...] = ("ambient_load", "wear", "stress")
KNOB_VARS: tuple[str, ...] = ("temp_sp", "coolant_flow", "feed_rate", "aux_fan")
SENSOR_VARS: tuple[str, ...] = (
    "inlet_temp",
    "temp_core",
    "pressure",
    "vibration",
    "motor_current",
    "outlet_flow",
    "fouling_idx",
)
OBSERVED_VARS: tuple[str, ...] = KNOB_VARS + SENSOR_VARS
ALL_VARS: tuple[str, ...] = HIDDEN_VARS + OBSERVED_VARS
MAX_LAG = 3
N_NOISE = 13


def apply_knob_intervention(
    name: str,
    nominal_val: np.ndarray,
    knobs: dict[str, KnobSpec],
    active: dict[str, tuple[str, float]],
) -> np.ndarray:
    """Apply an active do-intervention to a knob vector and clip to physical bounds."""
    spec = knobs[name]
    out = nominal_val
    if name in active:
        kind, val = active[name]
        if kind in ("override", "setpoint"):
            out = np.full_like(nominal_val, val)
        elif kind == "delta":
            out = nominal_val + val
    return np.clip(out, spec.min, spec.max)


def advance_scm_batch(
    c: PlantConfig,
    knobs: dict[str, KnobSpec],
    hist: dict[str, np.ndarray],
    coolant_int: np.ndarray,
    t_next: int,
    noise: np.ndarray,
    active: dict[str, tuple[str, float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Advance state arrays of shape (B, MAX_LAG) by 1 minute in place.

    Causal semantics: executes exact lagged structural equations for both
    single-step plant simulation (B=1) and vectorized CRN rollouts (B=n_seeds).
    """
    amb = (
        c.phi_amb * hist["ambient_load"][:, 0]
        + c.cycle_amp * np.sin(2.0 * np.pi * t_next / c.cycle_period)
        + c.sigma_amb * noise[:, 0]
    )
    inlet = (
        c.inlet_base
        + c.phi_inlet * (hist["inlet_temp"][:, 0] - c.inlet_base)
        + c.c_amb_inlet * hist["ambient_load"][:, 0]
        + c.sigma_inlet * noise[:, 1]
    )
    feed_pol = (
        c.feed_base
        + c.phi_feed * (hist["feed_rate"][:, 0] - c.feed_base)
        + c.c_amb_feed * hist["ambient_load"][:, 0]
        + c.sigma_feed * noise[:, 2]
    )
    feed = apply_knob_intervention("feed_rate", feed_pol, knobs, active)

    tsp_base = np.full_like(feed, c.temp_sp_nominal)
    temp_sp = apply_knob_intervention("temp_sp", tsp_base, knobs, active)

    err = hist["temp_core"][:, 0] - hist["temp_sp"][:, 0]
    new_int = np.clip(coolant_int + c.pi_ki * err, -25.0, 25.0)
    cool_pol = c.coolant_base + c.pi_kp * err + new_int + c.sigma_coolant * noise[:, 3]
    coolant = apply_knob_intervention("coolant_flow", cool_pol, knobs, active)

    fan_excess = np.maximum(0.0, hist["temp_core"][:, 0] - c.fan_trigger_temp)
    fan_target = c.fan_base + c.fan_gain * fan_excess
    fan_pol = (
        fan_target * (1.0 - c.phi_fan)
        + c.phi_fan * hist["aux_fan"][:, 0]
        + c.sigma_fan * noise[:, 4]
    )
    aux_fan = apply_knob_intervention("aux_fan", fan_pol, knobs, active)

    fouling = np.clip(
        c.phi_fouling * hist["fouling_idx"][:, 0]
        + c.c_feed_fouling * hist["feed_rate"][:, 2]
        - c.fouling_clean
        + c.sigma_fouling * noise[:, 5],
        0.0,
        2.0,
    )
    temp_eq = (
        c.temp_offset
        + c.c_inlet_temp * hist["inlet_temp"][:, 0]
        + c.c_feed_temp * hist["feed_rate"][:, 1]
        + c.c_coolant_temp * hist["coolant_flow"][:, 1]
        + c.c_fouling_temp * hist["fouling_idx"][:, 1]
    )
    temp_core = (
        c.phi_temp * hist["temp_core"][:, 0]
        + (1.0 - c.phi_temp) * temp_eq
        + c.sigma_temp * noise[:, 6]
    )
    pressure = (
        c.pressure_base
        + c.phi_pressure * (hist["pressure"][:, 0] - c.pressure_base)
        + c.c_temp_pressure * (hist["temp_core"][:, 0] - c.temp_sp_nominal)
        + c.c_feed_pressure * (hist["feed_rate"][:, 0] - c.feed_base)
        + c.c_outlet_pressure * (hist["outlet_flow"][:, 1] - c.outlet_base)
        + c.sigma_pressure * noise[:, 7]
    )
    outlet = (
        c.outlet_base
        + c.phi_outlet * (hist["outlet_flow"][:, 0] - c.outlet_base)
        + c.c_feed_outlet * (hist["feed_rate"][:, 0] - c.feed_base)
        + c.c_pressure_outlet * (hist["pressure"][:, 0] - c.pressure_base)
        + c.c_fouling_outlet * hist["fouling_idx"][:, 1]
        + c.sigma_outlet * noise[:, 8]
    )
    wear = np.maximum(
        0.0,
        c.phi_wear * hist["wear"][:, 0]
        + c.c_temp_wear * np.maximum(0.0, hist["temp_core"][:, 0] - c.wear_temp_limit)
        + c.c_feed_wear * np.maximum(0.0, hist["feed_rate"][:, 1] - 40.0)
        + c.sigma_wear * noise[:, 9],
    )
    vibration = np.maximum(
        0.05,
        c.vib_base
        + c.phi_vib * (hist["vibration"][:, 0] - c.vib_base)
        + c.c_feed_vib * (hist["feed_rate"][:, 0] - c.feed_base)
        + c.c_wear_vib * hist["wear"][:, 0]
        + c.sigma_vib * noise[:, 10],
    )
    motor_current = np.maximum(
        0.5,
        c.curr_base
        + c.phi_curr * (hist["motor_current"][:, 0] - c.curr_base)
        + c.c_feed_curr * (hist["feed_rate"][:, 0] - c.feed_base)
        + c.c_wear_curr * hist["wear"][:, 0]
        + c.sigma_curr * noise[:, 11],
    )
    stress = np.maximum(
        0.0,
        c.phi_stress * hist["stress"][:, 0]
        + c.c_temp_stress * np.maximum(0.0, hist["temp_core"][:, 0] - c.stress_temp_limit)
        + c.c_wear_stress * hist["wear"][:, 0]
        + c.sigma_stress * noise[:, 12],
    )

    failed = stress >= 1.0
    maint = (t_next > 0) and (t_next % c.maintenance_period == 0)
    if np.any(failed):
        stress = np.where(failed, 0.0, stress)
        wear = np.where(failed, 0.0, wear)
    if maint:
        wear = np.where(~failed, 0.0, wear)

    updates = {
        "ambient_load": amb,
        "wear": wear,
        "stress": stress,
        "temp_sp": temp_sp,
        "coolant_flow": coolant,
        "feed_rate": feed,
        "aux_fan": aux_fan,
        "inlet_temp": inlet,
        "temp_core": temp_core,
        "pressure": pressure,
        "vibration": vibration,
        "motor_current": motor_current,
        "outlet_flow": outlet,
        "fouling_idx": fouling,
    }
    for name, val in updates.items():
        arr = hist[name]
        arr[:, 2] = arr[:, 1]
        arr[:, 1] = arr[:, 0]
        arr[:, 0] = val
    return new_int, failed, np.full_like(failed, maint, dtype=bool)


def build_true_graph(c: PlantConfig) -> CausalGraph:
    """Construct the exact lagged CausalGraph matching PlantConfig equations."""
    raw: list[tuple[str, str, int, float, bool]] = [
        ("ambient_load", "ambient_load", 1, c.phi_amb, True),
        ("ambient_load", "inlet_temp", 1, c.c_amb_inlet, True),
        ("inlet_temp", "inlet_temp", 1, c.phi_inlet, False),
        ("feed_rate", "feed_rate", 1, c.phi_feed, False),
        ("temp_core", "coolant_flow", 1, c.pi_kp + c.pi_ki, False),
        ("temp_sp", "coolant_flow", 1, -(c.pi_kp + c.pi_ki), False),
        ("temp_core", "aux_fan", 1, c.fan_gain * (1.0 - c.phi_fan), False),
        ("aux_fan", "aux_fan", 1, c.phi_fan, False),
        ("fouling_idx", "fouling_idx", 1, c.phi_fouling, False),
        ("feed_rate", "fouling_idx", 3, c.c_feed_fouling, False),
        ("temp_core", "temp_core", 1, c.phi_temp, False),
        ("inlet_temp", "temp_core", 1, (1.0 - c.phi_temp) * c.c_inlet_temp, False),
        ("feed_rate", "temp_core", 2, (1.0 - c.phi_temp) * c.c_feed_temp, False),
        ("coolant_flow", "temp_core", 2, (1.0 - c.phi_temp) * c.c_coolant_temp, False),
        ("fouling_idx", "temp_core", 2, (1.0 - c.phi_temp) * c.c_fouling_temp, False),
        ("pressure", "pressure", 1, c.phi_pressure, False),
        ("temp_core", "pressure", 1, c.c_temp_pressure, False),
        ("feed_rate", "pressure", 1, c.c_feed_pressure, False),
        ("outlet_flow", "pressure", 2, c.c_outlet_pressure, False),
        ("outlet_flow", "outlet_flow", 1, c.phi_outlet, False),
        ("feed_rate", "outlet_flow", 1, c.c_feed_outlet, False),
        ("pressure", "outlet_flow", 1, c.c_pressure_outlet, False),
        ("fouling_idx", "outlet_flow", 2, c.c_fouling_outlet, False),
        ("wear", "wear", 1, c.phi_wear, True),
        ("temp_core", "wear", 1, c.c_temp_wear, True),
        ("feed_rate", "wear", 2, c.c_feed_wear, True),
        ("vibration", "vibration", 1, c.phi_vib, False),
        ("feed_rate", "vibration", 1, c.c_feed_vib, False),
        ("wear", "vibration", 1, c.c_wear_vib, True),
        ("motor_current", "motor_current", 1, c.phi_curr, False),
        ("feed_rate", "motor_current", 1, c.c_feed_curr, False),
        ("wear", "motor_current", 1, c.c_wear_curr, True),
        ("stress", "stress", 1, c.phi_stress, True),
        ("temp_core", "stress", 1, c.c_temp_stress, True),
        ("wear", "stress", 1, c.c_wear_stress, True),
    ]
    if c.c_amb_feed != 0.0:
        raw.append(("ambient_load", "feed_rate", 1, c.c_amb_feed, True))
    edges = [
        CausalEdge(
            source=src,
            target=dst,
            lag=lag,
            sign=1 if coef >= 0 else -1,
            coefficient=float(coef),
            hidden_mediated=hid,
        )
        for src, dst, lag, coef, hid in raw
    ]
    return CausalGraph(
        nodes=list(ALL_VARS),
        observed_nodes=list(OBSERVED_VARS),
        hidden_nodes=list(HIDDEN_VARS),
        edges=edges,
    )
