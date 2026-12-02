"""Preset configurations (easy, medium, hard) and factory for SCMPlant."""

from __future__ import annotations

from dataclasses import dataclass

from causaltwin.types import KnobSpec, PresetName


@dataclass(frozen=True)
class PlantConfig:
    """Numerical parameters for SCMPlant structural equations.

    Causal semantics: controls confounding strength (ambient_load -> feed_rate),
    PI feedback gains (temp_core -> coolant_flow), process noise, and failure
    accumulation rates while keeping the causal structure uniform across presets.
    """

    preset: PresetName
    # Ambient load (hidden confounder)
    phi_amb: float = 0.94
    cycle_amp: float = 0.09
    cycle_period: float = 360.0
    sigma_amb: float = 0.22
    # Inlet temp
    inlet_base: float = 30.0
    phi_inlet: float = 0.65
    c_amb_inlet: float = 2.8
    sigma_inlet: float = 0.35
    # Feed rate (confounded by ambient_load)
    feed_base: float = 50.0
    phi_feed: float = 0.60
    c_amb_feed: float = 7.0
    sigma_feed: float = 1.2
    # PI controller on coolant_flow
    temp_sp_nominal: float = 72.0
    coolant_base: float = 40.0
    pi_kp: float = 1.6
    pi_ki: float = 0.06
    sigma_coolant: float = 0.5
    # Aux fan (reactive decoy)
    fan_base: float = 15.0
    fan_trigger_temp: float = 73.0
    fan_gain: float = 10.0
    phi_fan: float = 0.50
    sigma_fan: float = 0.4
    # Fouling index
    phi_fouling: float = 0.985
    c_feed_fouling: float = 0.00012
    fouling_clean: float = 0.003
    sigma_fouling: float = 0.002
    # Core temperature
    temp_offset: float = 56.5
    phi_temp: float = 0.65
    c_inlet_temp: float = 0.45
    c_feed_temp: float = 0.24
    c_coolant_temp: float = -0.26
    c_fouling_temp: float = 8.0
    sigma_temp: float = 0.45
    # Pressure
    pressure_base: float = 200.0
    phi_pressure: float = 0.60
    c_temp_pressure: float = 1.2
    c_feed_pressure: float = 0.6
    c_outlet_pressure: float = -0.5
    sigma_pressure: float = 1.0
    # Outlet flow
    outlet_base: float = 48.0
    phi_outlet: float = 0.55
    c_feed_outlet: float = 0.45
    c_pressure_outlet: float = 0.12
    c_fouling_outlet: float = -5.0
    sigma_outlet: float = 0.5
    # Wear (hidden)
    phi_wear: float = 0.990
    wear_temp_limit: float = 76.0
    c_temp_wear: float = 0.010
    c_feed_wear: float = 0.0010
    sigma_wear: float = 0.002
    # Vibration & motor current
    vib_base: float = 1.8
    phi_vib: float = 0.50
    c_feed_vib: float = 0.025
    c_wear_vib: float = 2.2
    sigma_vib: float = 0.06
    curr_base: float = 14.0
    phi_curr: float = 0.55
    c_feed_curr: float = 0.16
    c_wear_curr: float = 4.5
    sigma_curr: float = 0.2
    # Stress & failure (hidden)
    phi_stress: float = 0.880
    stress_temp_limit: float = 76.5
    c_temp_stress: float = 0.025
    c_wear_stress: float = 0.012
    sigma_stress: float = 0.003
    # Operational event thresholds
    alarm_high_temp: float = 78.0
    maintenance_period: int = 360
    action_event_delta: float = 0.8


DEFAULT_KNOB_SPECS: dict[str, KnobSpec] = {
    "temp_sp": KnobSpec(
        name="temp_sp",
        min=55.0,
        max=90.0,
        safe_min=65.0,
        safe_max=80.0,
        unit_cost=1.0,
        actionable=True,
    ),
    "coolant_flow": KnobSpec(
        name="coolant_flow",
        min=10.0,
        max=105.0,
        safe_min=20.0,
        safe_max=85.0,
        unit_cost=1.5,
        actionable=False,
    ),
    "feed_rate": KnobSpec(
        name="feed_rate",
        min=20.0,
        max=90.0,
        safe_min=35.0,
        safe_max=70.0,
        unit_cost=2.0,
        actionable=True,
    ),
    "aux_fan": KnobSpec(
        name="aux_fan",
        min=0.0,
        max=100.0,
        safe_min=0.0,
        safe_max=90.0,
        unit_cost=0.1,
        actionable=True,
    ),
}


PRESETS: dict[PresetName, PlantConfig] = {
    "easy": PlantConfig(
        preset="easy",
        c_amb_feed=0.0,
        c_amb_inlet=2.5,
        cycle_amp=0.07,
        sigma_amb=0.20,
        pi_kp=0.15,
        pi_ki=0.01,
        sigma_temp=0.40,
        sigma_feed=1.6,
        stress_temp_limit=72.8,
        c_temp_stress=0.032,
        c_wear_stress=0.015,
    ),
    "medium": PlantConfig(
        preset="medium",
        c_amb_feed=7.5,
        c_amb_inlet=3.0,
        cycle_amp=0.09,
        sigma_amb=0.22,
        pi_kp=1.5,
        pi_ki=0.05,
        sigma_temp=0.45,
        sigma_feed=4.2,
        stress_temp_limit=77.2,
        c_temp_stress=0.026,
        c_wear_stress=0.012,
    ),
    "hard": PlantConfig(
        preset="hard",
        c_amb_feed=11.0,
        c_amb_inlet=3.6,
        cycle_amp=0.105,
        sigma_amb=0.26,
        pi_kp=2.4,
        pi_ki=0.08,
        sigma_temp=0.60,
        sigma_feed=5.8,
        sigma_inlet=0.50,
        sigma_coolant=0.70,
        stress_temp_limit=78.0,
        c_temp_stress=0.032,
        c_wear_stress=0.008,
    ),
}


def get_preset_config(preset: PresetName = "medium") -> PlantConfig:
    """Return the PlantConfig for the given preset name."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Expected one of {list(PRESETS)}")
    return PRESETS[preset]
