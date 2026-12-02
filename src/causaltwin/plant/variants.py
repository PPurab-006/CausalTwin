"""Perturbed SCMPlant variants for generalization testing without tuning."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from causaltwin.plant.presets import get_preset_config
from causaltwin.plant.scm_plant import SCMPlant
from causaltwin.types import PresetName

_STRUCTURAL_CROSS_FIELDS: tuple[str, ...] = (
    "c_amb_inlet",
    "c_amb_feed",
    "pi_kp",
    "pi_ki",
    "fan_gain",
    "c_feed_fouling",
    "c_inlet_temp",
    "c_feed_temp",
    "c_coolant_temp",
    "c_fouling_temp",
    "c_temp_pressure",
    "c_feed_pressure",
    "c_outlet_pressure",
    "c_feed_outlet",
    "c_pressure_outlet",
    "c_fouling_outlet",
    "c_temp_wear",
    "c_feed_wear",
    "c_feed_vib",
    "c_wear_vib",
    "c_feed_curr",
    "c_wear_curr",
    "c_temp_stress",
    "c_wear_stress",
)


def perturbed(
    preset: PresetName = "medium",
    seed: int = 1001,
    scale: float = 0.2,
    plant_seed: int = 42,
) -> SCMPlant:
    """Return an SCMPlant with structural cross-coefficients perturbed by U(1-scale, 1+scale).

    Causal semantics: scales every structural cross-variable gain via an explicit
    `numpy.random.Generator` seeded by `seed` while keeping zero-effect decoy
    terms (e.g. `aux_fan -> temp_core`) identically zero and preserving `true_graph()`.
    """
    if scale < 0.0 or scale >= 1.0:
        raise ValueError(f"scale must be in [0.0, 1.0), got {scale}")
    base_cfg = get_preset_config(preset)
    rng = np.random.default_rng(seed)
    updates: dict[str, float] = {}
    for field_name in _STRUCTURAL_CROSS_FIELDS:
        val = float(getattr(base_cfg, field_name))
        if val != 0.0:
            factor = float(rng.uniform(1.0 - scale, 1.0 + scale))
            updates[field_name] = val * factor
    pert_cfg = replace(base_cfg, **updates)
    return SCMPlant(preset=preset, seed=plant_seed, config=pert_cfg)
