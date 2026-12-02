"""Demo script: hard preset observational correlation vs oracle causal effect per knob."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causaltwin.plant import SCMPlant  # noqa: E402
from causaltwin.types import Intervention  # noqa: E402


def main() -> None:
    """Print observational correlation with failure vs oracle do() effect on hard preset."""
    plant = SCMPlant(preset="hard", seed=42)
    df = plant.run(2500)
    horizon = 60
    fails = df["failure_event"].to_numpy()
    labels = np.array(
        [np.any(fails[i + 1 : i + 1 + horizon]) for i in range(len(df) - horizon)], dtype=float
    )
    sub = df.iloc[: len(labels)]

    probe = SCMPlant(preset="hard", seed=42)
    prone_snap = None
    for t in range(1500):
        probe.step()
        if t >= 100 and t % 20 == 0:
            s = probe.snapshot()
            if 0.35 <= probe.oracle_failure_prob(s, [], horizon=60, n_seeds=100) <= 0.90:
                prone_snap = s
                break
    if prone_snap is None:
        raise RuntimeError("No failure-prone snapshot found")

    base_prob = probe.oracle_failure_prob(prone_snap, [], horizon=60, n_seeds=200)
    knob_actions: list[tuple[str, str, Intervention]] = [
        (
            "aux_fan",
            "delta +20%",
            Intervention(target="aux_fan", kind="delta", value=20.0, start=0, duration=60),
        ),
        (
            "coolant_flow",
            "delta +15",
            Intervention(target="coolant_flow", kind="delta", value=15.0, start=0, duration=60),
        ),
        (
            "feed_rate",
            "delta -15",
            Intervention(target="feed_rate", kind="delta", value=-15.0, start=0, duration=60),
        ),
        (
            "temp_sp",
            "setpoint 65C",
            Intervention(target="temp_sp", kind="setpoint", value=65.0, start=0, duration=60),
        ),
    ]

    print(f"Hard Preset — Failure-Prone State Baseline P(fail in 60m) = {base_prob:.3f}")
    header = (
        f"{'Knob':<14} | {'Obs Corr w/ Fail':<18} | {'Intervention':<14} | "
        f"{'Oracle P(fail)':<14} | {'Causal Effect'}"
    )
    print(header)
    print("-" * 82)
    for knob, label, iv in knob_actions:
        series = sub[knob].to_numpy()
        obs_corr = (
            "0.000 (const)"
            if float(np.std(series)) < 1e-12
            else f"{float(np.corrcoef(series, labels)[0, 1]):+.3f}"
        )
        cf_prob = probe.oracle_failure_prob(prone_snap, [iv], horizon=60, n_seeds=200)
        eff = cf_prob - base_prob
        print(f"{knob:<14} | {obs_corr:<18} | {label:<14} | {cf_prob:<14.3f} | {eff:+.3f}")


if __name__ == "__main__":
    main()
