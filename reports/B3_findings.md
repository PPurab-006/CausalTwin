# Batch 3 Findings — Decision Layer & Epistemic Abstention

## 1. Risk Head (`features.py` & `risk.py`)
- Strictly causal 19-feature extractor (`features_at`, `assert_no_lookahead` verified) augmented with training-split `temp_core` quantile hinge splines (`[0.75, 0.85, 0.92, 0.96, 0.985]`) and 1D validation-logit Platt recalibration on `failure_within(H=15)`.
- Chronological 70/15/15 split test metrics across scenarios (`T=10000`):
  - `medium` (`seed=42`): AUC = `0.9008`, Brier = `0.05038`
  - `medium` (`seed=7`): AUC = `0.9272`, Brier = `0.06166`
  - `hard` (`seed=42`): AUC = `0.9260`, Brier = `0.06332`
  - `hard` (`seed=7`): AUC = `0.8539`, Brier = `0.09719`
  - `perturbed("medium", seed=1001, scale=0.2)`: AUC = `0.9231`, Brier = `0.05039`

## 2. Forward Member Simulation & Multi-Rate Calibration (`simulate.py` & `calibrate.py`)
- `do()` interventions cut the intervened knob's incoming structural equations and noise during `[start, start + duration)` using shared per-member Common Random Numbers (`n_mc=128`, vectorized `(n_vars, T, B, n_mc)` batching).
- Unidentified knobs (e.g., constant `temp_sp`, observational variance `0.0000`, `0/40` outgoing edges in B2) raise `UnidentifiedKnobError` in `simulate_member` and are surfaced in `EffectTable.unidentified_knobs` instead of returning a silent null effect.
- `calibrate_graph_for_simulation` resolves slow-knob (`cad > 1`) LOCF lag attenuation via minimum-residual lag selection on fresh knob transitions and refits slow targets (`cad > 1`) at native `C`-step transitions mapped back to 1-step dynamics.

## 3. Policy vs. Baselines & `tau` Trade-off (`reports/gate3_full.txt`)
Across 10 oracle-scored high-risk snapshots (`baseline_prob >= 0.30`) per seed (`T=10000`, 30 ensemble members, `dt_mean = 2.35s - 3.41s`):
- **`CorrelationBot`**: Selects the decoy `aux_fan` `100%` (`fan=1.000`) across all 5 runs (`medium`, `hard`, `perturbed`) with `mean_drop = 0.000`.
- **`SingleGraphBot`**: Acts aggressively (`7/10` to `10/10`) without abstention, yielding decoy `aux_fan` picks on `medium seed=42` (`fan=0.125`) and `hard seed=7` (`fan=0.556`), and causing net harm (`harm=0.111`) on `hard seed=42`.
- **`RobustTwin` (`tau=0.70`, `target_risk=0.10`, `r_low=0.15`)**:
  - `medium_nom`: acts on `7/20` snapshots (`seed=42`: `3/10` drop `0.310`; `seed=7`: `4/10` drop `0.433`) with **`0.000` harm** and **`0.000` `aux_fan` selection**, refusing `12/20` via `REFUSE_UNIDENTIFIED` (`temp_sp` flagged `12/12` times).
  - `hard_nom`: acts on `2/20` snapshots (`seed=42`: `2/10`, drop `0.530`, `harm=0.000`, `fan=0.000`; `seed=7`: safely refuses `10/10`).
  - `medium_pert` (`seed=1001, scale=0.2`, zero retuning): RiskHead transfers cleanly (`AUC=0.9231`), and `RobustTwin` safely abstains `10/10` (`REFUSE_UNIDENTIFIED`) under higher structural uncertainty.
- **Confidence threshold `tau` sweep (`{0.50, 0.60, 0.70, 0.80, 0.90}`)**:
  - On `hard`, lowering `tau` to `0.50` raises acted states to `4/20` but incurs `25%` harm (`harm=0.250`, `drop=0.275`), whereas `tau in [0.70, 0.80]` achieves `drop=0.530` with `0.000` harm.
  - On `medium`, raising `tau` from `0.50 -> 0.80` monotonically trades coverage (`9/20 -> 6/20`) for higher causal drop (`0.331 -> 0.423`) at `0.000` harm.

## 4. Implications for Batch 4 (Active Probing)
Because `temp_sp` is constant in observational logs (real cooling lever, never varied) and confounded `feed_rate` pathways exhibit member disagreement (`presence_gap` up to `0.637` on `feed_rate -> pressure` in high-risk diagnostics), `RobustTwin` frequently returns `REFUSE_UNIDENTIFIED` with `temp_sp` explicitly flagged alongside ranked disagreement edges (`contested_edges`) — providing exact targets for Batch 4 active probing.
