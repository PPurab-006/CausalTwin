# Batch 2 Findings — Ingestion, Lag-Only PCMCI, and Graph Ensemble

Source evaluation matrix: `reports/gate2_full.txt` (`medium` and `hard` presets, `T ∈ {5000, 20000}`, 3 plant seeds `[42, 7, 101]`, 40 block-bootstrap + multi-config ensemble members per run).

## 1. Knob Overlap & Multi-Rate Cadence (Task 0)
- Raising exogenous operator noise on `feed_rate` (`medium`: `1.1 -> 4.2`, residual/marginal std ratio `0.0965 -> 0.2089`; `hard`: `1.3 -> 5.8`, ratio `0.0966 -> 0.2007`) restored overlap above `0.15` while preserving all Batch 1 properties (`P1`–`P10` PASS).
- `temp_sp` is constant (`72.0 °C`, `ratio = 0.0000`) during un-intervened observational runs, so `temp_sp -> coolant_flow` is unidentifiable from passive logs alone and accounts for the ceiling recall of `6/7 = 0.857` on non-low-resolution observed edges.
- `coolant_flow` (`ratio = 0.0327` medium, `0.0413` hard) and `aux_fan` (`0.0659` medium, `0.0773` hard) remain low-overlap due to tight closed-loop PI and reactive policies.

## 2. Discovery Quality (`medium` vs `hard`)
- **`medium` (`T=5000, 20000`)**: Lag-agnostic headline precision `0.625–0.750`, recall `0.714–0.857`, F1 `0.667–0.800`, and `sign_accuracy = 1.000` across all 6 runs. `coolant_flow -> temp_core` stability is `1.00` on all 6 runs; `feed_rate -> temp_core` is `0.65–0.85` at `T=5000` and `0.93–0.97` at `T=20000`. Held-out `one_step_r2(temp_core)` is `0.991–0.993`.
- **`hard` (`T=5000, 20000`)**: Stronger PI feedback (`pi_kp=2.4`) and confounding (`c_amb_feed=11.0`) compress conditional signal: headline precision drops to `0.444–0.625`, recall `0.571–0.714`, sign accuracy `0.750–1.000`, and `coolant_flow -> temp_core` / `feed_rate -> temp_core` stabilities drop to `0.25–0.70`. This structural ambiguity across ensemble members (`mean_pairwise_jaccard ≈ 0.35–0.41`) provides the intended regime for Batch 3 abstention and Batch 4 active probing.

## 3. Decoy Resistance & Multi-Rate Surrogate Artifacts
- On 5 of 6 `medium` runs, `aux_fan -> temp_core` decoy stability stays at `0.03–0.15` (and `0.10–0.35` on `hard`). On `medium` `T=20000, seed=42`, decoy stability rose to `0.47` because at `T=20000` tiny surrogate leakage from 5-min LOCF variables becomes statistically significant at `q_fdr=0.10`.
- Multi-rate cadence mismatch (`inlet_temp`, `feed_rate` at 5 min LOCF vs `pressure`, `motor_current` at 1 min) allows fast sensors to act as partial proxies for unmeasured intra-5-min changes in `inlet_temp`/`feed_rate`, explaining why `pressure -> temp_core` and `motor_current -> temp_core` appear as the primary non-low-resolution false positives.

## 4. Ensemble Calibration & Wobble
- Aggregate stability calibration increases from `18.1%` true fraction in `[0.0, 0.2)` (`n=2191`) to `29.2%` in `[0.4, 0.6)` (`n=370`) and `48.4%` in `[0.8, 1.0]` (`n=477`, evaluated lag-exact across all observed pairs including low-resolution and LOCF-smeared lags).
- `mean_pairwise_jaccard` increases smoothly with sample size (`0.34–0.36` at `T=5000` to `0.39–0.41` at `T=20000`).
