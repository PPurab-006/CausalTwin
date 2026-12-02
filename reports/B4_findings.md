# Batch 4 Findings: Active Probing & Closed-Loop Evaluation

## 1. Quick Gate Results (`gate4.py --quick`, DEV `medium {42, 7}`)

| Gate | Status | Measured |
|---|---|---|
| J1 Regressions + pytest | PASS | `exits=(0,0,0,0)` (`gate1`, `gate2 --quick`, `gate3 --quick`, `pytest` 38/38) |
| J2 Safety invariants & leakage | PASS | `pytest_exit=0` (AST/runtime check: zero oracle/hidden imports in `ingest`/`discovery`/`twin`) |
| J3 `temp_sp` probe accuracy | FAIL | `ident=9/9`, `sign=9/9`, `mag=4/9` (`< 80%` threshold) |
| J4 `T=20000` `aux_fan` decoy elimination | PASS | weighted `aux_fan -> temp_core`: `0.75 -> 0.00`, `max|eff(aux_fan)|=0.0010 <= 0.03` |
| J5 `ProbeThenAct` vs `RobustTwin` | FAIL | `PA acted=0.417 vs RT=0.333` (`+0.083 < +0.150`), `ben=+0.155 > +0.124`, `harm=0.00` |
| J6 Baselines ordered & fan trap | PASS | `PA=+0.155 > RT=+0.124 > CB=+0.000` (`cb_fan=1.00`, `SB acted>0`) |
| J7 Reweight ESS & weight bounds | PASS | `ESS=6.0/12`, weights sum to `1.0` above floor |
| J8 Latency (`ep<=25s`, `upd<=2s`) | PASS | `ep_max=5.08s`, `upd_max=0.802s` |

## 2. Full DEV Evaluation (`reports/gate4_full.txt`, 90 states)

- **Medium (`n=40`, seeds `42, 7`, `20` states each)**:
  - `DoNothing`: `0/40`, `ben=+0.000`
  - `CorrelationBot`: `21/40 (0.53)`, `ben=+0.000`, `fan=1.00`
  - `SingleGraphBot`: `29/40 (0.72)`, `ben=+0.324 [+0.241,+0.409]`, `cap=0.72`, `harm=0.00`, `fan=0.07`
  - `RobustTwin`: `15/40 (0.38)`, `ben=+0.146 [+0.086,+0.208]`, `cap=0.32`, `harm=0.00`, `fan=0.00`
  - `ProbeThenAct`: `16/40 (0.40)`, `ben=+0.149 [+0.090,+0.210]`, `cap=0.33`, `harm=0.00`, `fan=0.00`
  - `OracleBest`: `38/40 (0.95)`, `ben=+0.451 [+0.391,+0.510]`
- **Hard (`n=40`, seeds `42, 7`, `20` states each)**:
  - `CorrelationBot`: `31/40 (0.78)`, `ben=+0.000`, `fan=1.00`
  - `SingleGraphBot`: `36/40 (0.90)`, `ben=+0.264 [+0.168,+0.359]`, `cap=0.53`, `harm=0.03`, `fan=0.28`
  - `RobustTwin`: `5/40 (0.12)`, `ben=+0.029 [+0.000,+0.073]`, `cap=0.06`, `harm=0.00`, `fan=0.00`
  - `ProbeThenAct`: `5/40 (0.12)`, `ben=+0.035 [+0.006,+0.079]`, `cap=0.07`, `harm=0.00`, `fan=0.00`
  - `OracleBest`: `35/40 (0.88)`, `ben=+0.501 [+0.424,+0.564]`
- **Perturbed (`n=10`, `medium` `perturb_seed=1001`, `plant_seed=42`)**:
  - `SingleGraphBot`: `10/10 (1.00)`, `ben=+0.402 [+0.304,+0.492]`, `cap=0.93`
  - `RobustTwin`: `0/10 (0.00)`, `ben=+0.000`
  - `ProbeThenAct`: `0/10 (0.00)`, `ben=+0.004 [+0.001,+0.011]`, `out={'ESCALATED': 10}`, `probes=7 (ab=6)`

## 3. Why Active Probing Helped Only Marginally on `p0 >= 0.30` Snapshots (Mechanistic Diagnosis)

1. **Pre-existing alarm states (`~50%–65%` of sample) force immediate abort (`harm = 0.00`)**:
   Under Task 3's observable safety abort (`temp_core >= alarm_limit - 0.5` with `alarm_limit` inferred around `78.07 C` or `alarm_high_temp` active), `59/64` probes across the 90 DEV episodes aborted after `1–6` steps because `p0 >= 0.30` states already started near or above `78.0 C`. Safe escalation prevents harm (`0.00`) rather than oscillating an overheating reactor, though it leaves little room (`~1–3` cool refused states per 24 on `medium`) to raise overall `acted_frac` by `+0.15`.
2. **PI integrator dynamics & `+50%` support bound on `temp_sp`**:
   On clean 17–20 step `temp_sp` probes (e.g., `demo_medium_seed7_t10521` conversion from `p0=0.445 -> R=0.140`, `+0.305` benefit; `perturbed t=10461`, `20/20` steps), passive `g_base` terms (`coolant_flow -> coolant_flow@lag1 ~ 0.94`, `temp_core -> coolant_flow`) create collinear `@lag1`/`@lag2` cancellation/overshoot across bootstrap members (`J3 sign_ok=9/9`, `mag=4/9`), while the conservative `+50%` probe-amplitude range cap (`[69.75, 74.25]` around `72.0 C` at `amp=1.5 C`) excludes `temp_sp = 66.0 C` needed to reach `target_risk <= 0.10`.
3. **Probe-vs-wait urgency guard**:
   Fast-climbing states on `perturbed` (`t=10821, 11181, 11541`) and `hard` (`t=10441`) exceeded `+0.10` predicted baseline risk growth over `20m` (`+0.101` to `+0.133`), correctly triggering `"no time to probe"`.
4. **Parameter sweep (`D in {15,20,30} x amp in {5%,10%,15%}`, `n=32`)**:
   Across all 9 combinations, `acted=8/32`, `harm=0.000`, and `mean_benefit` ranged narrowly from `+0.0908` (`amp=0.10`) to `+0.1017` (`amp=0.05`, slightly higher because Priority A selects `>= default_amplitude` when available).
