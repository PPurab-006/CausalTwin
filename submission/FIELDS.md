# CausalTwin Submission Technical Fields

- **Run mode**: `smoke` (traceable to `/home/purab/Purab/Projects/competitions/claude-causaltwin/submission/telemetry_smoke` JSONL)
- **Models & Providers**: RiskHead = In-house L2-regularized logistic regression with hinge splines + Platt scaling; no neural training; Narrator = TemplateNarrator (deterministic; no ANTHROPIC_API_KEY configured)
- **Datasets**: In-house PCMCI-style PC + OLS ensemble (no external ML package); Synthetic SCMPlant generator + perturbed cross-coupling variants; None (HAI and TEP scoped only; not integrated)
- **Hardware**: `NVIDIA GeForce RTX 3050 4GB Laptop GPU` (VRAM `25/4096 MB`) — **GPU present, not used: the pipeline is CPU-only**.
- **End-to-End Scenario Latency**: `p50=3136.12 ms`, `p95=3820.50 ms`

## Per-Component Telemetry Latency (ms)
| Stage | Count | Mean (ms) | p95 (ms) | Total (ms) |
|---|---:|---:|---:|---:|
| `decision` | 3 | 406.00 | 553.98 | 1217.99 |
| `discovery` | 15 | 331.14 | 931.81 | 4967.06 |
| `e2e_scenario` | 3 | 2939.10 | 3820.50 | 8817.30 |
| `effects` | 3 | 404.47 | 552.24 | 1213.42 |
| `ensemble` | 3 | 830.51 | 939.21 | 2491.54 |
| `explore` | 3 | 445.61 | 503.42 | 1336.82 |
| `explore_phase` | 3 | 446.15 | 504.00 | 1338.45 |
| `logs_ingest` | 3 | 304.95 | 325.97 | 914.85 |
| `monitor` | 3 | 594.92 | 1185.08 | 1784.76 |
| `narrate` | 3 | 0.80 | 0.98 | 2.40 |
| `policy` | 3 | 405.64 | 553.61 | 1216.91 |
| `probe_exec` | 2 | 40.24 | 40.76 | 80.47 |
| `probe_plan` | 2 | 7.26 | 7.82 | 14.52 |
| `probe_update` | 4 | 28.38 | 36.65 | 113.53 |
| `risk_head` | 6 | 216.19 | 234.75 | 1297.15 |

## Token Usage Per Scenario
- `medium_s42`: `n/a (template narrator)`
- `hard_s42`: `n/a (template narrator)`
- `perturbed_s2001_11`: `n/a (template narrator)`
