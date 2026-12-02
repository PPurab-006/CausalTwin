# CausalTwin

CausalTwin is an ensemble-robust causal digital twin for heterogeneous industrial process telemetry (`1m`/`5m`/`15m` rates and alarms). Instead of trusting a single discovered graph, it maintains a block-bootstrap PCMCI ensemble of lagged linear-Gaussian simulators, executes calm-window PRBS active experiments (`ExplorationPhase`) to resolve unidentified levers and refute spurious decoys (`aux_fan -> temp_core`), and acts only when worst-20% expected benefit and bounded-harm thresholds hold across ensemble members (`Twin-v2`).

![CausalTwin Architecture](docs/architecture.svg)

## Quickstart & Commands

```bash
# Install (Python >= 3.10)
pip install -e ".[dev]"

# Run unit tests & verify frozen core
pytest -q
python3 scripts/freeze_core.py --verify

# Build cached demo stories & parse scoreboard, then launch UI/API server
python3 scripts/build_cache.py
python3 scripts/export_scoreboard.py
uvicorn causaltwin.service.app:app --host 127.0.0.1 --port 8000
```

- Fast smoke checks (used in tests/CI): `python3 scripts/build_cache.py --smoke`, `python3 scripts/measure_submission.py --smoke`, `python3 scripts/gate6.py`.

## Results & Reports

- Pooled Condition X evaluation ([DEV-1 medium](reports/B4_findings.md) & `gate5 --quick`): `Twin-v2` reaches `+0.280 [0.188, 0.381]` oracle failure-probability reduction (`0.59` oracle capture, `0.000` harm) vs `Twin-v1` `+0.118`, `SingleGraphBot` `+0.295 [0.194, 0.411]` (`paired diff -0.015 [-0.123, +0.072]`), and `CorrelationBot` `+0.000`.
- Machine-readable scoreboard: [data/scoreboard.json](data/scoreboard.json) parsed from [reports/gate5_full.txt](reports/gate5_full.txt) via [scripts/export_scoreboard.py](scripts/export_scoreboard.py).
- Core freeze hashes: [reports/core_manifest.json](reports/core_manifest.json); known limitations: [LIMITATIONS.md](LIMITATIONS.md).

## How We Validated

We enforced a strict three-tier seed protocol separating development (`DEV-1`: `medium {42,7}`, `hard {42,7}`; `DEV-2`: `medium {11,12,13}`, `hard {21,22}`, `perturbed(2001,11)`) from a one-shot sealed test set (`SEALED-2`: `medium {31,32,33}`, `hard {51,52}`, `perturbed(3001,31)`). Before `gate5` ran, Batch 5 preregistered all policy hyperparameters, and `scripts/gate5.py --sealed` refuses to run without human-created `reports/.allow_sealed2` and writes `reports/.sealed2_ran` to guarantee single execution; `scripts/freeze_core.py` cryptographically pins every core module before Batch 6 service/UI work.
