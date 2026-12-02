# Disclosure

## Roles & Models
- **Architect and prompt author**: Claude (Anthropic)
- **Builder**: Antigravity (Google DeepMind; underlying model: Google Gemini)
- **Architect comparison note**: Claude and Gemini were compared as architects during system design and review.
- **Narrator LLM (Batch 6)**: Anthropic Messages API (`claude-haiku-5-5` default via `CAUSALTWIN_LLM_MODEL` over stdlib `urllib.request`, optional via `ANTHROPIC_API_KEY`; falls back to deterministic `TemplateNarrator`), bounded by a strict numeric/variable `FactPack` grounding audit and used exclusively for post-decision narration (never discovery or control).

## Third-Party Libraries (Pinned)
- `numpy==2.3.5` (BSD-3-Clause)
- `scipy==1.18.0` (BSD-3-Clause)
- `pandas==3.0.5` (BSD-3-Clause)
- `pydantic==2.12.5` (MIT)
- `psutil==7.1.0` (BSD-3-Clause)
- `fastapi==0.165.0` (MIT)
- `uvicorn==0.55.0` (BSD-3-Clause)
- `pytest==9.0.2` (MIT, dev)
- `ruff==0.17.6` (MIT, dev)
- `httpx==0.29.0` (BSD-3-Clause, dev/test only)

## Third-Party Feasibility Spike Reference
- `tennessee-eastman-profbraatz` (`https://github.com/jkitchin/tennessee-eastman-profbraatz`, BSD-3-Clause), cloned into `third_party/tennessee-eastman-profbraatz` for the Batch 1 TEP feasibility spike (`spikes/tep_spike.py`).

## Originality Statement
all code under src/ was written during the hackathon; no prior code reused
method inspiration: PCMCI (Runge et al.), block bootstrap, Benjamini-Hochberg FDR; no code copied
