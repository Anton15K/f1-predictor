# F1 Podium Predictor

Predicts per-driver F1 podium probabilities, pre-race and lap-by-lap in-race.

See `docs/superpowers/specs/2026-04-18-f1-podium-predictor-design.md` for the design.

## Setup

Requires [uv](https://github.com/astral-sh/uv) and Python 3.12.

```bash
uv sync --extra dev
```

Clone the f1-dash repo into `./f1-dash` and the Kaggle "Formula 1 World Championship" dataset into `./F1 World Championship Archive/`.

## Commands

- Ingest CSVs into DuckDB: `uv run python -m f1pred.data.ingest`
- Train both models: `uv run python -m f1pred.models.train`
- Run the dashboard: `uv run uvicorn f1pred.serve.app:app --reload`
- Tests: `uv run pytest`
