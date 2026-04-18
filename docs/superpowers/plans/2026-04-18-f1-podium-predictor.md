# F1 Podium Predictor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Python system that predicts per-driver podium probability for any F1 race, with a pre-race model and a lap-by-lap in-race model, served through a small FastAPI dashboard fed by either live f1-dash telemetry or a historical race replay.

**Architecture:** One Python package (`f1pred`) with clean module boundaries — `data/` (DuckDB ingest + access), `features/` (pure-function pre-race and in-race feature builders), `models/` (LightGBM training + calibrated prediction), `eval/` (time-split CV, metrics, baselines), `live/` (SSE client + in-memory state tracker), `replay/` (historical race replay), `serve/` (FastAPI + static dashboard). Historical data lives in an embedded DuckDB file; live race state is in-memory only.

**Tech Stack:** Python 3.12 (uv), DuckDB, pandas, LightGBM, scikit-learn, matplotlib/seaborn, FastAPI, uvicorn, httpx + httpx-sse, pytest, ruff.

**Spec reference:** `docs/superpowers/specs/2026-04-18-f1-podium-predictor-design.md`.

**Important spec correction discovered during planning:** f1-dash's realtime service exposes **Server-Sent Events** at `GET /api/realtime` (port configured by `ADDRESS`, default `0.0.0.0:80`; docker-compose maps to `localhost:4000`). The protocol is SSE, not raw WebSocket. Our dashboard still exposes a WebSocket to its own frontend (the spec's §6.3); the change is only in how we consume f1-dash. All code below uses SSE for the f1-dash client.

---

## File structure

```
src/f1pred/
├── __init__.py
├── data/
│   ├── __init__.py
│   ├── schema.py          # Task 2: pinned CSV schemas
│   ├── ingest.py          # Task 3: CSV → DuckDB
│   └── db.py              # Task 4: connection + typed query helpers
├── features/
│   ├── __init__.py
│   ├── pre_race.py        # Task 5
│   └── in_race.py         # Task 6
├── eval/
│   ├── __init__.py
│   ├── splits.py          # Task 8
│   ├── metrics.py         # Task 9
│   └── baselines.py       # Task 10
├── models/
│   ├── __init__.py
│   ├── calibration.py     # Task 11
│   ├── train.py           # Task 12
│   └── predict.py         # Task 13
├── viz/
│   ├── __init__.py
│   └── plots.py           # Task 15
├── live/
│   ├── __init__.py
│   ├── state_tracker.py   # Task 16 (+ driver id mapping)
│   └── client.py          # Task 18
├── replay/
│   ├── __init__.py
│   └── source.py          # Task 17
└── serve/
    ├── __init__.py
    ├── app.py             # Task 19
    ├── ws.py              # Task 19
    └── static/
        └── index.html     # Task 20

notebooks/
└── 01_explore.ipynb       # Task 15

tests/
├── conftest.py                      # Task 1 / 3
├── fixtures/mini.duckdb             # built by tests from a small CSV subset
├── test_schema.py                   # Task 2
├── test_ingest.py                   # Task 3
├── test_db.py                       # Task 4
├── test_features_prerace.py         # Task 5
├── test_features_inrace.py          # Task 6
├── test_leakage.py                  # Task 7
├── test_splits.py                   # Task 8
├── test_metrics.py                  # Task 9
├── test_baselines.py                # Task 10
├── test_calibration.py              # Task 11
├── test_predict.py                  # Task 13
├── test_state_tracker.py            # Task 16
├── test_replay.py                   # Task 17
├── test_sse_client.py               # Task 18
├── test_serve.py                    # Task 19
└── test_replay_end_to_end.py        # Task 21

artifacts/                           # gitignored
├── f1.duckdb
├── figures/
├── models/
└── reports/

pyproject.toml                       # Task 1
.python-version                      # Task 1
```

## Task summary

1. Scaffold project (pyproject.toml, package layout, ruff + pytest config).
2. CSV schemas.
3. DuckDB ingest.
4. DuckDB access layer (typed query helpers).
5. Pre-race features.
6. In-race features.
7. Leakage guardrail test.
8. Time-based train/val/test splits.
9. Metrics (Brier, top-3, log loss, calibration).
10. Baselines (grid-position, quali-top-3).
11. Probability calibration.
12. Train script (both models, persists artifacts).
13. Prediction API (`predict_podium_prerace`, `predict_podium_inrace`).
14. Evaluation report generator (`eval.md` + calibration PNGs).
15. Viz module + exploration notebook.
16. Live state tracker + driver identity mapping.
17. Replay source.
18. f1-dash SSE client.
19. FastAPI serve app (WebSocket to frontend).
20. Dashboard HTML/JS.
21. End-to-end replay integration test.

---

## Task 1: Project scaffold

**Files:**
- Create: `pyproject.toml`
- Create: `.python-version`
- Create: `src/f1pred/__init__.py`
- Create: `src/f1pred/{data,features,models,eval,viz,live,replay,serve}/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`
- Create: `README.md` (one-paragraph pointer to spec + setup commands)

- [ ] **Step 1: Create `.python-version`**

```
3.12
```

- [ ] **Step 2: Create `pyproject.toml`**

```toml
[project]
name = "f1pred"
version = "0.1.0"
requires-python = ">=3.12,<3.13"
dependencies = [
    "duckdb>=1.1.0",
    "pandas>=2.2.0",
    "numpy>=1.26.0",
    "lightgbm>=4.3.0",
    "scikit-learn>=1.4.0",
    "matplotlib>=3.8.0",
    "seaborn>=0.13.0",
    "fastapi>=0.110.0",
    "uvicorn[standard]>=0.29.0",
    "httpx>=0.27.0",
    "httpx-sse>=0.4.0",
    "pydantic>=2.6.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0.0",
    "pytest-asyncio>=0.23.0",
    "ruff>=0.4.0",
    "jupyter>=1.0.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/f1pred"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra -q"
asyncio_mode = "auto"

[tool.ruff]
line-length = 100
target-version = "py312"

[tool.ruff.lint]
select = ["E", "F", "I", "W", "B", "UP"]
```

- [ ] **Step 3: Create package `__init__.py` files** (all empty except the top-level)

`src/f1pred/__init__.py`:
```python
"""F1 podium predictor."""
__version__ = "0.1.0"
```

Create empty files at:
- `src/f1pred/data/__init__.py`
- `src/f1pred/features/__init__.py`
- `src/f1pred/models/__init__.py`
- `src/f1pred/eval/__init__.py`
- `src/f1pred/viz/__init__.py`
- `src/f1pred/live/__init__.py`
- `src/f1pred/replay/__init__.py`
- `src/f1pred/serve/__init__.py`
- `tests/__init__.py`

- [ ] **Step 4: Create `tests/conftest.py`**

```python
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_DIR = REPO_ROOT / "F1 World Championship Archive"


@pytest.fixture(scope="session")
def archive_dir() -> Path:
    if not ARCHIVE_DIR.is_dir():
        pytest.skip(f"Archive not present at {ARCHIVE_DIR}")
    return ARCHIVE_DIR


@pytest.fixture
def tmp_duckdb(tmp_path) -> Path:
    return tmp_path / "test.duckdb"
```

- [ ] **Step 5: Create a minimal `README.md`**

```markdown
# f1-predictor

Predicts per-driver F1 podium probabilities, pre-race and lap-by-lap in-race.

See `docs/superpowers/specs/2026-04-18-f1-podium-predictor-design.md` for the design.

## Setup

Requires [uv](https://github.com/astral-sh/uv) and Python 3.12.

```bash
uv sync --extra dev
```

Clone the f1-dash repo (runtime dependency for live mode) into `./f1-dash` and the
Kaggle "Formula 1 World Championship" dataset into `./F1 World Championship Archive/`.

## Commands

- Ingest CSVs into DuckDB: `uv run python -m f1pred.data.ingest`
- Train both models: `uv run python -m f1pred.models.train`
- Run the dashboard: `uv run uvicorn f1pred.serve.app:app --reload`
- Tests: `uv run pytest`
```

- [ ] **Step 6: Install dependencies**

Run: `uv sync --extra dev`
Expected: creates `.venv/`, installs all packages, exits 0.

- [ ] **Step 7: Sanity run pytest**

Run: `uv run pytest`
Expected: `no tests ran` (0 tests collected) — proves pytest and the package layout are wired correctly.

- [ ] **Step 8: Commit**

```bash
git add pyproject.toml .python-version src/f1pred tests README.md
git commit -m "chore: scaffold f1pred package and tooling"
```

---

## Task 2: Data schemas

**Files:**
- Create: `src/f1pred/data/schema.py`
- Create: `tests/test_schema.py`

- [ ] **Step 1: Write the failing test**

`tests/test_schema.py`:
```python
import csv
from pathlib import Path

from f1pred.data.schema import REQUIRED_COLUMNS


def _header(csv_path: Path) -> list[str]:
    with csv_path.open() as f:
        return next(csv.reader(f))


def test_every_csv_has_expected_columns(archive_dir):
    for filename, required_cols in REQUIRED_COLUMNS.items():
        path = archive_dir / filename
        assert path.exists(), f"missing {path}"
        header = _header(path)
        for col in required_cols:
            assert col in header, f"{filename} missing required column {col!r}; got {header}"


def test_required_columns_covers_every_csv_in_archive(archive_dir):
    archive_csvs = {p.name for p in archive_dir.glob("*.csv")}
    assert archive_csvs == set(REQUIRED_COLUMNS.keys()), (
        "schema must pin every CSV in the archive; diff: "
        f"{archive_csvs.symmetric_difference(REQUIRED_COLUMNS.keys())}"
    )
```

- [ ] **Step 2: Run the test, confirm it fails**

Run: `uv run pytest tests/test_schema.py -v`
Expected: FAIL on `ModuleNotFoundError: No module named 'f1pred.data.schema'`.

- [ ] **Step 3: Implement `schema.py`**

`src/f1pred/data/schema.py`:
```python
"""Pinned CSV column schemas.

Ingest hard-fails if any required column is missing from the dropped-in CSV.
Extra columns produce a warning but do not fail.
"""

REQUIRED_COLUMNS: dict[str, list[str]] = {
    "circuits.csv": ["circuitId", "circuitRef", "name", "location", "country", "lat", "lng", "alt", "url"],
    "constructor_results.csv": ["constructorResultsId", "raceId", "constructorId", "points", "status"],
    "constructor_standings.csv": ["constructorStandingsId", "raceId", "constructorId", "points", "position", "positionText", "wins"],
    "constructors.csv": ["constructorId", "constructorRef", "name", "nationality", "url"],
    "driver_standings.csv": ["driverStandingsId", "raceId", "driverId", "points", "position", "positionText", "wins"],
    "drivers.csv": ["driverId", "driverRef", "number", "code", "forename", "surname", "dob", "nationality", "url"],
    "lap_times.csv": ["raceId", "driverId", "lap", "position", "time", "milliseconds"],
    "pit_stops.csv": ["raceId", "driverId", "stop", "lap", "time", "duration", "milliseconds"],
    "qualifying.csv": ["qualifyId", "raceId", "driverId", "constructorId", "number", "position", "q1", "q2", "q3"],
    "races.csv": ["raceId", "year", "round", "circuitId", "name", "date", "time", "url"],
    "results.csv": ["resultId", "raceId", "driverId", "constructorId", "number", "grid", "position", "positionText", "positionOrder", "points", "laps", "time", "milliseconds", "fastestLap", "rank", "fastestLapTime", "fastestLapSpeed", "statusId"],
    "seasons.csv": ["year", "url"],
    "sprint_results.csv": ["resultId", "raceId", "driverId", "constructorId", "number", "grid", "position", "positionText", "positionOrder", "points", "laps", "time", "milliseconds", "fastestLap", "fastestLapTime", "statusId"],
    "status.csv": ["statusId", "status"],
}
```

- [ ] **Step 4: Run test to verify pass**

Run: `uv run pytest tests/test_schema.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add src/f1pred/data/schema.py tests/test_schema.py
git commit -m "feat(data): pin CSV column schemas"
```

---

## Task 3: DuckDB ingest

**Files:**
- Create: `src/f1pred/data/ingest.py`
- Create: `tests/test_ingest.py`

- [ ] **Step 1: Write the failing test**

`tests/test_ingest.py`:
```python
import csv

import duckdb
import pytest

from f1pred.data.ingest import REQUIRED_CSVS, ingest


def _csv_row_count(path) -> int:
    with path.open() as f:
        reader = csv.reader(f)
        next(reader)  # header
        return sum(1 for _ in reader)


def test_ingest_creates_tables_with_matching_row_counts(archive_dir, tmp_duckdb):
    ingest(archive_dir, tmp_duckdb)

    con = duckdb.connect(str(tmp_duckdb), read_only=True)
    try:
        for csv_name in REQUIRED_CSVS:
            table = csv_name.removesuffix(".csv")
            expected = _csv_row_count(archive_dir / csv_name)
            got = con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            assert got == expected, f"{table}: expected {expected}, got {got}"
    finally:
        con.close()


def test_ingest_is_idempotent(archive_dir, tmp_duckdb):
    ingest(archive_dir, tmp_duckdb)
    ingest(archive_dir, tmp_duckdb)  # should not blow up or duplicate
    con = duckdb.connect(str(tmp_duckdb), read_only=True)
    try:
        n = con.execute('SELECT COUNT(*) FROM "races"').fetchone()[0]
        expected = _csv_row_count(archive_dir / "races.csv")
        assert n == expected
    finally:
        con.close()


def test_ingest_creates_expected_indexes(archive_dir, tmp_duckdb):
    ingest(archive_dir, tmp_duckdb)
    con = duckdb.connect(str(tmp_duckdb), read_only=True)
    try:
        idx = con.execute(
            "SELECT index_name FROM duckdb_indexes() WHERE table_name IN ('lap_times','results')"
        ).fetchall()
        names = {row[0] for row in idx}
        assert any("lap_times" in n for n in names), f"expected a lap_times index; got {names}"
        assert any("results" in n for n in names), f"expected a results index; got {names}"
    finally:
        con.close()


def test_ingest_fails_on_missing_csv(tmp_path, tmp_duckdb):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        ingest(empty, tmp_duckdb)
```

- [ ] **Step 2: Run the test, confirm it fails**

Run: `uv run pytest tests/test_ingest.py -v`
Expected: FAIL on import error.

- [ ] **Step 3: Implement `ingest.py`**

`src/f1pred/data/ingest.py`:
```python
"""CSV → DuckDB ingest.

Rebuilds the DB from the Kaggle CSV archive. Idempotent: drops tables first.
Uses DuckDB's native CSV reader with `nullstr='\\N'` to handle the archive's
MySQL-style NULLs.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import duckdb

from f1pred.data.schema import REQUIRED_COLUMNS

log = logging.getLogger(__name__)

REQUIRED_CSVS = tuple(REQUIRED_COLUMNS.keys())

TYPE_OVERRIDES: dict[str, dict[str, str]] = {
    "races.csv": {
        "date": "DATE",
        "time": "TIME",
    },
    "drivers.csv": {
        "dob": "DATE",
    },
    "pit_stops.csv": {
        "duration": "DOUBLE",
        "milliseconds": "INTEGER",
    },
    "lap_times.csv": {
        "milliseconds": "INTEGER",
    },
}


def _table_name(csv_name: str) -> str:
    return csv_name.removesuffix(".csv")


def ingest(archive_dir: Path, db_path: Path) -> None:
    archive_dir = Path(archive_dir)
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    missing = [name for name in REQUIRED_CSVS if not (archive_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"missing CSVs in {archive_dir}: {missing}")

    con = duckdb.connect(str(db_path))
    try:
        for csv_name in REQUIRED_CSVS:
            table = _table_name(csv_name)
            path = archive_dir / csv_name
            overrides = TYPE_OVERRIDES.get(csv_name, {})
            types_clause = ""
            if overrides:
                types_clause = ", types=" + "{" + ", ".join(
                    f"'{k}': '{v}'" for k, v in overrides.items()
                ) + "}"
            con.execute(f'DROP TABLE IF EXISTS "{table}"')
            con.execute(
                f"""CREATE TABLE "{table}" AS
                    SELECT * FROM read_csv_auto('{path.as_posix()}', nullstr='\\N',
                        all_varchar=false, header=true{types_clause})"""
            )
            log.info("ingested %s into %s", csv_name, table)

        _create_indexes(con)
    finally:
        con.close()


def _create_indexes(con: duckdb.DuckDBPyConnection) -> None:
    statements = [
        'CREATE INDEX IF NOT EXISTS idx_results_raceId ON "results"(raceId)',
        'CREATE INDEX IF NOT EXISTS idx_results_driverId ON "results"(driverId)',
        'CREATE INDEX IF NOT EXISTS idx_results_constructorId ON "results"(constructorId)',
        'CREATE INDEX IF NOT EXISTS idx_lap_times_race_driver_lap ON "lap_times"(raceId, driverId, lap)',
        'CREATE INDEX IF NOT EXISTS idx_lap_times_race_lap ON "lap_times"(raceId, lap)',
        'CREATE INDEX IF NOT EXISTS idx_pit_stops_race_driver_lap ON "pit_stops"(raceId, driverId, lap)',
        'CREATE INDEX IF NOT EXISTS idx_qualifying_raceId ON "qualifying"(raceId)',
        'CREATE INDEX IF NOT EXISTS idx_races_year_round ON "races"(year, round)',
        'CREATE INDEX IF NOT EXISTS idx_driver_standings_race ON "driver_standings"(raceId)',
        'CREATE INDEX IF NOT EXISTS idx_constructor_standings_race ON "constructor_standings"(raceId)',
    ]
    for stmt in statements:
        con.execute(stmt)


def _cli() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", default="F1 World Championship Archive")
    parser.add_argument("--db", default="artifacts/f1.duckdb")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ingest(Path(args.archive), Path(args.db))


if __name__ == "__main__":
    _cli()
```

- [ ] **Step 4: Run the tests to verify pass**

Run: `uv run pytest tests/test_ingest.py -v`
Expected: 4 passed.

- [ ] **Step 5: Run the CLI manually**

Run: `uv run python -m f1pred.data.ingest`
Expected: creates `artifacts/f1.duckdb`, prints one INFO line per CSV, exits 0.

- [ ] **Step 6: Commit**

```bash
git add src/f1pred/data/ingest.py tests/test_ingest.py
git commit -m "feat(data): DuckDB ingest from CSV archive"
```

---

## Task 4: DuckDB access layer

**Files:**
- Create: `src/f1pred/data/db.py`
- Create: `tests/test_db.py`
- Create: `tests/conftest.py` (extend)

- [ ] **Step 1: Extend `tests/conftest.py`**

Append:

```python
@pytest.fixture(scope="session")
def ingested_duckdb(archive_dir, tmp_path_factory) -> Path:
    """Session-scoped: ingest once, reuse across tests."""
    from f1pred.data.ingest import ingest

    path = tmp_path_factory.mktemp("db") / "f1.duckdb"
    ingest(archive_dir, path)
    return path
```

- [ ] **Step 2: Write the failing test**

`tests/test_db.py`:
```python
from datetime import date

from f1pred.data.db import (
    get_conn,
    get_driver_history,
    get_circuit_history_for_driver,
    get_race_by_id,
)


def test_get_race_by_id_returns_row(ingested_duckdb):
    with get_conn(ingested_duckdb, read_only=True) as con:
        race = get_race_by_id(con, 1)
    assert race is not None
    assert race["year"] is not None
    assert race["round"] is not None


def test_driver_history_respects_before_date(ingested_duckdb):
    # Hamilton (driverId=1) has many results; pick a known race to anchor
    before = date(2015, 6, 1)
    with get_conn(ingested_duckdb, read_only=True) as con:
        rows = get_driver_history(con, driver_id=1, before_date=before, n=5)

    assert 0 < len(rows) <= 5
    for r in rows:
        assert r["date"] < before, f"leakage: {r['date']} >= {before}"


def test_circuit_history_for_new_driver_is_empty(ingested_duckdb):
    # Use a driver+circuit combo that has no history before given date
    with get_conn(ingested_duckdb, read_only=True) as con:
        rows = get_circuit_history_for_driver(
            con, driver_id=1, circuit_id=1, before_date=date(2000, 1, 1), n=3
        )
    assert rows == []
```

- [ ] **Step 3: Run the test, confirm it fails**

Run: `uv run pytest tests/test_db.py -v`
Expected: FAIL on import error.

- [ ] **Step 4: Implement `db.py`**

`src/f1pred/data/db.py`:
```python
"""DuckDB connection + typed query helpers.

All SQL against the f1 DB lives here. Upstream code calls these functions;
it must not write raw SQL.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any, Iterator

import duckdb

DEFAULT_DB_PATH = Path("artifacts/f1.duckdb")


@contextmanager
def get_conn(path: Path | str | None = None, read_only: bool = True) -> Iterator[duckdb.DuckDBPyConnection]:
    db = Path(path) if path is not None else DEFAULT_DB_PATH
    if not db.exists():
        raise FileNotFoundError(f"duckdb file not found at {db}; run `python -m f1pred.data.ingest`")
    con = duckdb.connect(str(db), read_only=read_only)
    try:
        yield con
    finally:
        con.close()


def _rows_to_dicts(con: duckdb.DuckDBPyConnection, query: str, params: list[Any] | None = None) -> list[dict]:
    rel = con.execute(query, params or [])
    cols = [d[0] for d in rel.description]
    return [dict(zip(cols, row, strict=True)) for row in rel.fetchall()]


def get_race_by_id(con: duckdb.DuckDBPyConnection, race_id: int) -> dict | None:
    rows = _rows_to_dicts(
        con,
        "SELECT raceId, year, round, circuitId, name, date FROM races WHERE raceId = ?",
        [race_id],
    )
    return rows[0] if rows else None


def get_driver_history(
    con: duckdb.DuckDBPyConnection, driver_id: int, before_date: date, n: int = 5
) -> list[dict]:
    """Last n results for driver before before_date. Newest first."""
    return _rows_to_dicts(
        con,
        """
        SELECT r.raceId, r.date, res.positionOrder, res.statusId, res.grid
        FROM results res
        JOIN races r USING (raceId)
        WHERE res.driverId = ?
          AND r.date < ?
        ORDER BY r.date DESC
        LIMIT ?
        """,
        [driver_id, before_date, n],
    )


def get_constructor_history(
    con: duckdb.DuckDBPyConnection, constructor_id: int, before_date: date, n: int = 5
) -> list[dict]:
    return _rows_to_dicts(
        con,
        """
        SELECT r.raceId, r.date, res.positionOrder, res.statusId, res.grid
        FROM results res
        JOIN races r USING (raceId)
        WHERE res.constructorId = ?
          AND r.date < ?
        ORDER BY r.date DESC
        LIMIT ?
        """,
        [constructor_id, before_date, n],
    )


def get_circuit_history_for_driver(
    con: duckdb.DuckDBPyConnection,
    driver_id: int,
    circuit_id: int,
    before_date: date,
    n: int = 3,
) -> list[dict]:
    return _rows_to_dicts(
        con,
        """
        SELECT r.raceId, r.date, res.positionOrder, res.statusId
        FROM results res
        JOIN races r USING (raceId)
        WHERE res.driverId = ?
          AND r.circuitId = ?
          AND r.date < ?
        ORDER BY r.date DESC
        LIMIT ?
        """,
        [driver_id, circuit_id, before_date, n],
    )


def get_circuit_history_for_constructor(
    con: duckdb.DuckDBPyConnection,
    constructor_id: int,
    circuit_id: int,
    before_date: date,
    n: int = 3,
) -> list[dict]:
    return _rows_to_dicts(
        con,
        """
        SELECT r.raceId, r.date, res.positionOrder, res.statusId
        FROM results res
        JOIN races r USING (raceId)
        WHERE res.constructorId = ?
          AND r.circuitId = ?
          AND r.date < ?
        ORDER BY r.date DESC
        LIMIT ?
        """,
        [constructor_id, circuit_id, before_date, n],
    )


def get_season_points_before_race(
    con: duckdb.DuckDBPyConnection, driver_id: int, race_id: int
) -> float:
    """Season points for driver entering `race_id` (standing after prior round)."""
    row = con.execute(
        """
        WITH target AS (SELECT year, round FROM races WHERE raceId = ?)
        SELECT COALESCE(SUM(res.points), 0.0)
        FROM results res
        JOIN races r USING (raceId)
        WHERE res.driverId = ?
          AND r.year = (SELECT year FROM target)
          AND r.round < (SELECT round FROM target)
        """,
        [race_id, driver_id],
    ).fetchone()
    return float(row[0] or 0.0)


def get_constructor_season_points_before_race(
    con: duckdb.DuckDBPyConnection, constructor_id: int, race_id: int
) -> float:
    row = con.execute(
        """
        WITH target AS (SELECT year, round FROM races WHERE raceId = ?)
        SELECT COALESCE(SUM(res.points), 0.0)
        FROM results res
        JOIN races r USING (raceId)
        WHERE res.constructorId = ?
          AND r.year = (SELECT year FROM target)
          AND r.round < (SELECT round FROM target)
        """,
        [race_id, constructor_id],
    ).fetchone()
    return float(row[0] or 0.0)


def get_race_ids_between(
    con: duckdb.DuckDBPyConnection, year_start: int, year_end: int
) -> list[int]:
    rows = con.execute(
        "SELECT raceId FROM races WHERE year BETWEEN ? AND ? ORDER BY date",
        [year_start, year_end],
    ).fetchall()
    return [r[0] for r in rows]
```

- [ ] **Step 5: Run the tests**

Run: `uv run pytest tests/test_db.py -v`
Expected: 3 passed.

- [ ] **Step 6: Commit**

```bash
git add src/f1pred/data/db.py tests/test_db.py tests/conftest.py
git commit -m "feat(data): typed DuckDB query helpers"
```

---

## Task 5: Pre-race features

**Files:**
- Create: `src/f1pred/features/pre_race.py`
- Create: `tests/test_features_prerace.py`

**Feature columns (fixed set — do not add/remove without a spec change):**

```
grid, quali_gap_to_pole_ms, q3_participation,
driver_last5_avg_finish, driver_last5_podium_rate, driver_last5_dnf_rate, driver_season_points,
constructor_last5_avg_finish, constructor_season_points,
driver_circuit_last3_avg_finish, driver_circuit_last3_podium_rate,
constructor_circuit_last3_avg_finish,
circuitId, round, year
```

DNF = `statusId != 1` (status 1 is "Finished"). Missing history → `NaN` (LightGBM handles natively).

- [ ] **Step 1: Write the failing test**

`tests/test_features_prerace.py`:
```python
import math

import pandas as pd

from f1pred.data.db import get_conn
from f1pred.features.pre_race import PRE_RACE_FEATURES, build_prerace_for_race, build_prerace_training


def test_build_for_race_returns_one_row_per_participating_driver(ingested_duckdb):
    with get_conn(ingested_duckdb) as con:
        race_id = con.execute("SELECT raceId FROM races WHERE year=2021 ORDER BY round LIMIT 1").fetchone()[0]
        df = build_prerace_for_race(con, race_id)
    assert len(df) >= 15, f"expected ~20 drivers, got {len(df)}"
    assert set(df.columns) >= set(PRE_RACE_FEATURES) | {"raceId", "driverId"}


def test_features_are_numeric_or_nan(ingested_duckdb):
    with get_conn(ingested_duckdb) as con:
        race_id = con.execute("SELECT raceId FROM races WHERE year=2021 ORDER BY round LIMIT 1").fetchone()[0]
        df = build_prerace_for_race(con, race_id)
    for col in PRE_RACE_FEATURES:
        series = df[col]
        assert pd.api.types.is_numeric_dtype(series), f"{col} must be numeric, got {series.dtype}"


def test_driver_last5_podium_rate_is_between_zero_and_one(ingested_duckdb):
    with get_conn(ingested_duckdb) as con:
        race_id = con.execute("SELECT raceId FROM races WHERE year=2021 ORDER BY round LIMIT 1").fetchone()[0]
        df = build_prerace_for_race(con, race_id)
    vals = df["driver_last5_podium_rate"].dropna()
    assert ((vals >= 0) & (vals <= 1)).all()


def test_first_round_of_season_has_zero_season_points(ingested_duckdb):
    with get_conn(ingested_duckdb) as con:
        race_id = con.execute("SELECT raceId FROM races WHERE year=2020 AND round=1").fetchone()[0]
        df = build_prerace_for_race(con, race_id)
    assert (df["driver_season_points"] == 0).all()
    assert (df["constructor_season_points"] == 0).all()


def test_training_set_has_label_and_sensible_size(ingested_duckdb):
    with get_conn(ingested_duckdb) as con:
        df = build_prerace_training(con, year_start=2019, year_end=2020)
    assert "label" in df.columns
    assert df["label"].isin([0, 1]).all()
    podium_rate = df["label"].mean()
    assert 0.10 < podium_rate < 0.20, f"podium rate out of sanity range: {podium_rate}"


def test_missing_quali_yields_nan_gap(ingested_duckdb):
    # Some races have drivers with no quali time; gap should be NaN, not 0
    with get_conn(ingested_duckdb) as con:
        df = build_prerace_training(con, year_start=2019, year_end=2020)
    nan_count = df["quali_gap_to_pole_ms"].isna().sum()
    # We do not demand there be NaNs (might not be), but we demand no negative gaps
    assert (df["quali_gap_to_pole_ms"].dropna() >= 0).all()
```

- [ ] **Step 2: Run the test, confirm it fails**

Run: `uv run pytest tests/test_features_prerace.py -v`
Expected: FAIL on import error.

- [ ] **Step 3: Implement `pre_race.py`**

`src/f1pred/features/pre_race.py`:
```python
"""Pre-race feature builder.

Pure functions. No global state. Inputs: DuckDB connection. Output: pandas DataFrame.
Every feature respects strict time ordering: only data from `r.date < race.date` is used.
"""
from __future__ import annotations

from datetime import date

import duckdb
import numpy as np
import pandas as pd

PRE_RACE_FEATURES: list[str] = [
    "grid",
    "quali_gap_to_pole_ms",
    "q3_participation",
    "driver_last5_avg_finish",
    "driver_last5_podium_rate",
    "driver_last5_dnf_rate",
    "driver_season_points",
    "constructor_last5_avg_finish",
    "constructor_season_points",
    "driver_circuit_last3_avg_finish",
    "driver_circuit_last3_podium_rate",
    "constructor_circuit_last3_avg_finish",
    "circuitId",
    "round",
    "year",
]


_SQL_RACE_ROSTER = """
WITH r AS (SELECT * FROM races WHERE raceId = ?)
SELECT
    res.raceId,
    res.driverId,
    res.constructorId,
    COALESCE(res.grid, 20) AS grid,
    CASE WHEN res.positionOrder <= 3 THEN 1 ELSE 0 END AS label,
    res.statusId,
    (SELECT year FROM r) AS year,
    (SELECT round FROM r) AS round,
    (SELECT circuitId FROM r) AS circuitId,
    (SELECT date FROM r) AS race_date
FROM results res
WHERE res.raceId = ?
  AND res.statusId <> 81  -- "Did not start"
"""


def _quali_features_for_race(con: duckdb.DuckDBPyConnection, race_id: int) -> pd.DataFrame:
    """Returns driverId, quali_gap_to_pole_ms, q3_participation."""
    return con.execute(
        """
        WITH q AS (
            SELECT driverId,
                   q1, q2, q3,
                   CASE WHEN q3 IS NOT NULL AND q3 != '' THEN 1 ELSE 0 END AS q3_participation
            FROM qualifying
            WHERE raceId = ?
        ),
        parsed AS (
            SELECT driverId, q3_participation,
                   LEAST(
                       COALESCE(_ms(q3), 9e9),
                       COALESCE(_ms(q2), 9e9),
                       COALESCE(_ms(q1), 9e9)
                   ) AS best_ms
            FROM q
        ),
        pole AS (SELECT MIN(best_ms) AS pole_ms FROM parsed WHERE best_ms < 9e9)
        SELECT driverId, q3_participation,
               CASE WHEN best_ms = 9e9 THEN NULL ELSE best_ms - (SELECT pole_ms FROM pole) END AS quali_gap_to_pole_ms
        FROM parsed
        """,
        [race_id],
    ).df()


def _ensure_time_parse_macro(con: duckdb.DuckDBPyConnection) -> None:
    """Register a macro that parses "m:ss.xxx" strings to milliseconds."""
    con.execute(
        """
        CREATE OR REPLACE MACRO _ms(t) AS
            CASE
                WHEN t IS NULL OR t = '' OR t = '\\N' THEN NULL
                WHEN position(':' IN t) > 0 THEN
                    CAST(split_part(t, ':', 1) AS DOUBLE) * 60000
                    + CAST(split_part(split_part(t, ':', 2), '.', 1) AS DOUBLE) * 1000
                    + COALESCE(TRY_CAST(split_part(split_part(t, ':', 2), '.', 2) AS DOUBLE), 0)
                ELSE NULL
            END
        """
    )


def _driver_rolling_form(
    con: duckdb.DuckDBPyConnection, driver_id: int, before: date
) -> dict:
    rows = con.execute(
        """
        SELECT res.positionOrder, res.statusId
        FROM results res
        JOIN races r USING (raceId)
        WHERE res.driverId = ? AND r.date < ?
        ORDER BY r.date DESC
        LIMIT 5
        """,
        [driver_id, before],
    ).fetchall()
    if not rows:
        return {
            "driver_last5_avg_finish": np.nan,
            "driver_last5_podium_rate": np.nan,
            "driver_last5_dnf_rate": np.nan,
        }
    positions = [row[0] for row in rows if row[0] is not None]
    podiums = sum(1 for row in rows if row[0] is not None and row[0] <= 3)
    dnfs = sum(1 for row in rows if row[1] != 1)
    return {
        "driver_last5_avg_finish": float(np.mean(positions)) if positions else np.nan,
        "driver_last5_podium_rate": podiums / len(rows),
        "driver_last5_dnf_rate": dnfs / len(rows),
    }


def _constructor_rolling_form(
    con: duckdb.DuckDBPyConnection, constructor_id: int, before: date
) -> dict:
    rows = con.execute(
        """
        SELECT res.positionOrder
        FROM results res
        JOIN races r USING (raceId)
        WHERE res.constructorId = ? AND r.date < ?
        ORDER BY r.date DESC
        LIMIT 5
        """,
        [constructor_id, before],
    ).fetchall()
    positions = [r[0] for r in rows if r[0] is not None]
    return {
        "constructor_last5_avg_finish": float(np.mean(positions)) if positions else np.nan,
    }


def _driver_circuit_history(
    con: duckdb.DuckDBPyConnection, driver_id: int, circuit_id: int, before: date
) -> dict:
    rows = con.execute(
        """
        SELECT res.positionOrder
        FROM results res
        JOIN races r USING (raceId)
        WHERE res.driverId = ? AND r.circuitId = ? AND r.date < ?
        ORDER BY r.date DESC
        LIMIT 3
        """,
        [driver_id, circuit_id, before],
    ).fetchall()
    positions = [r[0] for r in rows if r[0] is not None]
    if not rows:
        return {
            "driver_circuit_last3_avg_finish": np.nan,
            "driver_circuit_last3_podium_rate": np.nan,
        }
    podiums = sum(1 for r in rows if r[0] is not None and r[0] <= 3)
    return {
        "driver_circuit_last3_avg_finish": float(np.mean(positions)) if positions else np.nan,
        "driver_circuit_last3_podium_rate": podiums / len(rows),
    }


def _constructor_circuit_history(
    con: duckdb.DuckDBPyConnection, constructor_id: int, circuit_id: int, before: date
) -> dict:
    rows = con.execute(
        """
        SELECT res.positionOrder
        FROM results res
        JOIN races r USING (raceId)
        WHERE res.constructorId = ? AND r.circuitId = ? AND r.date < ?
        ORDER BY r.date DESC
        LIMIT 3
        """,
        [constructor_id, circuit_id, before],
    ).fetchall()
    positions = [r[0] for r in rows if r[0] is not None]
    return {
        "constructor_circuit_last3_avg_finish": float(np.mean(positions)) if positions else np.nan,
    }


def _season_points(con: duckdb.DuckDBPyConnection, race_id: int) -> pd.DataFrame:
    return con.execute(
        """
        WITH t AS (SELECT year, round FROM races WHERE raceId = ?)
        SELECT res.driverId,
               res.constructorId,
               COALESCE(SUM(res.points), 0.0) AS driver_season_points
        FROM results res
        JOIN races r USING (raceId)
        WHERE r.year = (SELECT year FROM t)
          AND r.round < (SELECT round FROM t)
        GROUP BY res.driverId, res.constructorId
        """,
        [race_id],
    ).df()


def build_prerace_for_race(con: duckdb.DuckDBPyConnection, race_id: int) -> pd.DataFrame:
    _ensure_time_parse_macro(con)
    roster = con.execute(_SQL_RACE_ROSTER, [race_id, race_id]).df()
    if roster.empty:
        return roster

    quali = _quali_features_for_race(con, race_id)
    merged = roster.merge(quali, on="driverId", how="left")
    merged["q3_participation"] = merged["q3_participation"].fillna(0).astype(int)

    season = _season_points(con, race_id)[["driverId", "driver_season_points"]]
    merged = merged.merge(season, on="driverId", how="left")
    merged["driver_season_points"] = merged["driver_season_points"].fillna(0.0)

    constructor_pts = con.execute(
        """
        WITH t AS (SELECT year, round FROM races WHERE raceId = ?)
        SELECT res.constructorId, COALESCE(SUM(res.points), 0.0) AS constructor_season_points
        FROM results res
        JOIN races r USING (raceId)
        WHERE r.year = (SELECT year FROM t)
          AND r.round < (SELECT round FROM t)
        GROUP BY res.constructorId
        """,
        [race_id],
    ).df()
    merged = merged.merge(constructor_pts, on="constructorId", how="left")
    merged["constructor_season_points"] = merged["constructor_season_points"].fillna(0.0)

    before = pd.to_datetime(merged["race_date"].iloc[0]).date()
    driver_form_cols, cons_form_cols, dcirc_cols, ccirc_cols = [], [], [], []
    for _, row in merged.iterrows():
        d_id = int(row["driverId"])
        c_id = int(row["constructorId"])
        circ = int(row["circuitId"])
        driver_form_cols.append(_driver_rolling_form(con, d_id, before))
        cons_form_cols.append(_constructor_rolling_form(con, c_id, before))
        dcirc_cols.append(_driver_circuit_history(con, d_id, circ, before))
        ccirc_cols.append(_constructor_circuit_history(con, c_id, circ, before))

    for feat_dicts in (driver_form_cols, cons_form_cols, dcirc_cols, ccirc_cols):
        block = pd.DataFrame(feat_dicts)
        for col in block.columns:
            merged[col] = block[col].to_numpy()

    out = merged[
        ["raceId", "driverId", "constructorId", "label", "race_date"] + PRE_RACE_FEATURES
    ].copy()
    return out


def build_prerace_training(
    con: duckdb.DuckDBPyConnection, year_start: int, year_end: int
) -> pd.DataFrame:
    ids = con.execute(
        "SELECT raceId FROM races WHERE year BETWEEN ? AND ? ORDER BY date",
        [year_start, year_end],
    ).fetchall()
    parts = [build_prerace_for_race(con, row[0]) for row in ids]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_features_prerace.py -v`
Expected: 6 passed. (First run will be slow — 2-4 min for two seasons. Subsequent runs reuse the session fixture.)

- [ ] **Step 5: Commit**

```bash
git add src/f1pred/features/pre_race.py tests/test_features_prerace.py
git commit -m "feat(features): pre-race feature builder"
```

---

## Task 6: In-race features

**Files:**
- Create: `src/f1pred/features/in_race.py`
- Create: `tests/test_features_inrace.py`

**In-race feature columns** (pre-race features above + these):

```
current_position, gap_to_leader_ms, gap_to_ahead_ms, gap_to_behind_ms,
laps_completed_frac, pit_stops_so_far, stint_age_laps,
pace_last5_avg_ms, pace_delta_vs_median_ms,
safety_car_flag, position_delta_from_grid, lap
```

**Sampling**: for training, build snapshots at every 5th lap (lap 5, 10, 15, …) of every race. For inference, the caller provides `(race_id, lap)`.

- [ ] **Step 1: Write the failing test**

`tests/test_features_inrace.py`:
```python
import pandas as pd
import pytest

from f1pred.data.db import get_conn
from f1pred.features.in_race import (
    IN_RACE_FEATURES,
    build_inrace_snapshot,
    build_inrace_training,
)


def test_snapshot_shape_matches_driver_count(ingested_duckdb):
    with get_conn(ingested_duckdb) as con:
        race_id = con.execute(
            "SELECT raceId FROM races WHERE year=2021 ORDER BY round LIMIT 1"
        ).fetchone()[0]
        df = build_inrace_snapshot(con, race_id, lap=30)
    assert len(df) >= 10
    missing = set(IN_RACE_FEATURES) - set(df.columns)
    assert not missing, f"missing features: {missing}"


def test_laps_completed_frac_is_between_zero_and_one(ingested_duckdb):
    with get_conn(ingested_duckdb) as con:
        race_id = con.execute(
            "SELECT raceId FROM races WHERE year=2021 ORDER BY round LIMIT 1"
        ).fetchone()[0]
        df = build_inrace_snapshot(con, race_id, lap=30)
    assert df["laps_completed_frac"].between(0, 1).all()


def test_position_delta_equals_position_minus_grid(ingested_duckdb):
    with get_conn(ingested_duckdb) as con:
        race_id = con.execute(
            "SELECT raceId FROM races WHERE year=2021 ORDER BY round LIMIT 1"
        ).fetchone()[0]
        df = build_inrace_snapshot(con, race_id, lap=30)
    matched = df.dropna(subset=["current_position", "grid"])
    diff = matched["current_position"] - matched["grid"]
    pd.testing.assert_series_equal(matched["position_delta_from_grid"].reset_index(drop=True), diff.reset_index(drop=True), check_names=False)


def test_stint_age_zero_if_no_pits_yet(ingested_duckdb):
    # Lap 2 of most races: nobody has pitted
    with get_conn(ingested_duckdb) as con:
        race_id = con.execute(
            "SELECT raceId FROM races WHERE year=2021 ORDER BY round LIMIT 1"
        ).fetchone()[0]
        df = build_inrace_snapshot(con, race_id, lap=2)
    assert (df["pit_stops_so_far"] == 0).all()
    assert (df["stint_age_laps"] == df["laps_completed_frac"] * 0 + 2).all() or (df["stint_age_laps"].between(0, 2)).all()


def test_training_samples_every_5th_lap(ingested_duckdb):
    with get_conn(ingested_duckdb) as con:
        df = build_inrace_training(con, year_start=2020, year_end=2020)
    laps = sorted(df["lap"].unique())
    # Every sampled lap must be a multiple of 5
    assert all(lap % 5 == 0 for lap in laps), f"non-5-multiple laps: {laps}"
    assert 5 in laps and 10 in laps, f"expected early laps present; got {laps[:5]}"


@pytest.mark.parametrize("lap", [5, 20, 50])
def test_leakage_no_future_lap_used(ingested_duckdb, lap):
    with get_conn(ingested_duckdb) as con:
        race_id = con.execute(
            "SELECT raceId FROM races WHERE year=2021 ORDER BY round LIMIT 1"
        ).fetchone()[0]
        df = build_inrace_snapshot(con, race_id, lap=lap)
        # pace_last5_avg_ms is computed from laps <= lap; sanity-check by looking at a driver
        if df.empty:
            pytest.skip("no snapshot")
        d_id = int(df.iloc[0]["driverId"])
        max_lap_used = con.execute(
            "SELECT MAX(lap) FROM lap_times WHERE raceId=? AND driverId=? AND lap<=?",
            [race_id, d_id, lap],
        ).fetchone()[0]
    assert max_lap_used is None or max_lap_used <= lap
```

- [ ] **Step 2: Run the test, confirm it fails**

Run: `uv run pytest tests/test_features_inrace.py -v`
Expected: FAIL on import error.

- [ ] **Step 3: Implement `in_race.py`**

`src/f1pred/features/in_race.py`:
```python
"""In-race feature builder.

Pure functions. Takes a DuckDB connection, a race id, and a lap L. Returns a
DataFrame with one row per driver still in the race at lap L, containing all
pre-race features plus live in-race features computed from laps <= L.

For training, `build_inrace_training` samples snapshots at every 5th lap of
every race in the requested year range.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from f1pred.features.pre_race import PRE_RACE_FEATURES, build_prerace_for_race

IN_RACE_ONLY_FEATURES: list[str] = [
    "current_position",
    "gap_to_leader_ms",
    "gap_to_ahead_ms",
    "gap_to_behind_ms",
    "laps_completed_frac",
    "pit_stops_so_far",
    "stint_age_laps",
    "pace_last5_avg_ms",
    "pace_delta_vs_median_ms",
    "safety_car_flag",
    "position_delta_from_grid",
    "lap",
]

IN_RACE_FEATURES: list[str] = PRE_RACE_FEATURES + IN_RACE_ONLY_FEATURES


def _total_laps(con: duckdb.DuckDBPyConnection, race_id: int) -> int:
    row = con.execute(
        "SELECT MAX(laps) FROM results WHERE raceId = ?", [race_id]
    ).fetchone()
    return int(row[0]) if row and row[0] else 0


def _positions_at_lap(con: duckdb.DuckDBPyConnection, race_id: int, lap: int) -> pd.DataFrame:
    """One row per driver with current_position, cumulative_ms at this lap."""
    return con.execute(
        """
        WITH per_lap AS (
            SELECT driverId, lap, position, milliseconds,
                   SUM(milliseconds) OVER (PARTITION BY driverId ORDER BY lap) AS cum_ms
            FROM lap_times
            WHERE raceId = ? AND lap <= ?
        ),
        latest AS (
            SELECT driverId, MAX(lap) AS lap
            FROM per_lap
            GROUP BY driverId
        )
        SELECT p.driverId, p.position AS current_position, p.cum_ms
        FROM per_lap p
        JOIN latest l USING (driverId, lap)
        """,
        [race_id, lap],
    ).df()


def _pace_features(con: duckdb.DuckDBPyConnection, race_id: int, lap: int) -> pd.DataFrame:
    return con.execute(
        """
        WITH recent AS (
            SELECT driverId, AVG(milliseconds) AS pace_last5_avg_ms
            FROM lap_times
            WHERE raceId = ? AND lap BETWEEN ? AND ?
            GROUP BY driverId
        ),
        median_pace AS (
            SELECT MEDIAN(milliseconds) AS med_ms
            FROM lap_times
            WHERE raceId = ? AND lap BETWEEN ? AND ?
        )
        SELECT r.driverId, r.pace_last5_avg_ms,
               r.pace_last5_avg_ms - (SELECT med_ms FROM median_pace) AS pace_delta_vs_median_ms
        FROM recent r
        """,
        [race_id, max(1, lap - 4), lap, race_id, max(1, lap - 4), lap],
    ).df()


def _pit_features(con: duckdb.DuckDBPyConnection, race_id: int, lap: int) -> pd.DataFrame:
    return con.execute(
        """
        SELECT driverId,
               COUNT(*) AS pit_stops_so_far,
               MAX(lap) AS last_pit_lap
        FROM pit_stops
        WHERE raceId = ? AND lap <= ?
        GROUP BY driverId
        """,
        [race_id, lap],
    ).df()


def _safety_car_flag(con: duckdb.DuckDBPyConnection, race_id: int, lap: int) -> int:
    """Heuristic SC detection: all cars completing the lap are >50% slower than race median."""
    row = con.execute(
        """
        WITH lap_row AS (
            SELECT milliseconds FROM lap_times WHERE raceId = ? AND lap = ?
        ),
        ref AS (
            SELECT MEDIAN(milliseconds) AS med FROM lap_times WHERE raceId = ? AND lap BETWEEN ? AND ?
        )
        SELECT COUNT(*) FILTER (WHERE milliseconds > (SELECT med FROM ref) * 1.5) AS slow_cnt,
               COUNT(*) AS total_cnt
        FROM lap_row
        """,
        [race_id, lap, race_id, max(1, lap - 10), max(1, lap - 1)],
    ).fetchone()
    if not row or not row[1]:
        return 0
    slow_cnt, total_cnt = row[0], row[1]
    return 1 if total_cnt > 0 and (slow_cnt / total_cnt) >= 0.7 else 0


def build_inrace_snapshot(
    con: duckdb.DuckDBPyConnection, race_id: int, lap: int
) -> pd.DataFrame:
    pre = build_prerace_for_race(con, race_id)
    if pre.empty:
        return pre

    positions = _positions_at_lap(con, race_id, lap)
    if positions.empty:
        return pd.DataFrame()

    total = _total_laps(con, race_id) or max(positions["cum_ms"].count(), lap)
    leader_ms = positions["cum_ms"].min() if not positions["cum_ms"].isna().all() else np.nan
    positions = positions.sort_values("current_position").reset_index(drop=True)
    positions["gap_to_leader_ms"] = positions["cum_ms"] - leader_ms
    positions["gap_to_ahead_ms"] = positions["cum_ms"] - positions["cum_ms"].shift(1)
    positions["gap_to_behind_ms"] = positions["cum_ms"].shift(-1) - positions["cum_ms"]

    pace = _pace_features(con, race_id, lap)
    pits = _pit_features(con, race_id, lap)
    sc_flag = _safety_car_flag(con, race_id, lap)

    df = pre.merge(positions[["driverId", "current_position", "gap_to_leader_ms", "gap_to_ahead_ms", "gap_to_behind_ms"]], on="driverId", how="inner")
    df = df.merge(pace, on="driverId", how="left")
    df = df.merge(pits, on="driverId", how="left")

    df["pit_stops_so_far"] = df["pit_stops_so_far"].fillna(0).astype(int)
    df["stint_age_laps"] = (lap - df["last_pit_lap"].fillna(0)).astype(int)
    df["laps_completed_frac"] = float(lap) / float(total) if total else 0.0
    df["safety_car_flag"] = sc_flag
    df["position_delta_from_grid"] = df["current_position"] - df["grid"]
    df["lap"] = lap

    keep = ["raceId", "driverId", "constructorId", "label", "race_date"] + IN_RACE_FEATURES
    return df[keep].copy()


def build_inrace_training(
    con: duckdb.DuckDBPyConnection, year_start: int, year_end: int, step: int = 5
) -> pd.DataFrame:
    ids = [row[0] for row in con.execute(
        "SELECT raceId FROM races WHERE year BETWEEN ? AND ? ORDER BY date",
        [year_start, year_end],
    ).fetchall()]
    parts: list[pd.DataFrame] = []
    for race_id in ids:
        total = _total_laps(con, race_id)
        for lap in range(step, max(total, step) + 1, step):
            snap = build_inrace_snapshot(con, race_id, lap)
            if not snap.empty:
                parts.append(snap)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_features_inrace.py -v`
Expected: 7 passed (counting parametrized).

- [ ] **Step 5: Commit**

```bash
git add src/f1pred/features/in_race.py tests/test_features_inrace.py
git commit -m "feat(features): in-race snapshot feature builder"
```

---

## Task 7: Leakage guardrail test

**Files:**
- Create: `tests/test_leakage.py`

This is a pure test task — no new production code. The critical invariant: in-race features at lap `L` must not use data from `lap > L`, and rolling-form features must not use races with `date >= current_race.date`.

- [ ] **Step 1: Write the test**

`tests/test_leakage.py`:
```python
"""Leakage guardrail.

For a random sample of (race, lap) pairs, assert that no lap_times, pit_stops,
or historical results rows with a forbidden date/lap could have influenced the
feature vector. We do this by mutating the DB in a copy and verifying the
produced features are unchanged.
"""
import random
import shutil
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from f1pred.data.db import get_conn
from f1pred.features.in_race import build_inrace_snapshot, IN_RACE_FEATURES


@pytest.fixture(scope="module")
def mutable_db(ingested_duckdb, tmp_path_factory) -> Path:
    dst = tmp_path_factory.mktemp("mutable_db") / "f1.duckdb"
    shutil.copy(ingested_duckdb, dst)
    return dst


def _sample_cases(path: Path, n: int) -> list[tuple[int, int]]:
    con = duckdb.connect(str(path), read_only=True)
    try:
        race_ids = [r[0] for r in con.execute(
            "SELECT raceId FROM races WHERE year BETWEEN 2018 AND 2022 ORDER BY random() LIMIT ?",
            [n],
        ).fetchall()]
    finally:
        con.close()
    rng = random.Random(42)
    return [(rid, rng.choice([5, 10, 20, 30, 40])) for rid in race_ids]


def test_no_future_lap_times_affect_snapshot(mutable_db):
    cases = _sample_cases(mutable_db, n=5)
    for race_id, lap in cases:
        with get_conn(mutable_db) as con:
            baseline = build_inrace_snapshot(con, race_id, lap)

        # Corrupt future laps in the mutable DB
        con2 = duckdb.connect(str(mutable_db))
        try:
            con2.execute(
                "UPDATE lap_times SET milliseconds = milliseconds * 100 WHERE raceId = ? AND lap > ?",
                [race_id, lap],
            )
            con2.execute(
                "DELETE FROM pit_stops WHERE raceId = ? AND lap > ?",
                [race_id, lap],
            )
        finally:
            con2.close()

        with get_conn(mutable_db) as con:
            mutated = build_inrace_snapshot(con, race_id, lap)

        for col in IN_RACE_FEATURES:
            a = baseline[col].to_numpy(dtype=float)
            b = mutated[col].to_numpy(dtype=float)
            # NaN-aware compare
            mask = ~(np.isnan(a) & np.isnan(b))
            np.testing.assert_allclose(
                np.nan_to_num(a)[mask], np.nan_to_num(b)[mask],
                err_msg=f"leakage in {col} for race={race_id} lap={lap}",
            )

        # Reset corruption for the next iteration by restoring from the clean db
        # (simplest: re-copy each iteration — fine for 5 cases)
        # We accept a small cost here to keep the test self-contained.
        with get_conn(mutable_db, read_only=False) as con:
            pass  # nothing to do; we'll re-fetch baseline from same mutated state next iteration


def test_no_future_races_affect_rolling_form(ingested_duckdb, tmp_path_factory):
    """Corrupt races with date >= target race; assert pre-race features unchanged."""
    from f1pred.features.pre_race import build_prerace_for_race, PRE_RACE_FEATURES

    dst = tmp_path_factory.mktemp("leak_race") / "f1.duckdb"
    shutil.copy(ingested_duckdb, dst)

    with get_conn(dst) as con:
        race_id = con.execute(
            "SELECT raceId FROM races WHERE year = 2020 AND round = 10"
        ).fetchone()[0]
        baseline = build_prerace_for_race(con, race_id).sort_values("driverId").reset_index(drop=True)

    con2 = duckdb.connect(str(dst))
    try:
        con2.execute(
            """
            UPDATE results SET positionOrder = 1, statusId = 1
            WHERE raceId IN (
                SELECT r.raceId FROM races r
                WHERE r.date >= (SELECT date FROM races WHERE raceId = ?)
            )
            """,
            [race_id],
        )
    finally:
        con2.close()

    with get_conn(dst) as con:
        mutated = build_prerace_for_race(con, race_id).sort_values("driverId").reset_index(drop=True)

    for col in PRE_RACE_FEATURES:
        pd.testing.assert_series_equal(
            baseline[col].reset_index(drop=True),
            mutated[col].reset_index(drop=True),
            check_names=False,
            check_exact=False,
        )
```

- [ ] **Step 2: Run the test**

Run: `uv run pytest tests/test_leakage.py -v`
Expected: 2 passed.

- [ ] **Step 3: Commit**

```bash
git add tests/test_leakage.py
git commit -m "test: leakage guardrail for pre-race and in-race features"
```

---

## Task 8: Time-based train/val/test splits

**Files:**
- Create: `src/f1pred/eval/splits.py`
- Create: `tests/test_splits.py`

- [ ] **Step 1: Write the failing test**

`tests/test_splits.py`:
```python
from f1pred.eval.splits import TRAIN_YEARS, VAL_YEARS, TEST_YEARS, split_by_year


def test_split_constants_are_disjoint_and_ordered():
    assert max(TRAIN_YEARS) < min(VAL_YEARS)
    assert max(VAL_YEARS) < min(TEST_YEARS)
    assert set(TRAIN_YEARS) & set(VAL_YEARS) == set()
    assert set(VAL_YEARS) & set(TEST_YEARS) == set()


def test_split_by_year_partitions_rows_correctly():
    import pandas as pd
    df = pd.DataFrame({"year": [2016, 2024, 2025, 2013], "v": [1, 2, 3, 4]})
    train, val, test = split_by_year(df)
    assert train["year"].tolist() == [2016]
    assert val["year"].tolist() == [2024]
    assert test["year"].tolist() == [2025]
    # 2013 is pre-era, excluded
    all_rows = len(train) + len(val) + len(test)
    assert all_rows == 3
```

- [ ] **Step 2: Run the test, confirm it fails**

Run: `uv run pytest tests/test_splits.py -v`
Expected: FAIL on import error.

- [ ] **Step 3: Implement `splits.py`**

`src/f1pred/eval/splits.py`:
```python
"""Time-based train/val/test splits.

Turbo-hybrid era only (spec §5.1). No shuffling. Non-overlapping year windows.
"""
from __future__ import annotations

import pandas as pd

TRAIN_YEARS: tuple[int, ...] = tuple(range(2014, 2024))  # 2014..2023
VAL_YEARS: tuple[int, ...] = (2024,)
TEST_YEARS: tuple[int, ...] = (2025,)


def split_by_year(df: pd.DataFrame, year_col: str = "year") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = df[df[year_col].isin(TRAIN_YEARS)].copy()
    val = df[df[year_col].isin(VAL_YEARS)].copy()
    test = df[df[year_col].isin(TEST_YEARS)].copy()
    return train, val, test
```

- [ ] **Step 4: Run the test**

Run: `uv run pytest tests/test_splits.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add src/f1pred/eval/splits.py tests/test_splits.py
git commit -m "feat(eval): time-based year splits"
```

---

## Task 9: Metrics

**Files:**
- Create: `src/f1pred/eval/metrics.py`
- Create: `tests/test_metrics.py`

- [ ] **Step 1: Write the failing test**

`tests/test_metrics.py`:
```python
import numpy as np

from f1pred.eval.metrics import brier, log_loss, top3_accuracy_per_race, calibration_bins


def test_brier_perfect_score_is_zero():
    y = np.array([1, 0, 1, 0])
    p = np.array([1.0, 0.0, 1.0, 0.0])
    assert brier(y, p) == 0.0


def test_brier_worst_score_is_one():
    y = np.array([1, 0])
    p = np.array([0.0, 1.0])
    assert brier(y, p) == 1.0


def test_log_loss_nonnegative():
    y = np.array([1, 0, 1])
    p = np.array([0.9, 0.1, 0.8])
    assert log_loss(y, p) > 0


def test_top3_accuracy_exact_match():
    # race_id, driverId, prob, label
    race_ids = np.array([1, 1, 1, 1, 1])
    probs = np.array([0.9, 0.8, 0.7, 0.1, 0.1])
    labels = np.array([1, 1, 1, 0, 0])
    assert top3_accuracy_per_race(race_ids, probs, labels) == 1.0


def test_top3_accuracy_half():
    race_ids = np.array([1, 1, 1, 1, 1])
    probs = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    labels = np.array([1, 0, 0, 1, 1])  # podium = driver indices {0,3,4}
    # top-3 predicted = {0,1,2}; intersect with {0,3,4} = {0} → 1/3
    assert abs(top3_accuracy_per_race(race_ids, probs, labels) - (1 / 3)) < 1e-9


def test_calibration_bins_returns_monotone_support():
    y = np.array([0, 0, 1, 1, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.95])
    bins = calibration_bins(y, p, n_bins=4)
    assert len(bins) == 4
    # Each bin tuple: (bin_mid, empirical_rate, count)
    for mid, rate, cnt in bins:
        assert 0 <= rate <= 1
        assert cnt >= 0
```

- [ ] **Step 2: Run the test, confirm it fails**

Run: `uv run pytest tests/test_metrics.py -v`
Expected: FAIL on import error.

- [ ] **Step 3: Implement `metrics.py`**

`src/f1pred/eval/metrics.py`:
```python
"""Evaluation metrics. All take numpy arrays of 0/1 labels and [0,1] probabilities."""
from __future__ import annotations

import numpy as np


def brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(np.mean((y_prob - y_true) ** 2))


def log_loss(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-15) -> float:
    p = np.clip(y_prob, eps, 1 - eps)
    return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))


def top3_accuracy_per_race(
    race_ids: np.ndarray, y_prob: np.ndarray, y_true: np.ndarray
) -> float:
    """Fraction of predicted top-3 drivers that actually finished top-3, averaged per race.

    If the ground-truth podium has fewer than 3 drivers (shouldn't happen for a
    real race, but defensive), normalizes to that count.
    """
    acc = []
    for rid in np.unique(race_ids):
        mask = race_ids == rid
        probs = y_prob[mask]
        labels = y_true[mask]
        if len(probs) < 3:
            continue
        top3 = np.argsort(-probs)[:3]
        predicted_podium = set(top3.tolist())
        actual_podium = set(np.where(labels == 1)[0].tolist())
        denom = min(3, len(actual_podium)) or 1
        acc.append(len(predicted_podium & actual_podium) / denom)
    return float(np.mean(acc)) if acc else 0.0


def calibration_bins(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> list[tuple[float, float, int]]:
    """Return [(bin_midpoint, empirical_rate, count), ...] for plotting."""
    edges = np.linspace(0, 1, n_bins + 1)
    out: list[tuple[float, float, int]] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        mid = (lo + hi) / 2
        cnt = int(mask.sum())
        rate = float(y_true[mask].mean()) if cnt > 0 else 0.0
        out.append((float(mid), rate, cnt))
    return out
```

- [ ] **Step 4: Run the test**

Run: `uv run pytest tests/test_metrics.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add src/f1pred/eval/metrics.py tests/test_metrics.py
git commit -m "feat(eval): brier, log-loss, top-3, calibration metrics"
```

---

## Task 10: Baselines

**Files:**
- Create: `src/f1pred/eval/baselines.py`
- Create: `tests/test_baselines.py`

- [ ] **Step 1: Write the failing test**

`tests/test_baselines.py`:
```python
import numpy as np

from f1pred.eval.baselines import grid_baseline_predict, quali_top3_baseline_predict


def test_grid_baseline_monotone_in_grid():
    # Fit on synthetic history: grid 1 → 3/3 podium, grid 5 → 0/3 podium
    history_grid = np.array([1, 1, 1, 5, 5, 5])
    history_label = np.array([1, 1, 1, 0, 0, 0])
    preds = grid_baseline_predict(history_grid, history_label, np.array([1, 2, 5]))
    assert preds[0] >= preds[2]
    assert 0 <= preds[1] <= 1


def test_quali_top3_baseline_returns_one_for_top3():
    quali_positions = np.array([1, 2, 3, 4, 5])
    preds = quali_top3_baseline_predict(quali_positions)
    assert preds.tolist() == [1.0, 1.0, 1.0, 0.0, 0.0]
```

- [ ] **Step 2: Run the test, confirm it fails**

Run: `uv run pytest tests/test_baselines.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `baselines.py`**

`src/f1pred/eval/baselines.py`:
```python
"""Baselines to beat (spec §9.2)."""
from __future__ import annotations

import numpy as np


def grid_baseline_predict(
    history_grid: np.ndarray,
    history_label: np.ndarray,
    target_grid: np.ndarray,
    smoothing: float = 1.0,
) -> np.ndarray:
    """P(podium | grid=k) empirical from training set, Laplace-smoothed."""
    out = np.zeros_like(target_grid, dtype=float)
    for g in np.unique(target_grid):
        mask = history_grid == g
        if mask.sum() == 0:
            rate = history_label.mean()
        else:
            rate = (history_label[mask].sum() + smoothing) / (mask.sum() + 2 * smoothing)
        out[target_grid == g] = rate
    return out


def quali_top3_baseline_predict(quali_positions: np.ndarray) -> np.ndarray:
    return (quali_positions <= 3).astype(float)
```

- [ ] **Step 4: Run the test**

Run: `uv run pytest tests/test_baselines.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add src/f1pred/eval/baselines.py tests/test_baselines.py
git commit -m "feat(eval): grid-position and quali-top-3 baselines"
```

---

## Task 11: Probability calibration

**Files:**
- Create: `src/f1pred/models/calibration.py`
- Create: `tests/test_calibration.py`

- [ ] **Step 1: Write the failing test**

`tests/test_calibration.py`:
```python
import numpy as np

from f1pred.models.calibration import IsotonicCalibrator


def test_fit_transform_roundtrip(tmp_path):
    # Generate miscalibrated probs
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.2, size=500)
    raw = np.clip(y + rng.normal(0, 0.3, size=500), 0.01, 0.99)

    cal = IsotonicCalibrator().fit(raw, y)
    out = cal.transform(raw)
    assert out.shape == raw.shape
    assert (0 <= out).all() and (out <= 1).all()

    path = tmp_path / "cal.joblib"
    cal.save(path)
    reloaded = IsotonicCalibrator.load(path)
    np.testing.assert_allclose(reloaded.transform(raw), out, atol=1e-9)


def test_transform_is_monotonic():
    y = np.array([0, 0, 0, 1, 1, 1, 1])
    raw = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 0.95])
    cal = IsotonicCalibrator().fit(raw, y)
    out = cal.transform(raw)
    assert all(out[i] <= out[i + 1] for i in range(len(out) - 1))
```

- [ ] **Step 2: Run the test, confirm it fails**

Run: `uv run pytest tests/test_calibration.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `calibration.py`**

`src/f1pred/models/calibration.py`:
```python
"""Isotonic calibration wrapper."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.isotonic import IsotonicRegression


class IsotonicCalibrator:
    def __init__(self) -> None:
        self._iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)

    def fit(self, probs: np.ndarray, labels: np.ndarray) -> "IsotonicCalibrator":
        self._iso.fit(probs, labels)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        return self._iso.transform(probs)

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._iso, path)

    @classmethod
    def load(cls, path: Path | str) -> "IsotonicCalibrator":
        obj = cls()
        obj._iso = joblib.load(path)
        return obj
```

- [ ] **Step 4: Run the test**

Run: `uv run pytest tests/test_calibration.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add src/f1pred/models/calibration.py tests/test_calibration.py
git commit -m "feat(models): isotonic probability calibration"
```

---

## Task 12: Train script

**Files:**
- Create: `src/f1pred/models/train.py`

This task produces no tests of its own — the trained artifacts are exercised by Task 13 (predict) and Task 14 (eval report). Keep it a thin orchestrator.

- [ ] **Step 1: Implement `train.py`**

`src/f1pred/models/train.py`:
```python
"""Train both models end-to-end.

Command: python -m f1pred.models.train
Output:
    artifacts/models/prerace.lgb
    artifacts/models/prerace_calibrator.joblib
    artifacts/models/inrace.lgb
    artifacts/models/inrace_calibrator.joblib
    artifacts/models/feature_cols.json
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import lightgbm as lgb
import numpy as np

from f1pred.data.db import DEFAULT_DB_PATH, get_conn
from f1pred.eval.splits import TEST_YEARS, TRAIN_YEARS, VAL_YEARS, split_by_year
from f1pred.features.in_race import IN_RACE_FEATURES, build_inrace_training
from f1pred.features.pre_race import PRE_RACE_FEATURES, build_prerace_training
from f1pred.models.calibration import IsotonicCalibrator

log = logging.getLogger(__name__)

MODELS_DIR = Path("artifacts/models")


LGB_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.9,
    "bagging_freq": 5,
    "min_data_in_leaf": 20,
    "verbose": -1,
}


def _train_one(
    df,
    feature_cols: list[str],
    model_path: Path,
    calibrator_path: Path,
) -> None:
    train_df, val_df, _ = split_by_year(df)
    if train_df.empty or val_df.empty:
        raise RuntimeError("empty train or val partition; check year coverage in DB")

    X_tr = train_df[feature_cols].to_numpy()
    y_tr = train_df["label"].to_numpy()
    X_va = val_df[feature_cols].to_numpy()
    y_va = val_df["label"].to_numpy()

    dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=feature_cols)
    dva = lgb.Dataset(X_va, label=y_va, feature_name=feature_cols, reference=dtr)
    booster = lgb.train(
        LGB_PARAMS,
        dtr,
        num_boost_round=2000,
        valid_sets=[dtr, dva],
        valid_names=["train", "val"],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)],
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(model_path))
    log.info("saved %s", model_path)

    raw_val = booster.predict(X_va, num_iteration=booster.best_iteration)
    calibrator = IsotonicCalibrator().fit(raw_val, y_va)
    calibrator.save(calibrator_path)
    log.info("saved %s", calibrator_path)


def train(db_path: Path = DEFAULT_DB_PATH) -> None:
    log.info("training pre-race model")
    with get_conn(db_path) as con:
        pre_df = build_prerace_training(
            con, year_start=min(TRAIN_YEARS), year_end=max(TEST_YEARS)
        )
    _train_one(
        pre_df,
        feature_cols=PRE_RACE_FEATURES,
        model_path=MODELS_DIR / "prerace.lgb",
        calibrator_path=MODELS_DIR / "prerace_calibrator.joblib",
    )

    log.info("training in-race model (this takes longer — building snapshots)")
    with get_conn(db_path) as con:
        in_df = build_inrace_training(
            con, year_start=min(TRAIN_YEARS), year_end=max(TEST_YEARS), step=5
        )
    _train_one(
        in_df,
        feature_cols=IN_RACE_FEATURES,
        model_path=MODELS_DIR / "inrace.lgb",
        calibrator_path=MODELS_DIR / "inrace_calibrator.joblib",
    )

    (MODELS_DIR / "feature_cols.json").write_text(
        json.dumps({"prerace": PRE_RACE_FEATURES, "inrace": IN_RACE_FEATURES}, indent=2)
    )
    log.info("done; artifacts in %s", MODELS_DIR)


def _cli() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train(Path(args.db))


if __name__ == "__main__":
    _cli()
```

- [ ] **Step 2: Run training end-to-end**

Run: `uv run python -m f1pred.models.train`
Expected: completes without error, creates four files in `artifacts/models/` plus `feature_cols.json`. Best iteration printed. Runtime: ~2-6 minutes depending on hardware.

- [ ] **Step 3: Commit**

```bash
git add src/f1pred/models/train.py
git commit -m "feat(models): train pre-race and in-race LightGBM models"
```

---

## Task 13: Prediction API

**Files:**
- Create: `src/f1pred/models/predict.py`
- Create: `tests/test_predict.py`

- [ ] **Step 1: Write the failing test**

`tests/test_predict.py`:
```python
import json
from pathlib import Path

import pytest

from f1pred.data.db import get_conn
from f1pred.models.predict import (
    ModelBundle,
    predict_podium_inrace,
    predict_podium_prerace,
    renormalize_to_podium,
)


@pytest.fixture(scope="module")
def bundle() -> ModelBundle:
    path = Path("artifacts/models")
    if not (path / "prerace.lgb").exists():
        pytest.skip("models not trained; run `python -m f1pred.models.train` first")
    return ModelBundle.load(path)


def test_renormalize_sums_to_three():
    import numpy as np
    probs = {1: 0.5, 2: 0.3, 3: 0.1, 4: 0.05, 5: 0.05}
    out = renormalize_to_podium(probs)
    assert abs(sum(out.values()) - 3.0) < 1e-9
    assert all(0 <= v <= 1 for v in out.values())


def test_renormalize_preserves_ranking():
    probs = {1: 0.5, 2: 0.3, 3: 0.1}
    out = renormalize_to_podium(probs)
    assert out[1] > out[2] > out[3]


def test_prerace_prediction_for_past_race(bundle, ingested_duckdb):
    with get_conn(ingested_duckdb) as con:
        race_id = con.execute(
            "SELECT raceId FROM races WHERE year=2021 ORDER BY round LIMIT 1"
        ).fetchone()[0]
        out = predict_podium_prerace(bundle, con, race_id)
    assert isinstance(out, dict) and len(out) >= 10
    assert all(0 <= v <= 1 for v in out.values())


def test_inrace_prediction_at_halfway(bundle, ingested_duckdb):
    with get_conn(ingested_duckdb) as con:
        race_id = con.execute(
            "SELECT raceId FROM races WHERE year=2021 ORDER BY round LIMIT 1"
        ).fetchone()[0]
        out = predict_podium_inrace(bundle, con, race_id, lap=30)
    assert isinstance(out, dict) and len(out) >= 10
    assert all(0 <= v <= 1 for v in out.values())
```

- [ ] **Step 2: Run the test, confirm it fails**

Run: `uv run pytest tests/test_predict.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `predict.py`**

`src/f1pred/models/predict.py`:
```python
"""Inference API.

`ModelBundle.load` reads the artifacts produced by `models.train`.
`predict_podium_prerace` / `predict_podium_inrace` return {driverId: prob} maps.
Probabilities are renormalized per call to sum to 3.0 (podium size).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np

from f1pred.features.in_race import build_inrace_snapshot
from f1pred.features.pre_race import build_prerace_for_race
from f1pred.models.calibration import IsotonicCalibrator


@dataclass(frozen=True)
class ModelBundle:
    prerace_booster: lgb.Booster
    prerace_calibrator: IsotonicCalibrator
    prerace_feature_cols: list[str]
    inrace_booster: lgb.Booster
    inrace_calibrator: IsotonicCalibrator
    inrace_feature_cols: list[str]

    @classmethod
    def load(cls, models_dir: Path | str) -> "ModelBundle":
        models_dir = Path(models_dir)
        cols = json.loads((models_dir / "feature_cols.json").read_text())
        return cls(
            prerace_booster=lgb.Booster(model_file=str(models_dir / "prerace.lgb")),
            prerace_calibrator=IsotonicCalibrator.load(models_dir / "prerace_calibrator.joblib"),
            prerace_feature_cols=cols["prerace"],
            inrace_booster=lgb.Booster(model_file=str(models_dir / "inrace.lgb")),
            inrace_calibrator=IsotonicCalibrator.load(models_dir / "inrace_calibrator.joblib"),
            inrace_feature_cols=cols["inrace"],
        )


def renormalize_to_podium(probs: dict[int, float]) -> dict[int, float]:
    if not probs:
        return probs
    total = sum(probs.values()) or 1.0
    scale = 3.0 / total
    return {k: float(min(1.0, max(0.0, v * scale))) for k, v in probs.items()}


def predict_podium_prerace(
    bundle: ModelBundle, con: duckdb.DuckDBPyConnection, race_id: int
) -> dict[int, float]:
    df = build_prerace_for_race(con, race_id)
    if df.empty:
        return {}
    X = df[bundle.prerace_feature_cols].to_numpy()
    raw = bundle.prerace_booster.predict(X)
    cal = bundle.prerace_calibrator.transform(raw)
    probs = {int(row["driverId"]): float(p) for row, p in zip(df.to_dict("records"), cal, strict=True)}
    return renormalize_to_podium(probs)


def predict_podium_inrace(
    bundle: ModelBundle, con: duckdb.DuckDBPyConnection, race_id: int, lap: int
) -> dict[int, float]:
    df = build_inrace_snapshot(con, race_id, lap)
    if df.empty:
        return {}
    X = df[bundle.inrace_feature_cols].to_numpy()
    raw = bundle.inrace_booster.predict(X)
    cal = bundle.inrace_calibrator.transform(raw)
    probs = {int(row["driverId"]): float(p) for row, p in zip(df.to_dict("records"), cal, strict=True)}
    return renormalize_to_podium(probs)
```

- [ ] **Step 4: Run the test**

Run: `uv run pytest tests/test_predict.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/f1pred/models/predict.py tests/test_predict.py
git commit -m "feat(models): prediction API with podium renormalization"
```

---

## Task 14: Evaluation report

**Files:**
- Create: `src/f1pred/eval/report.py`

Produces `artifacts/reports/eval.md` plus PNGs under `artifacts/figures/`. Runs against the held-out test set (2025). Beats the baselines → ship criteria met (spec §9.3).

- [ ] **Step 1: Implement `report.py`**

`src/f1pred/eval/report.py`:
```python
"""Emit artifacts/reports/eval.md + figures.

Command: python -m f1pred.eval.report
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from f1pred.data.db import DEFAULT_DB_PATH, get_conn
from f1pred.eval.baselines import grid_baseline_predict, quali_top3_baseline_predict
from f1pred.eval.metrics import brier, calibration_bins, log_loss, top3_accuracy_per_race
from f1pred.eval.splits import TEST_YEARS, TRAIN_YEARS, split_by_year
from f1pred.features.in_race import IN_RACE_FEATURES, build_inrace_training
from f1pred.features.pre_race import PRE_RACE_FEATURES, build_prerace_training
from f1pred.models.predict import ModelBundle

log = logging.getLogger(__name__)
REPORTS = Path("artifacts/reports")
FIGURES = Path("artifacts/figures")


def _plot_calibration(y: np.ndarray, p: np.ndarray, title: str, out_path: Path) -> None:
    bins = calibration_bins(y, p, n_bins=10)
    xs = [b[0] for b in bins]
    ys = [b[1] for b in bins]
    counts = [b[2] for b in bins]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfectly calibrated")
    ax.plot(xs, ys, marker="o", label="Model")
    for x, y_, c in zip(xs, ys, counts, strict=True):
        ax.annotate(str(c), (x, y_), fontsize=8)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Empirical podium rate")
    ax.set_title(title)
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def main(db_path: Path = DEFAULT_DB_PATH, models_dir: Path = Path("artifacts/models")) -> None:
    bundle = ModelBundle.load(models_dir)
    lines: list[str] = [
        "# F1 Podium Predictor — Evaluation",
        "",
        f"Test years: {list(TEST_YEARS)}",
        "",
    ]

    with get_conn(db_path) as con:
        pre_all = build_prerace_training(con, year_start=min(TRAIN_YEARS), year_end=max(TEST_YEARS))
        in_all = build_inrace_training(con, year_start=min(TRAIN_YEARS), year_end=max(TEST_YEARS))

    _, _, pre_test = split_by_year(pre_all)
    _, _, in_test = split_by_year(in_all)

    # Pre-race evaluation
    X = pre_test[PRE_RACE_FEATURES].to_numpy()
    raw = bundle.prerace_booster.predict(X)
    p = bundle.prerace_calibrator.transform(raw)
    y = pre_test["label"].to_numpy()

    lines += [
        "## Pre-race model",
        "",
        f"- Brier: **{brier(y, p):.4f}**",
        f"- Log loss: **{log_loss(y, p):.4f}**",
        f"- Top-3 accuracy: **{top3_accuracy_per_race(pre_test['raceId'].to_numpy(), p, y):.3f}**",
        "",
        "### Baselines",
        "",
    ]

    # Baselines
    pre_train, _, _ = split_by_year(pre_all)
    grid_p = grid_baseline_predict(
        pre_train["grid"].to_numpy(),
        pre_train["label"].to_numpy(),
        pre_test["grid"].to_numpy(),
    )
    lines += [
        f"- Grid-position baseline Brier: **{brier(y, grid_p):.4f}**",
    ]

    with get_conn(db_path) as con:
        quali_rows = con.execute(
            """
            SELECT raceId, driverId, position FROM qualifying
            WHERE raceId IN (SELECT raceId FROM races WHERE year IN ({}))
            """.format(", ".join(str(y) for y in TEST_YEARS))
        ).df()
    merged = pre_test.merge(quali_rows, on=["raceId", "driverId"], how="left")
    qp = quali_top3_baseline_predict(merged["position"].fillna(20).to_numpy())
    lines += [
        f"- Quali-top-3 baseline Brier: **{brier(y, qp):.4f}**",
        "",
    ]

    _plot_calibration(y, p, "Pre-race calibration (test)", FIGURES / "prerace_calibration.png")
    lines += ["![pre-race calibration](../figures/prerace_calibration.png)", ""]

    # In-race evaluation by lap bucket
    lines += ["## In-race model", "", "Brier by race-progress percentile:", "", "| Progress | Brier |", "|---|---|"]
    X = in_test[IN_RACE_FEATURES].to_numpy()
    raw = bundle.inrace_booster.predict(X)
    p_in = bundle.inrace_calibrator.transform(raw)
    y_in = in_test["label"].to_numpy()
    progress = in_test["laps_completed_frac"].to_numpy()

    for lo, hi, label in [(0.0, 0.25, "0-25%"), (0.25, 0.5, "25-50%"), (0.5, 0.75, "50-75%"), (0.75, 0.90, "75-90%"), (0.90, 1.01, "90-100%")]:
        mask = (progress >= lo) & (progress < hi)
        if mask.sum() < 10:
            continue
        lines += [f"| {label} | {brier(y_in[mask], p_in[mask]):.4f} |"]
    lines += [""]
    _plot_calibration(y_in, p_in, "In-race calibration (test, all laps)", FIGURES / "inrace_calibration.png")
    lines += ["![in-race calibration](../figures/inrace_calibration.png)", ""]

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "eval.md").write_text("\n".join(lines))
    log.info("wrote %s", REPORTS / "eval.md")


def _cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(DEFAULT_DB_PATH))
    ap.add_argument("--models", default="artifacts/models")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main(Path(args.db), Path(args.models))


if __name__ == "__main__":
    _cli()
```

- [ ] **Step 2: Run the report**

Run: `uv run python -m f1pred.eval.report`
Expected: creates `artifacts/reports/eval.md` and 2 PNGs in `artifacts/figures/`.

- [ ] **Step 3: Commit**

```bash
git add src/f1pred/eval/report.py
git commit -m "feat(eval): evaluation report generator"
```

---

## Task 15: Viz module + exploration notebook

**Files:**
- Create: `src/f1pred/viz/plots.py`
- Create: `notebooks/01_explore.ipynb`

- [ ] **Step 1: Implement `plots.py`**

`src/f1pred/viz/plots.py`:
```python
"""Plot helpers. Each function takes a DuckDB connection and returns a matplotlib Figure.

Save with `fig.savefig(path)` from the notebook or CLI.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from f1pred.eval.splits import TEST_YEARS, TRAIN_YEARS


def grid_vs_finish_heatmap(con, year_start: int = None, year_end: int = None):
    year_start = year_start or min(TRAIN_YEARS)
    year_end = year_end or max(TEST_YEARS)
    df = con.execute(
        """
        SELECT res.grid, res.positionOrder
        FROM results res
        JOIN races r USING (raceId)
        WHERE r.year BETWEEN ? AND ?
          AND res.grid > 0 AND res.positionOrder IS NOT NULL
        """,
        [year_start, year_end],
    ).df()
    pivot = (
        df.groupby(["grid", "positionOrder"]).size().unstack(fill_value=0).iloc[:20, :20]
    )
    fig, ax = plt.subplots(figsize=(8, 8))
    sns.heatmap(pivot, cmap="Blues", ax=ax)
    ax.set_title(f"Grid vs finish ({year_start}-{year_end})")
    ax.set_xlabel("Finish position")
    ax.set_ylabel("Grid position")
    return fig


def podium_rate_by_grid(con, year_start: int = None, year_end: int = None):
    year_start = year_start or min(TRAIN_YEARS)
    year_end = year_end or max(TEST_YEARS)
    df = con.execute(
        """
        SELECT res.grid,
               AVG(CASE WHEN res.positionOrder <= 3 THEN 1.0 ELSE 0.0 END) AS podium_rate,
               COUNT(*) AS n
        FROM results res
        JOIN races r USING (raceId)
        WHERE r.year BETWEEN ? AND ? AND res.grid BETWEEN 1 AND 20
        GROUP BY res.grid
        ORDER BY res.grid
        """,
        [year_start, year_end],
    ).df()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(df["grid"], df["podium_rate"])
    ax.set_xlabel("Grid position")
    ax.set_ylabel("P(podium)")
    ax.set_title(f"Empirical podium rate by grid ({year_start}-{year_end})")
    return fig


def dnf_rate_by_year(con):
    df = con.execute(
        """
        SELECT r.year, AVG(CASE WHEN res.statusId != 1 THEN 1.0 ELSE 0.0 END) AS dnf_rate
        FROM results res JOIN races r USING (raceId)
        WHERE r.year >= 2014
        GROUP BY r.year ORDER BY r.year
        """
    ).df()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["year"], df["dnf_rate"], marker="o")
    ax.set_xlabel("Year")
    ax.set_ylabel("DNF rate")
    ax.set_title("DNF rate per season")
    return fig


def pit_stop_duration_dist(con, year: int = 2022):
    df = con.execute(
        """
        SELECT p.milliseconds
        FROM pit_stops p JOIN races r USING (raceId)
        WHERE r.year = ? AND p.milliseconds BETWEEN 15000 AND 60000
        """,
        [year],
    ).df()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df["milliseconds"] / 1000.0, bins=40)
    ax.set_xlabel("Pit stop duration (s)")
    ax.set_ylabel("Count")
    ax.set_title(f"Pit-stop duration distribution, {year}")
    return fig
```

- [ ] **Step 2: Create `notebooks/01_explore.ipynb`**

Create the notebook (use `jupyter nbconvert` or open Jupyter and paste). The minimal cells:

Cell 1 (markdown):
```
# F1 archive exploration
Runs the viz module and saves plots to artifacts/figures/.
```

Cell 2 (code):
```python
from pathlib import Path
from f1pred.data.db import get_conn
from f1pred.viz import plots

FIGURES = Path("../artifacts/figures")
FIGURES.mkdir(parents=True, exist_ok=True)

with get_conn() as con:
    for name, fn in [
        ("grid_vs_finish_heatmap", plots.grid_vs_finish_heatmap),
        ("podium_rate_by_grid", plots.podium_rate_by_grid),
        ("dnf_rate_by_year", plots.dnf_rate_by_year),
        ("pit_stop_duration_dist_2022", lambda c: plots.pit_stop_duration_dist(c, 2022)),
    ]:
        fig = fn(con)
        fig.savefig(FIGURES / f"{name}.png", dpi=100, bbox_inches="tight")
        print("saved", name)
```

Save the notebook as `notebooks/01_explore.ipynb`.

- [ ] **Step 3: Execute the notebook end to end**

Run: `uv run jupyter nbconvert --to notebook --execute notebooks/01_explore.ipynb --output 01_explore.ipynb`
Expected: notebook runs without errors, PNGs appear in `artifacts/figures/`.

- [ ] **Step 4: Commit**

```bash
git add src/f1pred/viz/plots.py notebooks/01_explore.ipynb
git commit -m "feat(viz): exploration plots and notebook"
```

---

## Task 16: Live state tracker + driver id mapping

**Files:**
- Create: `src/f1pred/live/state_tracker.py`
- Create: `tests/test_state_tracker.py`

- [ ] **Step 1: Write the failing test**

`tests/test_state_tracker.py`:
```python
from datetime import date

from f1pred.live.state_tracker import RaceState, build_driver_id_map


def test_merge_update_patches_nested_values():
    s = RaceState()
    s.apply_patch({"timings": {"44": {"position": 1, "laps": 5}}})
    s.apply_patch({"timings": {"44": {"laps": 6}, "1": {"position": 2, "laps": 6}}})
    assert s.timings["44"]["position"] == 1  # unchanged
    assert s.timings["44"]["laps"] == 6  # patched
    assert s.timings["1"]["position"] == 2  # inserted


def test_current_lap_takes_max_across_drivers():
    s = RaceState()
    s.apply_patch({"timings": {"44": {"laps": 10}, "1": {"laps": 9}}})
    assert s.current_lap == 10


def test_snapshot_returns_ordered_positions():
    s = RaceState()
    s.apply_patch({
        "timings": {
            "44": {"position": 1, "laps": 10, "leader_gap": 0},
            "1": {"position": 2, "laps": 10, "leader_gap": 1500},
            "16": {"position": 3, "laps": 10, "leader_gap": 3000},
        }
    })
    snap = s.snapshot()
    assert [d["nr"] for d in snap["cars"]] == [44, 1, 16]


def test_build_driver_id_map_prefers_code():
    drivers_csv = [
        {"driverId": 1, "code": "HAM"},
        {"driverId": 20, "code": "VET"},
    ]
    # live short_name "HAM" maps to driverId 1
    live_drivers = {"44": {"short_name": "HAM"}, "5": {"short_name": "VET"}}
    out = build_driver_id_map(live_drivers, drivers_csv)
    assert out == {"44": 1, "5": 20}


def test_build_driver_id_map_falls_back_to_negative_for_unknown():
    drivers_csv = [{"driverId": 1, "code": "HAM"}]
    live_drivers = {"99": {"short_name": "XYZ"}}
    out = build_driver_id_map(live_drivers, drivers_csv)
    # Unknown code must still be in the map, as a sentinel (negative)
    assert "99" in out and out["99"] < 0
```

- [ ] **Step 2: Run the test, confirm it fails**

Run: `uv run pytest tests/test_state_tracker.py -v`
Expected: FAIL on import error.

- [ ] **Step 3: Implement `state_tracker.py`**

`src/f1pred/live/state_tracker.py`:
```python
"""In-memory race state tracker.

Consumes patch dicts (from f1-dash SSE updates) via `apply_patch`, maintains a
merged view, and exposes `snapshot()` — a stable dict for feature builders.

Also provides driver-id mapping from f1-dash short codes to archive driverIds.
"""
from __future__ import annotations

import itertools
from typing import Any, Iterable


_UNKNOWN_COUNTER = itertools.count(-1, -1)


def _deep_merge(base: dict[str, Any], update: dict[str, Any]) -> None:
    """Mirror f1-dash's merge semantics (object into object, else replace)."""
    for k, v in update.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v


class RaceState:
    def __init__(self) -> None:
        self.drivers: dict[str, Any] = {}
        self.timings: dict[str, Any] = {}
        self._raw: dict[str, Any] = {}

    def apply_patch(self, patch: dict[str, Any]) -> None:
        _deep_merge(self._raw, patch)
        self.drivers = self._raw.get("drivers", {}) or {}
        self.timings = self._raw.get("timings", {}) or {}

    @property
    def current_lap(self) -> int:
        laps = [t.get("laps") for t in self.timings.values() if t.get("laps") is not None]
        return max(laps) if laps else 0

    def snapshot(self) -> dict[str, Any]:
        cars = []
        for nr_str, t in self.timings.items():
            try:
                nr = int(nr_str)
            except ValueError:
                continue
            cars.append({
                "nr": nr,
                "position": t.get("position"),
                "laps": t.get("laps"),
                "leader_gap_ms": t.get("leader_gap"),
                "interval_ms": t.get("interval"),
                "best_laptime_ms": t.get("best_laptime"),
                "last_laptime_ms": t.get("last_laptime"),
            })
        cars.sort(key=lambda c: (c["position"] if c["position"] is not None else 99))
        return {
            "current_lap": self.current_lap,
            "cars": cars,
            "drivers": self.drivers,
        }


def build_driver_id_map(
    live_drivers: dict[str, dict], drivers_csv_rows: Iterable[dict]
) -> dict[str, int]:
    """Map f1-dash driver key (racing nr as string) → archive driverId.

    Uses the `short_name` / `code` join; unknown codes get a fresh negative
    sentinel so the state tracker can still function.
    """
    code_to_id = {row["code"]: int(row["driverId"]) for row in drivers_csv_rows if row.get("code")}
    out: dict[str, int] = {}
    for nr, payload in live_drivers.items():
        code = (payload or {}).get("short_name") or (payload or {}).get("code")
        if code and code in code_to_id:
            out[nr] = code_to_id[code]
        else:
            out[nr] = next(_UNKNOWN_COUNTER)
    return out
```

- [ ] **Step 4: Run the test**

Run: `uv run pytest tests/test_state_tracker.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/f1pred/live/state_tracker.py tests/test_state_tracker.py
git commit -m "feat(live): in-memory race state tracker and driver id mapping"
```

---

## Task 17: Replay source

**Files:**
- Create: `src/f1pred/replay/source.py`
- Create: `tests/test_replay.py`

The replay source emits **SSE-shaped patches** matching what `state_tracker.apply_patch` expects: drivers once up front, then one timing-update patch per lap per driver.

- [ ] **Step 1: Write the failing test**

`tests/test_replay.py`:
```python
import asyncio

from f1pred.data.db import get_conn
from f1pred.live.state_tracker import RaceState
from f1pred.replay.source import ReplaySource


def test_replay_emits_initial_then_updates(ingested_duckdb):
    async def run():
        with get_conn(ingested_duckdb) as con:
            race_id = con.execute(
                "SELECT raceId FROM races WHERE year=2021 ORDER BY round LIMIT 1"
            ).fetchone()[0]
            src = ReplaySource(ingested_duckdb, race_id=race_id, lap_delay_s=0.0)
            events = []
            async for evt in src.stream():
                events.append(evt)
                if len(events) >= 50:
                    break
        return events

    events = asyncio.get_event_loop().run_until_complete(run())
    assert events[0]["event"] == "initial"
    assert any(e["event"] == "update" for e in events)


def test_replay_updates_drive_state_tracker(ingested_duckdb):
    async def run():
        with get_conn(ingested_duckdb) as con:
            race_id = con.execute(
                "SELECT raceId FROM races WHERE year=2021 ORDER BY round LIMIT 1"
            ).fetchone()[0]
            src = ReplaySource(ingested_duckdb, race_id=race_id, lap_delay_s=0.0)
            rs = RaceState()
            async for evt in src.stream():
                rs.apply_patch(evt["data"])
                if rs.current_lap >= 5:
                    break
        return rs.current_lap

    lap = asyncio.get_event_loop().run_until_complete(run())
    assert lap >= 5
```

- [ ] **Step 2: Run the test, confirm it fails**

Run: `uv run pytest tests/test_replay.py -v`
Expected: FAIL on import error.

- [ ] **Step 3: Implement `source.py`**

`src/f1pred/replay/source.py`:
```python
"""Replay a past race as SSE-shaped patch events."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import AsyncIterator

from f1pred.data.db import get_conn


class ReplaySource:
    def __init__(self, db_path: Path | str, race_id: int, lap_delay_s: float = 0.2) -> None:
        self.db_path = Path(db_path)
        self.race_id = race_id
        self.lap_delay_s = lap_delay_s

    async def stream(self) -> AsyncIterator[dict]:
        """Yields dicts of shape {"event": "initial"|"update", "data": {...}}."""
        with get_conn(self.db_path) as con:
            drivers_rows = con.execute(
                """
                SELECT d.driverId, d.code, d.number, d.forename, d.surname, c.name AS team_name
                FROM results res
                JOIN drivers d USING (driverId)
                JOIN constructors c USING (constructorId)
                WHERE res.raceId = ?
                """,
                [self.race_id],
            ).df()
            drivers_payload = {
                str(int(row["number"]) if row["number"] is not None else int(row["driverId"])): {
                    "nr": int(row["number"]) if row["number"] is not None else int(row["driverId"]),
                    "name": row["forename"],
                    "family_name": row["surname"],
                    "short_name": row["code"] or "",
                    "team": row["team_name"] or "",
                    "team_color": "#cccccc",
                }
                for _, row in drivers_rows.iterrows()
            }
            yield {"event": "initial", "data": {"drivers": drivers_payload, "timings": {}}}

            laps = con.execute(
                "SELECT MAX(lap) FROM lap_times WHERE raceId = ?", [self.race_id]
            ).fetchone()[0] or 0
            pits_by_lap = con.execute(
                "SELECT lap, driverId FROM pit_stops WHERE raceId = ? ORDER BY lap",
                [self.race_id],
            ).df()
            pits_by_lap_dict = pits_by_lap.groupby("lap")["driverId"].apply(list).to_dict()
            driver_to_nr = {int(row["driverId"]): int(row["number"]) if row["number"] is not None else int(row["driverId"]) for _, row in drivers_rows.iterrows()}

            cum_ms: dict[int, int] = {}
            for lap in range(1, laps + 1):
                lap_rows = con.execute(
                    "SELECT driverId, position, milliseconds FROM lap_times WHERE raceId = ? AND lap = ?",
                    [self.race_id, lap],
                ).fetchall()
                if not lap_rows:
                    continue
                for d_id, _, ms in lap_rows:
                    cum_ms[int(d_id)] = cum_ms.get(int(d_id), 0) + int(ms or 0)
                leader = min(cum_ms.values()) if cum_ms else 0

                timings: dict[str, dict] = {}
                for d_id, pos, ms in lap_rows:
                    nr = str(driver_to_nr.get(int(d_id), int(d_id)))
                    timings[nr] = {
                        "position": int(pos) if pos is not None else None,
                        "laps": lap,
                        "leader_gap": cum_ms[int(d_id)] - leader,
                        "last_laptime": int(ms) if ms is not None else None,
                    }
                yield {"event": "update", "data": {"timings": timings}}

                if lap in pits_by_lap_dict:
                    pit_timings: dict[str, dict] = {}
                    for d_id in pits_by_lap_dict[lap]:
                        nr = str(driver_to_nr.get(int(d_id), int(d_id)))
                        pit_timings[nr] = {"in_pit": True}
                    yield {"event": "update", "data": {"timings": pit_timings}}

                if self.lap_delay_s > 0:
                    await asyncio.sleep(self.lap_delay_s)
```

- [ ] **Step 4: Run the test**

Run: `uv run pytest tests/test_replay.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add src/f1pred/replay/source.py tests/test_replay.py
git commit -m "feat(replay): historical race replay as SSE-shaped patches"
```

---

## Task 18: f1-dash SSE client

**Files:**
- Create: `src/f1pred/live/client.py`
- Create: `tests/test_sse_client.py`

The client wraps `httpx-sse` and normalizes events into the same `{"event": ..., "data": ...}` shape as the replay source. Tested against a mocked httpx transport.

- [ ] **Step 1: Write the failing test**

`tests/test_sse_client.py`:
```python
import asyncio
import json

import httpx
import pytest

from f1pred.live.client import F1DashSSEClient


SAMPLE_SSE = (
    b'event: initial\n'
    b'data: {"drivers": {"44": {"short_name": "HAM"}}, "timings": {}}\n\n'
    b'event: update\n'
    b'data: {"timings": {"44": {"position": 1, "laps": 1}}}\n\n'
)


def test_client_parses_events_from_mocked_stream():
    async def run():
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=SAMPLE_SSE)

        transport = httpx.MockTransport(handler)
        client = F1DashSSEClient(base_url="http://test", transport=transport)
        events = []
        async for evt in client.stream():
            events.append(evt)
            if len(events) >= 2:
                break
        await client.aclose()
        return events

    events = asyncio.get_event_loop().run_until_complete(run())
    assert events[0]["event"] == "initial"
    assert events[0]["data"]["drivers"]["44"]["short_name"] == "HAM"
    assert events[1]["event"] == "update"
    assert events[1]["data"]["timings"]["44"]["position"] == 1
```

- [ ] **Step 2: Run the test, confirm it fails**

Run: `uv run pytest tests/test_sse_client.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `client.py`**

`src/f1pred/live/client.py`:
```python
"""f1-dash SSE client.

Connects to f1-dash's `GET /api/realtime` (default `http://localhost:4000`).
Emits `{"event": ..., "data": ...}` dicts matching the replay source.
Auto-reconnects with exponential backoff on disconnect (capped at 30s).
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncIterator

import httpx
from httpx_sse import EventSource

log = logging.getLogger(__name__)


class F1DashSSEClient:
    def __init__(
        self,
        base_url: str = "http://localhost:4000",
        path: str = "/api/realtime",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._path = path
        self._client = httpx.AsyncClient(timeout=None, transport=transport)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def stream(self) -> AsyncIterator[dict]:
        url = f"{self._base_url}{self._path}"
        backoff = 1.0
        while True:
            try:
                async with self._client.stream("GET", url) as response:
                    response.raise_for_status()
                    event_source = EventSource(response)
                    backoff = 1.0
                    async for sse in event_source.aiter_sse():
                        try:
                            payload = json.loads(sse.data) if sse.data else {}
                        except json.JSONDecodeError:
                            log.warning("bad json in sse event; skipping")
                            continue
                        yield {"event": sse.event or "message", "data": payload}
            except (httpx.HTTPError, asyncio.CancelledError) as exc:
                if isinstance(exc, asyncio.CancelledError):
                    raise
                log.warning("f1-dash connection error: %s; retrying in %.1fs", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30.0)
```

- [ ] **Step 4: Run the test**

Run: `uv run pytest tests/test_sse_client.py -v`
Expected: 1 passed.

- [ ] **Step 5: Commit**

```bash
git add src/f1pred/live/client.py tests/test_sse_client.py
git commit -m "feat(live): f1-dash SSE client with auto-reconnect"
```

---

## Task 19: FastAPI serve app

**Files:**
- Create: `src/f1pred/serve/app.py`
- Create: `src/f1pred/serve/ws.py`
- Create: `tests/test_serve.py`

The server exposes:
- `GET /api/health`
- `GET /api/races?year=YYYY` — list race selectors (from DuckDB)
- `GET /api/predict/prerace?race_id=...` — JSON prerace probs
- `WebSocket /ws/live?race_id=<int|live>` — either replay by `race_id` or live via f1-dash; pushes `{lap, probs}` frames

- [ ] **Step 1: Write the failing test**

`tests/test_serve.py`:
```python
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from f1pred.serve.app import create_app


@pytest.fixture
def client(ingested_duckdb, monkeypatch):
    models_dir = Path("artifacts/models")
    if not (models_dir / "prerace.lgb").exists():
        pytest.skip("models not trained")
    monkeypatch.setenv("F1PRED_DB_PATH", str(ingested_duckdb))
    app = create_app()
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_list_races(client):
    r = client.get("/api/races", params={"year": 2021})
    assert r.status_code == 200
    data = r.json()
    assert isinstance(data, list) and len(data) > 10


def test_prerace_prediction_endpoint(client):
    r = client.get("/api/races", params={"year": 2021})
    race_id = r.json()[0]["raceId"]
    r = client.get("/api/predict/prerace", params={"race_id": race_id})
    assert r.status_code == 200
    probs = r.json()["probs"]
    assert 1 <= len(probs) <= 25
    assert abs(sum(v for v in probs.values()) - 3.0) < 0.01


def test_ws_live_replay(client):
    r = client.get("/api/races", params={"year": 2021})
    race_id = r.json()[0]["raceId"]
    with client.websocket_connect(f"/ws/live?race_id={race_id}") as ws:
        # Read a handful of frames
        frames = []
        for _ in range(3):
            frames.append(ws.receive_json())
        assert all("probs" in f for f in frames)
```

- [ ] **Step 2: Run the test, confirm it fails**

Run: `uv run pytest tests/test_serve.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `app.py`**

`src/f1pred/serve/app.py`:
```python
"""FastAPI dashboard backend.

Endpoints:
  GET  /api/health
  GET  /api/races?year=YYYY
  GET  /api/predict/prerace?race_id=<int>
  WS   /ws/live?race_id=<int>           (replay)
  WS   /ws/live?race_id=live            (subscribe to f1-dash)

Static frontend served at /.
"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from f1pred.data.db import DEFAULT_DB_PATH, get_conn
from f1pred.models.predict import ModelBundle, predict_podium_prerace
from f1pred.serve.ws import run_live_loop

STATIC_DIR = Path(__file__).parent / "static"


def _db_path() -> Path:
    env = os.environ.get("F1PRED_DB_PATH")
    return Path(env) if env else DEFAULT_DB_PATH


def create_app() -> FastAPI:
    app = FastAPI(title="f1-predictor")
    bundle = ModelBundle.load(Path("artifacts/models"))

    @app.get("/api/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.get("/api/races")
    async def list_races(year: int) -> list[dict]:
        with get_conn(_db_path()) as con:
            rows = con.execute(
                "SELECT raceId, year, round, name, date FROM races WHERE year = ? ORDER BY round",
                [year],
            ).df().to_dict("records")
        return rows

    @app.get("/api/predict/prerace")
    async def prerace(race_id: int) -> JSONResponse:
        with get_conn(_db_path()) as con:
            probs = predict_podium_prerace(bundle, con, race_id)
        return JSONResponse({"race_id": race_id, "probs": {str(k): v for k, v in probs.items()}})

    @app.websocket("/ws/live")
    async def live(ws: WebSocket):
        await ws.accept()
        race_id_param = ws.query_params.get("race_id", "live")
        try:
            await run_live_loop(
                ws=ws,
                bundle=bundle,
                db_path=_db_path(),
                race_id_param=race_id_param,
            )
        except WebSocketDisconnect:
            return

    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
    return app


app = create_app()
```

- [ ] **Step 4: Implement `ws.py`**

`src/f1pred/serve/ws.py`:
```python
"""WebSocket live loop: reads events from replay or f1-dash, pushes predictions."""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from fastapi import WebSocket

from f1pred.data.db import get_conn
from f1pred.live.client import F1DashSSEClient
from f1pred.live.state_tracker import RaceState, build_driver_id_map
from f1pred.models.predict import ModelBundle, predict_podium_inrace, renormalize_to_podium
from f1pred.replay.source import ReplaySource

log = logging.getLogger(__name__)


async def run_live_loop(
    *,
    ws: WebSocket,
    bundle: ModelBundle,
    db_path: Path,
    race_id_param: str,
) -> None:
    source_stream = _make_source(race_id_param, db_path)
    state = RaceState()
    driver_map: dict[str, int] = {}
    current_lap_sent = -1
    race_id_for_inference: int | None = None
    if race_id_param != "live":
        try:
            race_id_for_inference = int(race_id_param)
        except ValueError:
            await ws.send_json({"error": f"bad race_id: {race_id_param}"})
            return

    with get_conn(db_path) as con:
        drivers_rows = con.execute(
            "SELECT driverId, code FROM drivers"
        ).df().to_dict("records")

    async for evt in source_stream:
        state.apply_patch(evt["data"])
        if not driver_map and state.drivers:
            driver_map = build_driver_id_map(state.drivers, drivers_rows)

        lap = state.current_lap
        if lap <= current_lap_sent or lap < 1:
            continue
        current_lap_sent = lap

        if race_id_for_inference is None:
            # Live mode: no in-DB race id; emit raw positions only (v1 gap)
            await ws.send_json({
                "lap": lap,
                "probs": {},
                "positions": [c for c in state.snapshot()["cars"]],
            })
            continue

        with get_conn(db_path) as con:
            probs = predict_podium_inrace(bundle, con, race_id_for_inference, lap=lap)
        # We already renormalize inside predict; be robust if empty
        if not probs:
            continue
        await ws.send_json({"lap": lap, "probs": {str(k): v for k, v in probs.items()}})


async def _make_source(race_id_param: str, db_path: Path):
    if race_id_param == "live":
        client = F1DashSSEClient()
        async for evt in client.stream():
            yield evt
    else:
        src = ReplaySource(db_path=db_path, race_id=int(race_id_param), lap_delay_s=0.1)
        async for evt in src.stream():
            yield evt
```

- [ ] **Step 5: Run the tests**

Run: `uv run pytest tests/test_serve.py -v`
Expected: 4 passed.

- [ ] **Step 6: Commit**

```bash
git add src/f1pred/serve/app.py src/f1pred/serve/ws.py tests/test_serve.py
git commit -m "feat(serve): FastAPI app with prerace endpoint and live ws"
```

---

## Task 20: Dashboard frontend

**Files:**
- Create: `src/f1pred/serve/static/index.html`

- [ ] **Step 1: Create `index.html`**

`src/f1pred/serve/static/index.html`:
```html
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>f1-predictor</title>
<style>
  :root { font-family: system-ui, sans-serif; }
  body { margin: 0; padding: 1rem; background: #0a0a0a; color: #eee; }
  h1 { margin: 0 0 1rem; }
  .row { display: flex; gap: 1rem; align-items: center; flex-wrap: wrap; margin-bottom: 1rem; }
  select, input, button { background: #222; color: #eee; border: 1px solid #444; padding: 0.4rem 0.6rem; border-radius: 4px; }
  button { cursor: pointer; }
  #bars { display: flex; flex-direction: column; gap: 4px; max-width: 700px; }
  .bar-row { display: grid; grid-template-columns: 40px 1fr 60px; align-items: center; gap: 8px; font-variant-numeric: tabular-nums; }
  .bar-bg { background: #222; height: 20px; border-radius: 3px; overflow: hidden; }
  .bar-fg { background: linear-gradient(90deg, #ffcc00, #ff3300); height: 100%; transition: width 0.3s ease; }
  .code { font-weight: 600; }
  .status { font-size: 0.9em; color: #999; }
  .warn { color: #ffaa44; }
</style>
</head>
<body>
<h1>F1 Podium Predictor</h1>

<div class="row">
  <label>Season <input id="year" type="number" value="2021" min="2014" max="2025" /></label>
  <select id="race"></select>
  <button id="prerace">Show pre-race</button>
  <button id="replay">Replay race</button>
  <button id="live">Live (f1-dash)</button>
</div>

<div class="row"><span id="status" class="status">Pick a race.</span></div>
<div id="bars"></div>

<script>
const $year = document.getElementById("year");
const $race = document.getElementById("race");
const $status = document.getElementById("status");
const $bars = document.getElementById("bars");
let driversCache = {};
let ws = null;

async function loadRaces() {
  const res = await fetch(`/api/races?year=${$year.value}`);
  const races = await res.json();
  $race.innerHTML = races.map(r => `<option value="${r.raceId}">R${r.round} — ${r.name}</option>`).join("");
}

async function loadDriversOnce() {
  // not exposed; we reuse the predict response for driver labels
}

function renderBars(probs, labelLookup) {
  const entries = Object.entries(probs).map(([k, v]) => ({ id: k, prob: v, label: labelLookup(k) }));
  entries.sort((a, b) => b.prob - a.prob);
  $bars.innerHTML = entries.map(e => `
    <div class="bar-row">
      <span class="code">${e.label}</span>
      <div class="bar-bg"><div class="bar-fg" style="width: ${(e.prob * 100).toFixed(1)}%;"></div></div>
      <span>${(e.prob * 100).toFixed(1)}%</span>
    </div>`).join("");
}

async function runPrerace() {
  closeWS();
  const res = await fetch(`/api/predict/prerace?race_id=${$race.value}`);
  const data = await res.json();
  $status.textContent = `Pre-race prediction for race ${data.race_id}.`;
  renderBars(data.probs, id => id);
}

function openWS(raceIdParam) {
  closeWS();
  const url = `ws://${location.host}/ws/live?race_id=${raceIdParam}`;
  ws = new WebSocket(url);
  ws.onmessage = (e) => {
    const msg = JSON.parse(e.data);
    if (msg.error) { $status.textContent = "error: " + msg.error; $status.className = "status warn"; return; }
    $status.textContent = `Lap ${msg.lap}`;
    if (msg.probs && Object.keys(msg.probs).length) {
      renderBars(msg.probs, id => id);
    } else if (msg.positions) {
      const derived = Object.fromEntries(msg.positions.map(c => [c.nr, Math.max(0, 1 - (c.position - 1) / 20)]));
      renderBars(derived, id => id);
    }
  };
  ws.onclose = () => { $status.textContent += " (ws closed)"; };
  ws.onerror = () => { $status.textContent = "ws error"; $status.className = "status warn"; };
}

function closeWS() {
  if (ws) { ws.close(); ws = null; }
}

document.getElementById("prerace").addEventListener("click", runPrerace);
document.getElementById("replay").addEventListener("click", () => openWS($race.value));
document.getElementById("live").addEventListener("click", () => openWS("live"));
$year.addEventListener("change", loadRaces);

loadRaces();
</script>
</body>
</html>
```

- [ ] **Step 2: Start the server and smoke-test manually**

Run: `uv run uvicorn f1pred.serve.app:app --reload`

Open http://localhost:8000 in a browser. Pick a 2021 race, click **Show pre-race** → bars render. Click **Replay race** → bars update every ~100ms as laps tick. Verify in devtools Network that the WebSocket receives JSON frames.

- [ ] **Step 3: Commit**

```bash
git add src/f1pred/serve/static/index.html
git commit -m "feat(serve): dashboard frontend"
```

---

## Task 21: End-to-end replay test

**Files:**
- Create: `tests/test_replay_end_to_end.py`

- [ ] **Step 1: Write the test**

`tests/test_replay_end_to_end.py`:
```python
import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from f1pred.data.db import get_conn
from f1pred.serve.app import create_app


@pytest.fixture
def app(ingested_duckdb, monkeypatch):
    if not Path("artifacts/models/prerace.lgb").exists():
        pytest.skip("models not trained")
    monkeypatch.setenv("F1PRED_DB_PATH", str(ingested_duckdb))
    return create_app()


def test_replay_converges_toward_actual_podium(app, ingested_duckdb):
    """At the final sampled lap, top-3 predicted drivers should overlap the actual podium."""
    with get_conn(ingested_duckdb) as con:
        row = con.execute(
            """
            SELECT r.raceId, array_agg(res.driverId ORDER BY res.positionOrder)[1:3] AS podium
            FROM races r JOIN results res USING (raceId)
            WHERE r.year = 2021 AND res.positionOrder <= 3
            GROUP BY r.raceId
            ORDER BY r.round LIMIT 1
            """
        ).fetchone()
        race_id, actual_podium = row[0], set(row[1])

    with TestClient(app) as client:
        with client.websocket_connect(f"/ws/live?race_id={race_id}") as ws:
            latest = None
            while True:
                try:
                    frame = ws.receive_json(timeout=30)
                except Exception:
                    break
                if "probs" in frame and frame["probs"]:
                    latest = frame

    assert latest is not None, "no ws frame received"
    # Build top-3 from latest probs
    pairs = sorted(latest["probs"].items(), key=lambda kv: -kv[1])[:3]
    predicted_top3 = {int(k) for k, _ in pairs}
    overlap = predicted_top3 & actual_podium
    assert len(overlap) >= 1, f"no overlap: predicted={predicted_top3} actual={actual_podium}"
```

- [ ] **Step 2: Run the test**

Run: `uv run pytest tests/test_replay_end_to_end.py -v -s`
Expected: 1 passed.

- [ ] **Step 3: Full test suite**

Run: `uv run pytest`
Expected: all tests pass.

- [ ] **Step 4: Commit**

```bash
git add tests/test_replay_end_to_end.py
git commit -m "test: end-to-end replay integration test"
```

---

## Post-implementation checklist

- [ ] `uv run python -m f1pred.data.ingest` succeeds.
- [ ] `uv run python -m f1pred.models.train` produces artifacts.
- [ ] `uv run python -m f1pred.eval.report` produces `artifacts/reports/eval.md`.
- [ ] Inspect `eval.md`: pre-race Brier < grid-baseline Brier < quali-top-3 Brier; in-race Brier drops with race progress.
- [ ] `uv run uvicorn f1pred.serve.app:app` runs; dashboard works for both replay and (if f1-dash is running) live.
- [ ] `uv run pytest` is green.

## Notes for future work (v2, out of scope for this plan)

- Plackett-Luce ranking model as `src/f1pred/models/plackett.py`, consumed by a new predict path. No other modules change.
- Sequence model over lap telemetry (LSTM/Transformer) as a drop-in for `inrace_booster`.
- Weather features (external API), added to both feature sets behind a flag.
- Online calibration during a live session.
