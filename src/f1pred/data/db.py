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
    """Season standings points for driver entering race_id (standing after prior round)."""
    row = con.execute(
        """
        WITH target AS (SELECT year, date FROM races WHERE raceId = ?)
        SELECT COALESCE(
            (SELECT ds.points FROM driver_standings ds
             JOIN races r USING (raceId)
             WHERE ds.driverId = ?
               AND r.year = (SELECT year FROM target)
               AND r.date < (SELECT date FROM target)
             ORDER BY r.date DESC LIMIT 1),
            0.0
        )
        """,
        [race_id, driver_id],
    ).fetchone()
    return float(row[0] or 0.0)


def get_constructor_season_points_before_race(
    con: duckdb.DuckDBPyConnection, constructor_id: int, race_id: int
) -> float:
    """Season standings points for constructor entering race_id (standing after prior round)."""
    row = con.execute(
        """
        WITH target AS (SELECT year, date FROM races WHERE raceId = ?)
        SELECT COALESCE(
            (SELECT cs.points FROM constructor_standings cs
             JOIN races r USING (raceId)
             WHERE cs.constructorId = ?
               AND r.year = (SELECT year FROM target)
               AND r.date < (SELECT date FROM target)
             ORDER BY r.date DESC LIMIT 1),
            0.0
        )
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
