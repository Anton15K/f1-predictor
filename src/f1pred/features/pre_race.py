"""Pre-race feature builder.

Every feature respects strict time ordering: only data from `r.date < race.date` is used.
"""
from __future__ import annotations

from datetime import date
import logging

import duckdb
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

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


def _ms_sql(col: str) -> str:
    return f"""
    CASE
        WHEN {col} IS NULL OR {col} = '' OR {col} = '\\\\N' THEN NULL
        WHEN position(':' IN {col}) > 0 THEN
            CAST(split_part({col}, ':', 1) AS DOUBLE) * 60000
            + CAST(split_part(split_part({col}, ':', 2), '.', 1) AS DOUBLE) * 1000
            + COALESCE(TRY_CAST(split_part(split_part({col}, ':', 2), '.', 2) AS DOUBLE), 0)
        ELSE NULL
    END
    """


def _quali_features_for_race(con: duckdb.DuckDBPyConnection, race_id: int) -> pd.DataFrame:
    """Returns driverId, quali_gap_to_pole_ms, q3_participation."""
    ms_q3 = _ms_sql("q3")
    ms_q2 = _ms_sql("q2")
    ms_q1 = _ms_sql("q1")
    return con.execute(
        f"""
        WITH q AS (
            SELECT driverId,
                   q1, q2, q3,
                   CASE WHEN q3 IS NOT NULL AND q3 != '' AND q3 != '\\\\N' THEN 1 ELSE 0 END AS q3_participation
            FROM qualifying
            WHERE raceId = ?
        ),
        parsed AS (
            SELECT driverId, q3_participation,
                   LEAST(
                       COALESCE({ms_q3}, 9e9),
                       COALESCE({ms_q2}, 9e9),
                       COALESCE({ms_q1}, 9e9)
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
    podiums = sum(1 for row in rows if row[0] is not None and row[0] <= 3)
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


def build_prerace_features_custom(
    con: duckdb.DuckDBPyConnection, roster: pd.DataFrame
) -> pd.DataFrame:
    """Computes pre-race features for a roster DataFrame.

    Roster must contain columns:
    [raceId, driverId, constructorId, grid, year, round, circuitId, race_date]
    """
    if roster.empty:
        return roster

    race_id = int(roster["raceId"].iloc[0])

    # Try to load qualifying features if they exist in the DB for this raceId
    try:
        quali = _quali_features_for_race(con, race_id)
        merged = roster.merge(quali, on="driverId", how="left")
    except Exception:
        merged = roster.copy()
        merged["quali_gap_to_pole_ms"] = np.nan
        merged["q3_participation"] = 0

    merged["q3_participation"] = merged["q3_participation"].fillna(0).astype(int)

    before = pd.to_datetime(roster["race_date"].iloc[0]).date()
    year = int(roster["year"].iloc[0])

    driver_season_points = []
    constructor_season_points = []
    driver_form_cols = []
    cons_form_cols = []
    dcirc_cols = []
    ccirc_cols = []

    for _, row in merged.iterrows():
        d_id = int(row["driverId"])
        c_id = int(row["constructorId"])
        circ = int(row["circuitId"])

        # Fetch season points from standings (Option 1)
        driver_pts = con.execute(
            """
            SELECT COALESCE(
                (SELECT ds.points FROM driver_standings ds
                 JOIN races r USING (raceId)
                 WHERE ds.driverId = ? AND r.year = ? AND r.date < ?
                 ORDER BY r.date DESC LIMIT 1),
                0.0
            )
            """,
            [d_id, year, before],
        ).fetchone()[0]
        driver_season_points.append(float(driver_pts))

        constructor_pts = con.execute(
            """
            SELECT COALESCE(
                (SELECT cs.points FROM constructor_standings cs
                 JOIN races r USING (raceId)
                 WHERE cs.constructorId = ? AND r.year = ? AND r.date < ?
                 ORDER BY r.date DESC LIMIT 1),
                0.0
            )
            """,
            [c_id, year, before],
        ).fetchone()[0]
        constructor_season_points.append(float(constructor_pts))

        driver_form_cols.append(_driver_rolling_form(con, d_id, before))
        cons_form_cols.append(_constructor_rolling_form(con, c_id, before))
        dcirc_cols.append(_driver_circuit_history(con, d_id, circ, before))
        ccirc_cols.append(_constructor_circuit_history(con, c_id, circ, before))

    merged["driver_season_points"] = driver_season_points
    merged["constructor_season_points"] = constructor_season_points

    for feat_dicts in (driver_form_cols, cons_form_cols, dcirc_cols, ccirc_cols):
        block = pd.DataFrame(feat_dicts)
        for col in block.columns:
            merged[col] = block[col].to_numpy()

    # Reorder columns to guarantee exact feature schema
    out = merged[
        ["raceId", "driverId", "constructorId", "label", "race_date"] + PRE_RACE_FEATURES
    ].copy()
    return out


def build_prerace_for_race(con: duckdb.DuckDBPyConnection, race_id: int) -> pd.DataFrame:
    roster = con.execute(_SQL_RACE_ROSTER, [race_id, race_id]).df()
    return build_prerace_features_custom(con, roster)


def build_prerace_training(
    con: duckdb.DuckDBPyConnection, year_start: int, year_end: int
) -> pd.DataFrame:
    ids = con.execute(
        "SELECT raceId FROM races WHERE year BETWEEN ? AND ? ORDER BY date",
        [year_start, year_end],
    ).fetchall()
    parts = [build_prerace_for_race(con, row[0]) for row in ids]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
