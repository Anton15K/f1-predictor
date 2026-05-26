"""In-race feature builder.

Pure functions. Build in-race features for offline training (sampling laps)
and live inference (based on state snapshots).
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
            SELECT driverId, lap, position,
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


def build_inrace_snapshot_with_pre(
    con: duckdb.DuckDBPyConnection, race_id: int, lap: int, pre_df: pd.DataFrame
) -> pd.DataFrame:
    if pre_df.empty:
        return pre_df

    positions = _positions_at_lap(con, race_id, lap)
    if positions.empty:
        return pd.DataFrame()

    total = _total_laps(con, race_id) or max(positions["cum_ms"].count(), lap)
    leader_ms = positions["cum_ms"].min() if not positions["cum_ms"].isna().all() else np.nan
    positions = positions.sort_values(["current_position", "driverId"]).reset_index(drop=True)
    positions["gap_to_leader_ms"] = positions["cum_ms"] - leader_ms
    positions["gap_to_ahead_ms"] = positions["cum_ms"] - positions["cum_ms"].shift(1)
    positions["gap_to_behind_ms"] = positions["cum_ms"].shift(-1) - positions["cum_ms"]

    pace = _pace_features(con, race_id, lap)
    pits = _pit_features(con, race_id, lap)
    sc_flag = _safety_car_flag(con, race_id, lap)

    df = pre_df.merge(positions[["driverId", "current_position", "gap_to_leader_ms", "gap_to_ahead_ms", "gap_to_behind_ms"]], on="driverId", how="inner")
    df = df.merge(pace, on="driverId", how="left")
    df = df.merge(pits, on="driverId", how="left")

    df["pit_stops_so_far"] = df["pit_stops_so_far"].fillna(0).astype(int)
    df["stint_age_laps"] = (lap - df["last_pit_lap"].fillna(0)).astype(int)
    df["laps_completed_frac"] = float(lap) / float(total) if total else 0.0
    df["safety_car_flag"] = sc_flag
    df["position_delta_from_grid"] = df["current_position"] - df["grid"]
    df["lap"] = lap

    keep = ["raceId", "driverId", "constructorId", "label", "race_date"] + IN_RACE_FEATURES
    return df[keep].sort_values("driverId").reset_index(drop=True)


def build_inrace_snapshot(
    con: duckdb.DuckDBPyConnection, race_id: int, lap: int
) -> pd.DataFrame:
    pre = build_prerace_for_race(con, race_id)
    return build_inrace_snapshot_with_pre(con, race_id, lap, pre)


def build_inrace_training(
    con: duckdb.DuckDBPyConnection, year_start: int, year_end: int, step: int = 5
) -> pd.DataFrame:
    ids = [row[0] for row in con.execute(
        "SELECT raceId FROM races WHERE year BETWEEN ? AND ? ORDER BY date",
        [year_start, year_end],
    ).fetchall()]
    parts: list[pd.DataFrame] = []
    for race_id in ids:
        # Optimization: Cache pre-race features per race during training
        pre_df = build_prerace_for_race(con, race_id)
        if pre_df.empty:
            continue
        total = _total_laps(con, race_id)
        for lap in range(step, max(total, step) + 1, step):
            snap = build_inrace_snapshot_with_pre(con, race_id, lap, pre_df)
            if not snap.empty:
                parts.append(snap)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def build_inrace_features_from_state(
    pre_df: pd.DataFrame,
    state_snap: dict,
    total_laps: int = 50,
) -> pd.DataFrame:
    """Build in-race features for live prediction from in-memory RaceState snapshot.

    Merges with cached pre-race features.
    """
    if pre_df.empty or not state_snap.get("cars"):
        return pd.DataFrame()

    lap = state_snap["current_lap"]
    cars = state_snap["cars"]

    # Convert state_snap cars to DataFrame
    # cars contains: nr, position, laps, leader_gap_ms, interval_ms, best_laptime_ms, last_laptime_ms, stint_age_laps, pit_stops_so_far, pace_last5_avg_ms, safety_car_flag
    cars_df = pd.DataFrame(cars)

    # We need to map driver racing numbers to driverId
    # state_snap["drivers"] contains: { nr_str: { "name": ..., "short_name": ..., "driverId": ... } }
    # Let's map driverId to cars_df based on nr
    drivers_info = state_snap.get("drivers", {})
    nr_to_driver_id = {}
    for nr_str, val in drivers_info.items():
        if "driverId" in val:
            nr_to_driver_id[int(nr_str)] = int(val["driverId"])

    if not nr_to_driver_id:
        # Fallback: try mapping from other fields or index
        return pd.DataFrame()

    cars_df["driverId"] = cars_df["nr"].map(nr_to_driver_id)
    cars_df = cars_df.dropna(subset=["driverId"])
    cars_df["driverId"] = cars_df["driverId"].astype(int)

    # Compute gaps and rolling metrics from the in-memory data
    leader_ms = cars_df["cum_ms"].min() if "cum_ms" in cars_df.columns and not cars_df["cum_ms"].isna().all() else 0.0
    
    # Fill in required columns
    cars_df["current_position"] = cars_df["position"]
    cars_df["gap_to_leader_ms"] = cars_df.get("leader_gap_ms", np.nan)
    cars_df["gap_to_ahead_ms"] = cars_df.get("interval_ms", np.nan)
    
    # Calculate interval/behind gap
    cars_df = cars_df.sort_values(["current_position", "driverId"]).reset_index(drop=True)
    if "cum_ms" in cars_df.columns:
        cars_df["gap_to_leader_ms"] = cars_df["cum_ms"] - leader_ms
        cars_df["gap_to_ahead_ms"] = cars_df["cum_ms"] - cars_df["cum_ms"].shift(1)
        cars_df["gap_to_behind_ms"] = cars_df["cum_ms"].shift(-1) - cars_df["cum_ms"]
    else:
        # Fallbacks if cum_ms is not available
        cars_df["gap_to_behind_ms"] = cars_df["gap_to_ahead_ms"].shift(-1)

    cars_df["laps_completed_frac"] = float(lap) / float(total_laps) if total_laps else 0.0
    cars_df["pit_stops_so_far"] = cars_df.get("pit_stops_so_far", 0).fillna(0).astype(int)
    cars_df["stint_age_laps"] = cars_df.get("stint_age_laps", lap).fillna(lap).astype(int)
    cars_df["pace_last5_avg_ms"] = cars_df.get("pace_last5_avg_ms", np.nan)
    cars_df["pace_delta_vs_median_ms"] = cars_df.get("pace_delta_vs_median_ms", np.nan)
    cars_df["safety_car_flag"] = cars_df.get("safety_car_flag", 0).fillna(0).astype(int)
    cars_df["lap"] = lap

    # Merge with pre_df on driverId
    df = pre_df.merge(cars_df, on="driverId", how="inner")
    df["position_delta_from_grid"] = df["current_position"] - df["grid"]

    # Select only required columns in schema
    keep = ["raceId", "driverId", "constructorId", "label", "race_date"] + IN_RACE_FEATURES
    return df[keep].sort_values("driverId").reset_index(drop=True)
