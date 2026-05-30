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


def test_no_future_lap_times_affect_snapshot(ingested_duckdb, tmp_path_factory):
    cases = _sample_cases(ingested_duckdb, n=5)
    for i, (race_id, lap) in enumerate(cases):
        case_db_dir = tmp_path_factory.mktemp(f"mutable_db_case_{i}")
        case_db = case_db_dir / "f1.duckdb"
        shutil.copy(ingested_duckdb, case_db)

        with get_conn(case_db) as con:
            baseline = build_inrace_snapshot(con, race_id, lap)

        # Corrupt future laps in the mutable DB
        con2 = duckdb.connect(str(case_db))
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

        with get_conn(case_db) as con:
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
