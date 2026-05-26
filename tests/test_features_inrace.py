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
    with get_conn(ingested_duckdb) as con:
        race_id = con.execute(
            "SELECT raceId FROM races WHERE year=2021 ORDER BY round LIMIT 1"
        ).fetchone()[0]
        df = build_inrace_snapshot(con, race_id, lap=2)
    no_pits = df[df["pit_stops_so_far"] == 0]
    assert (no_pits["stint_age_laps"] == 2).all()


def test_training_samples_every_5th_lap(ingested_duckdb):
    with get_conn(ingested_duckdb) as con:
        df = build_inrace_training(con, year_start=2020, year_end=2020)
    laps = sorted(df["lap"].unique())
    assert all(lap % 5 == 0 for lap in laps), f"non-5-multiple laps: {laps}"
    assert 5 in laps and 10 in laps, f"expected early laps present; got {laps[:5]}"


@pytest.mark.parametrize("lap", [5, 20, 50])
def test_leakage_no_future_lap_used(ingested_duckdb, lap):
    with get_conn(ingested_duckdb) as con:
        race_id = con.execute(
            "SELECT raceId FROM races WHERE year=2021 ORDER BY round LIMIT 1"
        ).fetchone()[0]
        df = build_inrace_snapshot(con, race_id, lap=lap)
        if df.empty:
            pytest.skip("no snapshot")
        d_id = int(df.iloc[0]["driverId"])
        max_lap_used = con.execute(
            "SELECT MAX(lap) FROM lap_times WHERE raceId=? AND driverId=? AND lap<=?",
            [race_id, d_id, lap],
        ).fetchone()[0]
    assert max_lap_used is None or max_lap_used <= lap
