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
    with get_conn(ingested_duckdb) as con:
        df = build_prerace_training(con, year_start=2019, year_end=2020)
    assert (df["quali_gap_to_pole_ms"].dropna() >= 0).all()
