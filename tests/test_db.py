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
