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
        "time": "VARCHAR",  # Some rows might have malformed times, keeping as VARCHAR is safer
    },
    "drivers.csv": {
        "dob": "DATE",
    },
    "pit_stops.csv": {
        "duration": "VARCHAR",  # Sometimes contains MM:SS.xxx or decimal seconds; keeping as VARCHAR is safer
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
