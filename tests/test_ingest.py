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
