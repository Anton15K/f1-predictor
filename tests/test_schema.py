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
