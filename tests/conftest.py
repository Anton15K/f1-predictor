from pathlib import Path
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_DIR = REPO_ROOT / "F1 World Championship Archive"


@pytest.fixture(scope="session")
def archive_dir() -> Path:
    if not ARCHIVE_DIR.is_dir():
        pytest.skip(f"Archive not present at {ARCHIVE_DIR}")
    return ARCHIVE_DIR


@pytest.fixture
def tmp_duckdb(tmp_path) -> Path:
    return tmp_path / "test.duckdb"


@pytest.fixture(scope="session")
def ingested_duckdb(archive_dir, tmp_path_factory) -> Path:
    """Session-scoped: ingest once, reuse across tests."""
    from f1pred.data.ingest import ingest

    path = tmp_path_factory.mktemp("db") / "f1.duckdb"
    ingest(archive_dir, path)
    return path
