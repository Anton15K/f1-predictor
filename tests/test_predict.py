from pathlib import Path

import pytest

from f1pred.data.db import get_conn
from f1pred.models.predict import (
    ModelBundle,
    predict_podium_inrace,
    predict_podium_prerace,
    renormalize_to_podium,
)


@pytest.fixture(scope="module")
def bundle() -> ModelBundle:
    path = Path("artifacts/models")
    if not (path / "prerace.lgb").exists():
        pytest.skip("models not trained")
    return ModelBundle.load(path)


def test_renormalize_sums_to_three():
    probs = {1: 0.5, 2: 0.3, 3: 0.1, 4: 0.05, 5: 0.05}
    out = renormalize_to_podium(probs)
    assert abs(sum(out.values()) - 3.0) < 1e-5
    assert all(0 <= v <= 1 for v in out.values())


def test_renormalize_preserves_ranking():
    probs = {1: 0.3, 2: 0.25, 3: 0.2, 4: 0.15, 5: 0.1}
    out = renormalize_to_podium(probs)
    assert out[1] > out[2] > out[3] > out[4] > out[5]


def test_prerace_prediction_for_past_race(bundle, ingested_duckdb):
    with get_conn(ingested_duckdb) as con:
        race_id = con.execute(
            "SELECT raceId FROM races WHERE year=2021 ORDER BY round LIMIT 1"
        ).fetchone()[0]
        out = predict_podium_prerace(bundle, con, race_id)
    assert isinstance(out, dict) and len(out) >= 10
    assert all(0 <= v <= 1 for v in out.values())
    assert abs(sum(out.values()) - 3.0) < 1e-4


def test_inrace_prediction_at_halfway(bundle, ingested_duckdb):
    with get_conn(ingested_duckdb) as con:
        race_id = con.execute(
            "SELECT raceId FROM races WHERE year=2021 ORDER BY round LIMIT 1"
        ).fetchone()[0]
        out = predict_podium_inrace(bundle, con, race_id, lap=30)
    assert isinstance(out, dict) and len(out) >= 10
    assert all(0 <= v <= 1 for v in out.values())
    assert abs(sum(out.values()) - 3.0) < 1e-4


def test_renormalize_short_circuit_three_or_fewer_active():
    # 3 active drivers out of 5 total
    probs = {1: 0.5, 2: 0.3, 3: 0.1, 4: 0.0, 5: 0.0}
    out = renormalize_to_podium(probs)
    assert out == {1: 1.0, 2: 1.0, 3: 1.0, 4: 0.0, 5: 0.0}

    # 2 active drivers out of 4 total
    probs = {1: 0.5, 2: 0.0, 3: 0.2, 4: 0.0}
    out = renormalize_to_podium(probs)
    assert out == {1: 1.0, 2: 0.0, 3: 1.0, 4: 0.0}
