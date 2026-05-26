from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from f1pred.serve.app import create_app


@pytest.fixture
def client(ingested_duckdb, monkeypatch):
    models_dir = Path("artifacts/models")
    if not (models_dir / "prerace.lgb").exists():
        pytest.skip("models not trained")
    monkeypatch.setenv("F1PRED_DB_PATH", str(ingested_duckdb))
    app = create_app()
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_list_races(client):
    r = client.get("/api/races", params={"year": 2021})
    assert r.status_code == 200
    data = r.json()
    assert isinstance(data, list) and len(data) > 10


def test_prerace_prediction_endpoint(client):
    r = client.get("/api/races", params={"year": 2021})
    race_id = r.json()[0]["raceId"]
    r = client.get("/api/predict/prerace", params={"race_id": race_id})
    assert r.status_code == 200
    probs = r.json()["probs"]
    assert 1 <= len(probs) <= 25
    assert abs(sum(v["prob"] for v in probs.values()) - 3.0) < 0.01


def test_ws_live_replay(client):
    r = client.get("/api/races", params={"year": 2021})
    race_id = r.json()[0]["raceId"]
    with client.websocket_connect(f"/ws/live?race_id={race_id}") as ws:
        # Read a handful of frames
        frames = []
        for _ in range(3):
            frames.append(ws.receive_json())
        assert all("probs" in f for f in frames)
