import asyncio
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from f1pred.serve.app import create_app
from f1pred.data.db import get_conn


@pytest.fixture
def client(ingested_duckdb, monkeypatch):
    models_dir = Path("artifacts/models")
    if not (models_dir / "prerace.lgb").exists():
        pytest.skip("models not trained")
    monkeypatch.setenv("F1PRED_DB_PATH", str(ingested_duckdb))
    app = create_app()
    with TestClient(app) as c:
        yield c


def test_end_to_end_replay_predictions(client, ingested_duckdb):
    # Find a race from 2021
    with get_conn(ingested_duckdb) as con:
        race_id = con.execute(
            "SELECT raceId FROM races WHERE year=2021 ORDER BY round LIMIT 1"
        ).fetchone()[0]

    # Connect to websocket
    with client.websocket_connect(f"/ws/live?race_id={race_id}") as ws:
        # Read the first 10 frames
        frames = []
        for _ in range(10):
            try:
                frame = ws.receive_json()
                frames.append(frame)
            except Exception as e:
                # websocket might close if race is short or has ended
                break

        assert len(frames) > 0, "No frames received from replay WebSocket"

        for idx, f in enumerate(frames):
            assert "lap" in f, f"Frame {idx} missing 'lap'"
            assert "probs" in f, f"Frame {idx} missing 'probs'"
            assert "positions" in f, f"Frame {idx} missing 'positions'"
            
            lap = f["lap"]
            probs = f["probs"]
            positions = f["positions"]

            assert lap >= 1, f"Expected lap >= 1, got {lap}"
            assert len(probs) > 0, "Expected non-empty probabilities dict"
            assert len(positions) > 0, "Expected non-empty positions list"

            # Verify that sum of probabilities is ~3.0 (podium places count)
            sum_prob = sum(probs.values())
            assert abs(sum_prob - 3.0) < 0.01, f"Expected probabilities to sum to ~3.0, got {sum_prob} at lap {lap}"

            # Verify that DNF status sets probability to 0.0
            for car in positions:
                if car.get("is_retired"):
                    d_id = car.get("driverId")
                    if d_id is not None:
                        prob = probs.get(str(d_id))
                        assert prob == 0.0, f"Expected retired driver {d_id} to have 0.0 probability, got {prob} at lap {lap}"
                        
            # Verify driver details are enriched in positions
            for car in positions:
                assert "driverId" in car
                assert "short_name" in car
                assert "team" in car
                assert "team_color" in car
