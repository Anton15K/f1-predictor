"""FastAPI dashboard backend.

Endpoints:
  GET  /api/health
  GET  /api/races?year=YYYY
  GET  /api/predict/prerace?race_id=<int>
  WS   /ws/live?race_id=<int>           (replay)
  WS   /ws/live?race_id=live            (subscribe to f1-dash)

Static frontend served at /.
"""
from __future__ import annotations

import os
from pathlib import Path

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from f1pred.data.db import DEFAULT_DB_PATH, get_conn
from f1pred.models.predict import ModelBundle, predict_podium_prerace
from f1pred.serve.ws import run_live_loop

STATIC_DIR = Path(__file__).parent / "static"


def _db_path() -> Path:
    env = os.environ.get("F1PRED_DB_PATH")
    return Path(env) if env else DEFAULT_DB_PATH


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.bundle = ModelBundle.load(Path("artifacts/models"))
    except FileNotFoundError as e:
        # Just raise or log, but tests shouldn't crash during import
        raise RuntimeError("Server failed to start: Models not trained.") from e
    yield


def create_app() -> FastAPI:
    app = FastAPI(title="f1-predictor", lifespan=lifespan)

    @app.get("/api/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.get("/api/races")
    async def list_races(year: int) -> list[dict]:
        with get_conn(_db_path()) as con:
            rows = con.execute(
                "SELECT raceId, year, round, name, date FROM races WHERE year = ? ORDER BY round",
                [year],
            ).df().to_dict("records")
        # Convert date to string for JSON serialization
        for r in rows:
            if hasattr(r["date"], "isoformat"):
                r["date"] = r["date"].isoformat()
        return rows

    @app.get("/api/predict/prerace")
    async def prerace(race_id: int, request: Request) -> JSONResponse:
        with get_conn(_db_path()) as con:
            probs = predict_podium_prerace(request.app.state.bundle, con, race_id)
        # Fetch driver details for labels
        with get_conn(_db_path()) as con:
            drivers = con.execute(
                "SELECT driverId, code, surname FROM drivers"
            ).df().set_index("driverId").to_dict("index")
        
        output_probs = {}
        for k, v in probs.items():
            info = drivers.get(k, {})
            label = info.get("code") or info.get("surname") or str(k)
            output_probs[str(k)] = {
                "prob": v,
                "label": label
            }
        return JSONResponse({"race_id": race_id, "probs": output_probs})

    @app.websocket("/ws/live")
    async def live(ws: WebSocket):
        await ws.accept()
        race_id_param = ws.query_params.get("race_id", "live")
        try:
            await run_live_loop(
                ws=ws,
                bundle=ws.app.state.bundle,
                db_path=_db_path(),
                race_id_param=race_id_param,
            )
        except WebSocketDisconnect:
            return
        except Exception as e:
            try:
                await ws.send_json({"error": str(e)})
            except:
                pass
            return

    # Ensure static directory exists
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
    return app


app = create_app()
