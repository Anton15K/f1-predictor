"""WebSocket live loop: reads events from replay or f1-dash, pushes predictions."""
from __future__ import annotations

import asyncio
from datetime import date
import logging
from pathlib import Path

from fastapi import WebSocket

from f1pred.data.db import get_conn
from f1pred.live.client import F1DashSSEClient
from f1pred.live.state_tracker import RaceState, build_driver_id_map
from f1pred.replay.source import ReplaySource
from f1pred.features.in_race import build_inrace_features_from_state, _total_laps
from f1pred.features.pre_race import build_prerace_for_race
from f1pred.models.predict import ModelBundle, renormalize_to_podium

log = logging.getLogger(__name__)


def _find_live_race_id(con) -> int:
    """Find the race closest to today's date in the database."""
    today = date.today().isoformat()
    row = con.execute(
        """
        SELECT raceId FROM races
        ORDER BY abs(epoch(date) - epoch(CAST(? AS DATE))) ASC
        LIMIT 1
        """,
        [today],
    ).fetchone()
    return row[0] if row else 1


async def run_live_loop(
    *,
    ws: WebSocket,
    bundle: ModelBundle,
    db_path: Path,
    race_id_param: str,
) -> None:
    source_stream = _make_source(race_id_param, db_path)
    state = RaceState()
    driver_map: dict[str, int] = {}
    current_lap_sent = -1
    
    # Resolve race_id for inference (Option 1)
    with get_conn(db_path) as con:
        if race_id_param == "live":
            race_id_for_inference = _find_live_race_id(con)
        else:
            try:
                race_id_for_inference = int(race_id_param)
            except ValueError:
                await ws.send_json({"error": f"bad race_id: {race_id_param}"})
                return
        
        # Load pre-race features once (caching)
        pre_df = build_prerace_for_race(con, race_id_for_inference)
        total_laps = _total_laps(con, race_id_for_inference) or 50
        
        # Fetch drivers schema mapping details
        drivers_rows = con.execute(
            "SELECT driverId, code FROM drivers"
        ).df().to_dict("records")

    async for evt in source_stream:
        state.apply_patch(evt["data"])
        
        # Build driver ID mapping once we have driver list
        if not driver_map and state.drivers:
            driver_map = build_driver_id_map(state.drivers, drivers_rows)
            
        # Inject driverId into state drivers
        for nr_str, d_id in driver_map.items():
            if nr_str in state.drivers:
                state.drivers[nr_str]["driverId"] = d_id

        lap = state.current_lap
        if lap <= current_lap_sent or lap < 1:
            continue
        current_lap_sent = lap

        # Compute live state snapshot
        state_snap = state.snapshot()
        
        # Build features from live state (Option 1)
        df = build_inrace_features_from_state(pre_df, state_snap, total_laps)
        
        probs = {}
        if not df.empty:
            X = df[bundle.inrace_feature_cols].to_numpy()
            raw = bundle.inrace_booster.predict(X)
            cal = bundle.inrace_calibrator.transform(raw)
            probs = {int(row["driverId"]): float(p) for row, p in zip(df.to_dict("records"), cal, strict=True)}
            
            # Identify retired drivers and set to 0.0%
            all_drivers = set(pre_df["driverId"].astype(int).tolist())
            retired_ids = {driver_map[nr] for nr in state.retired_drivers if nr in driver_map}
            for d_id in all_drivers:
                if d_id not in probs or d_id in retired_ids:
                    probs[d_id] = 0.0
            
            # Apply iterative raking normalization
            probs = renormalize_to_podium(probs)

        # Send packet to frontend
        enriched_positions = []
        for car in state_snap["cars"]:
            nr_str = str(car["nr"])
            d_info = state.drivers.get(nr_str, {})
            d_id = driver_map.get(nr_str)
            enriched_positions.append({
                **car,
                "driverId": d_id,
                "name": d_info.get("name") or "",
                "family_name": d_info.get("family_name") or "",
                "short_name": d_info.get("short_name") or "",
                "team": d_info.get("team") or "",
                "team_color": d_info.get("team_color") or "#cccccc",
            })

        await ws.send_json({
            "lap": lap,
            "probs": {str(k): v for k, v in probs.items()},
            "positions": enriched_positions,
        })


def _make_source(race_id_param: str, db_path: Path):
    if race_id_param == "live":
        client = F1DashSSEClient()
        return client.stream()
    else:
        src = ReplaySource(db_path=db_path, race_id=int(race_id_param), lap_delay_s=0.05)
        return src.stream()
