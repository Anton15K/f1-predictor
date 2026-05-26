"""Replay a past race as SSE-shaped patch events."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import AsyncIterator

from f1pred.data.db import get_conn


class ReplaySource:
    def __init__(self, db_path: Path | str, race_id: int, lap_delay_s: float = 0.2) -> None:
        self.db_path = Path(db_path)
        self.race_id = race_id
        self.lap_delay_s = lap_delay_s

    async def stream(self) -> AsyncIterator[dict]:
        """Yields dicts of shape {"event": "initial"|"update", "data": {...}}."""
        with get_conn(self.db_path) as con:
            drivers_rows = con.execute(
                """
                SELECT d.driverId, d.code, d.number, d.forename, d.surname, c.name AS team_name
                FROM results res
                JOIN drivers d USING (driverId)
                JOIN constructors c USING (constructorId)
                WHERE res.raceId = ?
                """,
                [self.race_id],
            ).df()
            
            drivers_payload = {
                str(int(row["number"]) if row["number"] is not None else int(row["driverId"])): {
                    "nr": int(row["number"]) if row["number"] is not None else int(row["driverId"]),
                    "name": row["forename"],
                    "family_name": row["surname"],
                    "short_name": row["code"] or "",
                    "team": row["team_name"] or "",
                    "team_color": "#cccccc",
                    "driverId": int(row["driverId"]),
                }
                for _, row in drivers_rows.iterrows()
            }
            yield {"event": "initial", "data": {"drivers": drivers_payload, "timings": {}}}

            laps = con.execute(
                "SELECT MAX(lap) FROM lap_times WHERE raceId = ?", [self.race_id]
            ).fetchone()[0] or 0
            
            pits_by_lap = con.execute(
                "SELECT lap, driverId FROM pit_stops WHERE raceId = ? ORDER BY lap",
                [self.race_id],
            ).df()
            
            pits_by_lap_dict = {}
            if not pits_by_lap.empty:
                pits_by_lap_dict = pits_by_lap.groupby("lap")["driverId"].apply(list).to_dict()
                
            driver_to_nr = {int(row["driverId"]): int(row["number"]) if row["number"] is not None else int(row["driverId"]) for _, row in drivers_rows.iterrows()}

            cum_ms: dict[int, int] = {}
            for lap in range(1, laps + 1):
                lap_rows = con.execute(
                    "SELECT driverId, position, milliseconds FROM lap_times WHERE raceId = ? AND lap = ?",
                    [self.race_id, lap],
                ).fetchall()
                if not lap_rows:
                    continue
                
                # Check for retirements (drivers in drivers_rows but not in lap_rows)
                active_drivers_this_lap = {int(row[0]) for row in lap_rows}
                retired_this_lap = set(driver_to_nr.keys()) - active_drivers_this_lap

                for d_id, _, ms in lap_rows:
                    cum_ms[int(d_id)] = cum_ms.get(int(d_id), 0) + int(ms or 0)
                
                leader = min(cum_ms.values()) if cum_ms else 0

                timings: dict[str, dict] = {}
                for d_id, pos, ms in lap_rows:
                    nr = str(driver_to_nr.get(int(d_id), int(d_id)))
                    timings[nr] = {
                        "position": int(pos) if pos is not None else None,
                        "laps": lap,
                        "leader_gap": cum_ms[int(d_id)] - leader,
                        "last_laptime": int(ms) if ms is not None else None,
                        "status": "Active"
                    }
                
                # Inject retired driver statuses
                for d_id in retired_this_lap:
                    nr = str(driver_to_nr.get(d_id, d_id))
                    timings[nr] = {
                        "status": "Retired",
                        "in_pit": False
                    }
                    
                yield {"event": "update", "data": {"timings": timings}}

                # Send pit stop events if any occurred on this lap
                if lap in pits_by_lap_dict:
                    pit_timings: dict[str, dict] = {}
                    for d_id in pits_by_lap_dict[lap]:
                        nr = str(driver_to_nr.get(int(d_id), int(d_id)))
                        pit_timings[nr] = {"in_pit": True}
                    yield {"event": "update", "data": {"timings": pit_timings}}

                if self.lap_delay_s > 0:
                    await asyncio.sleep(self.lap_delay_s)
