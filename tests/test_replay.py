import asyncio

from f1pred.data.db import get_conn
from f1pred.live.state_tracker import RaceState
from f1pred.replay.source import ReplaySource


def test_replay_emits_initial_then_updates(ingested_duckdb):
    async def run():
        with get_conn(ingested_duckdb) as con:
            race_id = con.execute(
                "SELECT raceId FROM races WHERE year=2021 ORDER BY round LIMIT 1"
            ).fetchone()[0]
            src = ReplaySource(ingested_duckdb, race_id=race_id, lap_delay_s=0.0)
            events = []
            async for evt in src.stream():
                events.append(evt)
                if len(events) >= 50:
                    break
        return events

    events = asyncio.get_event_loop().run_until_complete(run())
    assert events[0]["event"] == "initial"
    assert any(e["event"] == "update" for e in events)


def test_replay_updates_drive_state_tracker(ingested_duckdb):
    async def run():
        with get_conn(ingested_duckdb) as con:
            race_id = con.execute(
                "SELECT raceId FROM races WHERE year=2021 ORDER BY round LIMIT 1"
            ).fetchone()[0]
            src = ReplaySource(ingested_duckdb, race_id=race_id, lap_delay_s=0.0)
            rs = RaceState()
            async for evt in src.stream():
                rs.apply_patch(evt["data"])
                if rs.current_lap >= 5:
                    break
        return rs.current_lap

    lap = asyncio.get_event_loop().run_until_complete(run())
    assert lap >= 5
