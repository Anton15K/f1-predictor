"""In-memory race state tracker.

Consumes patch dicts (from f1-dash SSE updates) via `apply_patch`, maintains a
merged view, and exposes `snapshot()` — a stable dict for feature builders.

Also provides driver-id mapping from f1-dash short codes to archive driverIds.
"""
from __future__ import annotations

import itertools
import logging
from typing import Any, Iterable

import numpy as np

log = logging.getLogger(__name__)

_UNKNOWN_COUNTER = itertools.count(-1, -1)


def _deep_merge(base: dict[str, Any], update: dict[str, Any]) -> None:
    """Mirror f1-dash's merge semantics (object into object, else replace)."""
    for k, v in update.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v


class RaceState:
    def __init__(self) -> None:
        self.drivers: dict[str, Any] = {}
        self.timings: dict[str, Any] = {}
        self._raw: dict[str, Any] = {}
        
        # In-memory history for live feature engineering (Option 1)
        self.lap_times_history: dict[str, list[int]] = {}
        self.pit_stops_history: dict[str, set[int]] = {}  # set of laps where they pitted
        self.cum_ms: dict[str, int] = {}
        self.retired_drivers: set[str] = set()
        self.last_processed_lap: dict[str, int] = {}

    def apply_patch(self, patch: dict[str, Any]) -> None:
        _deep_merge(self._raw, patch)
        self.drivers = self._raw.get("drivers", {}) or {}
        
        # TIMINGS update processing
        timings_update = patch.get("timings", {}) or {}
        for nr, t in timings_update.items():
            if not isinstance(t, dict):
                continue
            
            # Check for DNF/retirement status
            status = t.get("status", "")
            if status in ("Retired", "DNF", "Out", "Collision", "Accident", "Mechanical"):
                self.retired_drivers.add(nr)

            # Check if a new lap was completed
            laps = t.get("laps")
            if laps is not None:
                last_lap = self.last_processed_lap.get(nr, 0)
                if laps > last_lap:
                    self.last_processed_lap[nr] = laps
                    
                    # Log lap time
                    last_laptime = t.get("last_laptime")
                    if last_laptime is not None and last_laptime > 0:
                        # Append to rolling lap times history (last 5)
                        history = self.lap_times_history.setdefault(nr, [])
                        history.append(int(last_laptime))
                        if len(history) > 5:
                            history.pop(0)
                        
                        # Add to cumulative milliseconds
                        self.cum_ms[nr] = self.cum_ms.get(nr, 0) + int(last_laptime)

            # Check for pit stop event
            if t.get("in_pit") is True:
                current_lap = self.timings.get(nr, {}).get("laps", 0)
                if current_lap > 0:
                    self.pit_stops_history.setdefault(nr, set()).add(current_lap)

        self.timings = self._raw.get("timings", {}) or {}

    @property
    def current_lap(self) -> int:
        laps = [t.get("laps") for t in self.timings.values() if t.get("laps") is not None]
        return max(laps) if laps else 0

    def snapshot(self) -> dict[str, Any]:
        cars = []
        current_lap = self.current_lap
        
        # Calculate median of recent lap averages for pace delta
        driver_averages = {}
        for nr, history in self.lap_times_history.items():
            if history:
                driver_averages[nr] = np.mean(history)
        
        median_recent_pace = np.median(list(driver_averages.values())) if driver_averages else np.nan

        # Safety car heuristic: median time on current lap is > 1.5x median pace
        current_lap_times = []
        for nr in self.timings:
            last_laptime = self.timings[nr].get("last_laptime")
            if last_laptime and last_laptime > 0:
                current_lap_times.append(last_laptime)
        
        current_lap_median = np.median(current_lap_times) if current_lap_times else np.nan
        is_safety_car = 0
        if not np.isnan(current_lap_median) and not np.isnan(median_recent_pace):
            if current_lap_median > median_recent_pace * 1.45:
                is_safety_car = 1

        for nr_str, t in self.timings.items():
            try:
                nr = int(nr_str)
            except ValueError:
                continue

            history = self.lap_times_history.get(nr_str, [])
            avg_pace = float(np.mean(history)) if history else np.nan
            delta_vs_median = avg_pace - median_recent_pace if not np.isnan(avg_pace) and not np.isnan(median_recent_pace) else np.nan
            
            pits = list(self.pit_stops_history.get(nr_str, set()))
            pit_stops_so_far = len(pits)
            last_pit_lap = max(pits) if pits else 0
            stint_age_laps = current_lap - last_pit_lap

            # Check DNF status
            is_retired = nr_str in self.retired_drivers
            
            cars.append({
                "nr": nr,
                "position": t.get("position"),
                "laps": t.get("laps"),
                "leader_gap_ms": t.get("leader_gap"),
                "interval_ms": t.get("interval"),
                "best_laptime_ms": t.get("best_laptime"),
                "last_laptime_ms": t.get("last_laptime"),
                "cum_ms": self.cum_ms.get(nr_str, np.nan),
                
                # In-memory features computed live
                "pit_stops_so_far": pit_stops_so_far,
                "stint_age_laps": stint_age_laps,
                "pace_last5_avg_ms": avg_pace,
                "pace_delta_vs_median_ms": delta_vs_median,
                "safety_car_flag": is_safety_car,
                "is_retired": is_retired,
            })
            
        cars.sort(key=lambda c: (c["position"] if c["position"] is not None else 99))
        return {
            "current_lap": current_lap,
            "cars": cars,
            "drivers": self.drivers,
        }


def build_driver_id_map(
    live_drivers: dict[str, dict], drivers_csv_rows: Iterable[dict]
) -> dict[str, int]:
    """Map f1-dash driver key (racing nr as string) → archive driverId.

    Uses the `short_name` / `code` join; unknown codes get a fresh negative
    sentinel so the state tracker can still function.
    """
    code_to_id = {row["code"]: int(row["driverId"]) for row in drivers_csv_rows if row.get("code")}
    out: dict[str, int] = {}
    for nr, payload in live_drivers.items():
        code = (payload or {}).get("short_name") or (payload or {}).get("code")
        if code and code in code_to_id:
            out[nr] = code_to_id[code]
        else:
            out[nr] = next(_UNKNOWN_COUNTER)
    return out
