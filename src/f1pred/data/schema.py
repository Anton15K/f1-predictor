"""Pinned CSV column schemas.

Ingest hard-fails if any required column is missing from the dropped-in CSV.
Extra columns produce a warning but do not fail.
"""

REQUIRED_COLUMNS: dict[str, list[str]] = {
    "circuits.csv": ["circuitId", "circuitRef", "name", "location", "country", "lat", "lng", "alt", "url"],
    "constructor_results.csv": ["constructorResultsId", "raceId", "constructorId", "points", "status"],
    "constructor_standings.csv": ["constructorStandingsId", "raceId", "constructorId", "points", "position", "positionText", "wins"],
    "constructors.csv": ["constructorId", "constructorRef", "name", "nationality", "url"],
    "driver_standings.csv": ["driverStandingsId", "raceId", "driverId", "points", "position", "positionText", "wins"],
    "drivers.csv": ["driverId", "driverRef", "number", "code", "forename", "surname", "dob", "nationality", "url"],
    "lap_times.csv": ["raceId", "driverId", "lap", "position", "time", "milliseconds"],
    "pit_stops.csv": ["raceId", "driverId", "stop", "lap", "time", "duration", "milliseconds"],
    "qualifying.csv": ["qualifyId", "raceId", "driverId", "constructorId", "number", "position", "q1", "q2", "q3"],
    "races.csv": ["raceId", "year", "round", "circuitId", "name", "date", "time", "url"],
    "results.csv": ["resultId", "raceId", "driverId", "constructorId", "number", "grid", "position", "positionText", "positionOrder", "points", "laps", "time", "milliseconds", "fastestLap", "rank", "fastestLapTime", "fastestLapSpeed", "statusId"],
    "seasons.csv": ["year", "url"],
    "sprint_results.csv": ["resultId", "raceId", "driverId", "constructorId", "number", "grid", "position", "positionText", "positionOrder", "points", "laps", "time", "milliseconds", "fastestLap", "fastestLapTime", "statusId"],
    "status.csv": ["statusId", "status"],
}
