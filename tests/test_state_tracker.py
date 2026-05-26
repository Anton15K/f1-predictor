from f1pred.live.state_tracker import RaceState, build_driver_id_map


def test_merge_update_patches_nested_values():
    s = RaceState()
    s.apply_patch({"timings": {"44": {"position": 1, "laps": 5}}})
    s.apply_patch({"timings": {"44": {"laps": 6}, "1": {"position": 2, "laps": 6}}})
    assert s.timings["44"]["position"] == 1  # unchanged
    assert s.timings["44"]["laps"] == 6  # patched
    assert s.timings["1"]["position"] == 2  # inserted


def test_current_lap_takes_max_across_drivers():
    s = RaceState()
    s.apply_patch({"timings": {"44": {"laps": 10}, "1": {"laps": 9}}})
    assert s.current_lap == 10


def test_snapshot_returns_ordered_positions():
    s = RaceState()
    s.apply_patch({
        "timings": {
            "44": {"position": 1, "laps": 10, "leader_gap": 0},
            "1": {"position": 2, "laps": 10, "leader_gap": 1500},
            "16": {"position": 3, "laps": 10, "leader_gap": 3000},
        }
    })
    snap = s.snapshot()
    assert [d["nr"] for d in snap["cars"]] == [44, 1, 16]


def test_build_driver_id_map_prefers_code():
    drivers_csv = [
        {"driverId": 1, "code": "HAM"},
        {"driverId": 20, "code": "VET"},
    ]
    # live short_name "HAM" maps to driverId 1
    live_drivers = {"44": {"short_name": "HAM"}, "5": {"short_name": "VET"}}
    out = build_driver_id_map(live_drivers, drivers_csv)
    assert out == {"44": 1, "5": 20}


def test_build_driver_id_map_falls_back_to_negative_for_unknown():
    drivers_csv = [{"driverId": 1, "code": "HAM"}]
    live_drivers = {"99": {"short_name": "XYZ"}}
    out = build_driver_id_map(live_drivers, drivers_csv)
    # Unknown code must still be in the map, as a sentinel (negative)
    assert "99" in out and out["99"] < 0
