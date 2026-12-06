"""python test_planner.py"""
import json, math
from pathlib import Path

import planner

CFG = json.loads((Path(__file__).parent / "config.json").read_text(encoding="utf-8"))
LAT, LON = 36.9, 10.35
D_LAT = 100 / 111_320                      # 100 m north
D_LON = 100 / (111_320 * math.cos(math.radians(LAT)))
SQUARE = [[LAT, LON], [LAT, LON + D_LON], [LAT + D_LAT, LON + D_LON], [LAT + D_LAT, LON]]   # 1 hectare


def raises(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def test_area_and_track():
    q = planner.quote(SQUARE, 1, 12, CFG)
    assert abs(q["area_ha"] - 1.0) < 0.01, q["area_ha"]
    expected = 10_000 / CFG["swath_m"]
    assert 0.9 * expected < q["track_m"] < 1.2 * expected, q["track_m"]


def test_more_drones_finish_sooner():
    one, four = planner.quote(SQUARE, 1, 12, CFG), planner.quote(SQUARE, 4, 12, CFG)
    assert four["mission_hours"] < one["mission_hours"] / 2
    assert len(four["paths"]) == 4
    total = sum(planner.length(p) for p in four["paths"])
    assert abs(total - four["track_m"]) < 1, (total, four["track_m"])


def test_depth_and_drones_change_price():
    shallow, deep = planner.quote(SQUARE, 2, 8, CFG), planner.quote(SQUARE, 2, 45, CFG)
    assert deep["price"] > shallow["price"]
    assert planner.quote(SQUARE, 3, 8, CFG)["price"] > planner.quote(SQUARE, 2, 8, CFG)["price"]
    assert shallow["profit"] == shallow["price"] - shallow["running_cost"] and shallow["profit"] > 0


def test_limits():
    assert raises(lambda: planner.quote(SQUARE, 0, 10, CFG))
    assert raises(lambda: planner.quote(SQUARE, CFG["max_drones"] + 1, 10, CFG))
    assert raises(lambda: planner.quote(SQUARE, 1, CFG["max_depth_m"] + 1, CFG))
    assert raises(lambda: planner.quote(SQUARE[:2], 1, 10, CFG))
    assert raises(lambda: planner.quote([[LAT, LON], [LAT + 1, LON], [LAT + 1, LON + 1]], 1, 10, CFG))   # far too big
    assert raises(lambda: planner.quote([[float("nan"), LON]] + SQUARE[1:], 1, 10, CFG))
    assert raises(lambda: planner.quote([["a", "b"]] + SQUARE[1:], 1, 10, CFG))


def test_long_thin_area_is_refused():
    tall = [[LAT, LON], [LAT + 1, LON], [LAT + 1, LON + 0.0000005], [LAT, LON + 0.0000005]]   # 111 km long, under 1 ha
    assert raises(lambda: planner.quote(tall, 1, 10, CFG))


def test_position_along_path():
    path = planner.quote(SQUARE, 1, 10, CFG)["paths"][0]
    assert planner.position(path, 0) == path[0]
    assert planner.position(path, 1) == path[-1]


def test_matching_counts_each_object_once():
    from server import match
    truth = [[1, 0, 0, 10, 10], [2, 20, 20, 30, 30]]
    assert match([[1, 0.9, 0, 0, 10, 10], [1, 0.8, 0, 0, 10, 10]], truth) == 1       # duplicate is not a second hit
    assert match([[1, 0.9, 20, 20, 30, 30]], truth) == 0                               # right place, wrong class
    assert match([[1, 0.9, 0, 0, 10, 10], [2, 0.5, 21, 21, 31, 31]], truth) == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
