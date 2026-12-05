"""Battery feasibility: energy budget, sortie split, the walking rig, the correction factor (pure functions)."""
import math

import pytest

from app.energy import Model, best_speed, dist_m, evaluate
from app.planner import plan_coverage
from app.seed import SEED_MODELS


def model(name: str, **over) -> Model:
    m = next(m for m in SEED_MODELS if m["name"] == name)
    return Model(**{k: v for k, v in {**m, **over}.items() if k in Model.__dataclass_fields__})


def rect(length: float, width: float, lat0=35.5079, lon0=11.0596) -> dict:
    dlat = width / 111_320
    dlon = length / (111_320 * math.cos(math.radians(lat0)))
    ring = [[lon0, lat0], [lon0 + dlon, lat0], [lon0 + dlon, lat0 + dlat], [lon0, lat0 + dlat], [lon0, lat0]]
    return {"type": "Polygon", "coordinates": [ring]}


def plan(length, width, alt=20.0, overlap=0.3, speed=8.0, hfov=68.9):
    return plan_coverage(rect(length, width), alt, overlap, hfov, speed)


def test_small_zone_is_feasible_and_the_budget_adds_up():
    s1 = model("SmallTrash S1")
    p = plan(170, 55)
    r = evaluate(s1, p.waypoints, 8.0, p.area_m2, 20.0, 100.0)
    assert r.feasible and r.level == "green" and not r.sorties
    parts = sum(v for k, v in r.breakdown.items() if k.endswith("_wh"))
    assert r.needed_wh == pytest.approx(parts, abs=0.05)
    # survey energy = distance / speed x P_cruise(8 m/s) = 162 W
    assert r.breakdown["survey_wh"] == pytest.approx(r.survey_m / 8.0 * 162 / 3600, rel=1e-3)
    assert r.available_wh == pytest.approx(74.0 * 0.90 - 74.0 * 0.20)          # 4S 5000 mAh = 74 Wh
    assert r.landing_soc_pct == pytest.approx(100 - r.needed_wh / (74 * 0.9) * 100, abs=0.1)
    assert r.margin_pct > 15 and r.max_area_m2 > p.area_m2


def test_large_zone_is_split_into_sorties_that_each_fit_a_battery():
    s1 = model("SmallTrash S1")
    p = plan(1600, 700)
    r = evaluate(s1, p.waypoints, 8.0, p.area_m2, 20.0, 100.0)
    assert not r.feasible and r.level == "red" and r.margin_pct < 0
    assert len(r.sorties) >= 2
    full = s1.available_wh(100)
    assert all(s.energy_wh <= full + 1e-6 for s in r.sorties)
    assert r.sorties[0].from_wp == 0 and r.sorties[-1].to_wp == len(p.waypoints) - 1
    assert all(a.to_wp == b.from_wp for a, b in zip(r.sorties, r.sorties[1:]))      # no gap, no overlap
    assert 0 < r.coverable_pct < 100 and r.max_area_m2 < p.area_m2
    assert sum(s.survey_m for s in r.sorties) == pytest.approx(r.survey_m, abs=1.0)


def test_low_battery_needs_a_fresh_pack_and_the_first_sortie_uses_what_is_left():
    s1 = model("SmallTrash S1")
    p = plan(600, 200)
    full = evaluate(s1, p.waypoints, 8.0, p.area_m2, 20.0, 100.0)
    low = evaluate(s1, p.waypoints, 8.0, p.area_m2, 20.0, 45.0)
    assert full.feasible and not low.feasible
    assert low.sorties[0].start_soc_pct == 45.0 and low.sorties[1].start_soc_pct == 100.0
    assert low.sorties[0].landing_soc_pct >= s1.reserve_pct / s1.usable_pct * 100 - 0.1


def test_walking_rig_draws_its_electronics_power_for_the_walking_time():
    rig = model("SmallTrash Rig")
    p = plan(120, 60, alt=10.0, speed=1.4, hfov=60.0)
    r = evaluate(rig, p.waypoints, 1.4, p.area_m2, 10.0, 100.0)
    turns = max(0, len(p.waypoints) - 2) * rig.turn_s / 2
    hours = (r.distance_m / 1.4) / 3600                       # the survey + walking back to the start
    assert r.breakdown["takeoff_climb_wh"] == 0 and r.breakdown["landing_wh"] == 0
    assert r.needed_wh == pytest.approx(hours * 12.0 + turns * 11.0 / 3600, rel=1e-3)   # 12 W at 1.4 m/s
    assert r.duration_s == pytest.approx(r.distance_m / 1.4 + turns, rel=1e-3)           # no climb / descent
    assert r.feasible and not any("ceiling" in w for w in r.warnings)                    # a rig has no ceiling
    assert evaluate(rig, p.waypoints, 4.0, p.area_m2, 10.0, 100.0).warnings              # faster than it can walk


def test_correction_factor_scales_the_need_and_home_adds_transit():
    p = plan(170, 55)
    base = evaluate(model("SmallTrash S1"), p.waypoints, 8.0, p.area_m2, 20.0, 100.0)
    worse = evaluate(model("SmallTrash S1", correction_factor=1.3), p.waypoints, 8.0, p.area_m2, 20.0, 100.0)
    assert worse.needed_wh == pytest.approx(base.needed_wh * 1.3, rel=1e-3)
    home = (35.5079 - 300 / 111_320, 11.0596)                                            # 300 m south
    far = evaluate(model("SmallTrash S1"), p.waypoints, 8.0, p.area_m2, 20.0, 100.0, home)
    assert far.breakdown["transit_out_m"] == pytest.approx(dist_m(home, (p.waypoints[0]["lat"], p.waypoints[0]["lon"])), abs=1)
    assert far.needed_wh > base.needed_wh
    assert 9 <= best_speed(model("SmallTrash S1")) <= 13                                 # bottom of P(v)/v
