"""Battery feasibility of a mission for a drone model (pure functions, unit-tested).

energy_needed  = take-off/climb + transit home -> first waypoint + survey distance / speed x P_cruise(speed)
                 + turns x turn_s x hover power + transit back home + landing, all x model correction factor
energy_avail   = capacity_Ah x nominal_V x SoC x usable% - capacity_Ah x nominal_V x reserve%

When it does not fit, the path is split at waypoints into sorties that each fit one battery (the first one on the
current charge, the next ones on fresh packs), and cheaper variants are suggested.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

ORANGE_MARGIN_PCT = 15.0
CLIMB_RATE_MS = 3.0
DESCENT_RATE_MS = 2.0


def interp(points: Sequence[Sequence[float]], x: float) -> float:
    """Piecewise-linear interpolation, clamped at both ends."""
    pts = sorted((float(a), float(b)) for a, b in points)
    if x <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return pts[-1][1]


def dist_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Haversine distance between (lat, lon) points."""
    r = 6371008.8
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dp, dl = p2 - p1, math.radians(b[1] - a[1])
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(h)))


@dataclass
class Model:
    """The energy-relevant fields of a DroneModel row (or of the mission's drone_model block)."""
    name: str
    cells: int
    capacity_mah: float
    nominal_v: float
    usable_pct: float
    reserve_pct: float
    hover_power_w: float
    cruise_power: list
    takeoff_climb_wh: float = 0.0
    landing_wh: float = 0.0
    turn_s: float = 4.0
    max_speed_ms: float = 15.0
    max_altitude_m: float = 120.0
    correction_factor: float = 1.0
    soc_curve: list | None = None

    @classmethod
    def of(cls, m: Any) -> "Model":
        return cls(**{k: getattr(m, k) for k in cls.__dataclass_fields__})

    @property
    def pack_wh(self) -> float:
        return self.capacity_mah / 1000.0 * self.nominal_v

    def available_wh(self, soc_pct: float) -> float:
        return self.pack_wh * soc_pct / 100.0 * self.usable_pct / 100.0 - self.pack_wh * self.reserve_pct / 100.0

    def soc_after(self, soc_pct: float, used_wh: float) -> float:
        """State of charge after drawing `used_wh` (the usable part of the pack maps to 0..100 %)."""
        return soc_pct - used_wh / (self.pack_wh * self.usable_pct / 100.0) * 100.0


@dataclass
class Costs:
    """Per-leg costs for one model / speed (Wh and seconds, correction factor included)."""
    model: Model
    speed: float
    climb_s: float
    descent_s: float

    @property
    def p_cruise(self) -> float:
        return interp(self.model.cruise_power, self.speed)

    def leg_wh(self, d: float) -> float:
        return d / self.speed * self.p_cruise / 3600.0 * self.model.correction_factor

    def turn_wh(self) -> float:            # a lawnmower turn spans two waypoints: half a turn per waypoint
        return self.model.turn_s / 2.0 * self.model.hover_power_w / 3600.0 * self.model.correction_factor

    def fixed_wh(self) -> float:
        return (self.model.takeoff_climb_wh + self.model.landing_wh) * self.model.correction_factor


@dataclass
class Sortie:
    index: int
    from_wp: int
    to_wp: int
    energy_wh: float
    duration_s: float
    survey_m: float
    start_soc_pct: float
    landing_soc_pct: float


@dataclass
class Result:
    feasible: bool
    level: str
    margin_pct: float
    needed_wh: float
    available_wh: float
    start_soc_pct: float
    landing_soc_pct: float
    duration_s: float
    distance_m: float
    survey_m: float
    area_m2: float
    max_area_m2: float
    coverable_pct: float
    breakdown: dict
    sorties: list[Sortie] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _sorties(c: Costs, pts: list[tuple[float, float]], home: tuple[float, float], start_soc: float) -> list[Sortie]:
    """Greedy split at waypoints: each sortie = take-off, transit to wp i, survey to wp j, transit home, landing."""
    m = c.model
    out: list[Sortie] = []
    i, soc, n = 0, start_soc, len(pts)
    while i < n - 1:
        avail = m.available_wh(soc)
        e = c.fixed_wh() + c.leg_wh(dist_m(home, pts[i]))
        t, survey, j = dist_m(home, pts[i]) / c.speed, 0.0, i
        while j < n - 1:
            d = dist_m(pts[j], pts[j + 1])
            step = c.leg_wh(d) + (c.turn_wh() if j + 1 < n - 1 else 0.0)
            if e + step + c.leg_wh(dist_m(pts[j + 1], home)) > avail:
                break
            e += step
            t += d / c.speed + (m.turn_s / 2.0 if j + 1 < n - 1 else 0.0)
            survey += d
            j += 1
        if j == i:                                   # not even one leg on this battery
            if soc >= 100.0:
                break                                # one survey line is longer than a full battery allows
            soc = 100.0                              # skip the partly empty pack: start on a fresh one
            continue
        e += c.leg_wh(dist_m(pts[j], home))
        t += dist_m(pts[j], home) / c.speed + c.climb_s + c.descent_s
        out.append(Sortie(len(out) + 1, i, j, round(e, 2), round(t, 1), round(survey, 1), round(soc, 1),
                          round(m.soc_after(soc, e), 1)))
        i, soc = j, 100.0
    return out


def evaluate(model: Model, waypoints: list[dict], speed_ms: float, area_m2: float, altitude_m: float,
             start_soc_pct: float, home: tuple[float, float] | None = None) -> Result:
    pts = [(float(w["lat"]), float(w["lon"])) for w in waypoints]
    home = home or pts[0]
    climb_s = altitude_m / CLIMB_RATE_MS if model.takeoff_climb_wh > 0 else 0.0
    descent_s = altitude_m / DESCENT_RATE_MS if model.landing_wh > 0 else 0.0
    c = Costs(model, speed_ms, climb_s, descent_s)

    survey = sum(dist_m(a, b) for a, b in zip(pts, pts[1:]))
    out_m, back_m = dist_m(home, pts[0]), dist_m(pts[-1], home)
    interior = max(0, len(pts) - 2)
    cf = model.correction_factor
    breakdown = {
        "takeoff_climb_wh": model.takeoff_climb_wh * cf,
        "transit_out_wh": c.leg_wh(out_m),
        "survey_wh": c.leg_wh(survey),
        "turns_wh": interior * c.turn_wh(),
        "transit_back_wh": c.leg_wh(back_m),
        "landing_wh": model.landing_wh * cf,
    }
    needed = sum(breakdown.values())
    breakdown = {k: round(v, 2) for k, v in breakdown.items()}
    breakdown.update(cruise_power_w=round(c.p_cruise, 1), correction_factor=round(cf, 3), transit_out_m=round(out_m),
                     transit_back_m=round(back_m))
    avail = model.available_wh(start_soc_pct)
    duration = (out_m + survey + back_m) / speed_ms + interior * model.turn_s / 2.0 + climb_s + descent_s
    margin = (avail - needed) / avail * 100.0 if avail > 0 else -100.0
    feasible = avail > 0 and needed <= avail

    # area coverable now: what is left after the fixed costs, at this mission's survey energy per m2
    per_m2 = (breakdown["survey_wh"] + breakdown["turns_wh"]) / area_m2 if area_m2 else 0.0
    fixed = needed - breakdown["survey_wh"] - breakdown["turns_wh"]
    max_area = max(0.0, (avail - fixed) / per_m2) if per_m2 else 0.0

    res = Result(
        feasible=feasible, level="red" if not feasible else ("orange" if margin < ORANGE_MARGIN_PCT else "green"),
        margin_pct=round(margin, 1), needed_wh=round(needed, 2), available_wh=round(max(avail, 0.0), 2),
        start_soc_pct=round(start_soc_pct, 1), landing_soc_pct=round(model.soc_after(start_soc_pct, needed), 1),
        duration_s=round(duration, 1), distance_m=round(out_m + survey + back_m, 1), survey_m=round(survey, 1),
        area_m2=round(area_m2, 1), max_area_m2=round(max_area, 1),
        coverable_pct=100.0 if feasible else 0.0, breakdown=breakdown,
    )
    if speed_ms > model.max_speed_ms:
        res.warnings.append(f"{speed_ms:g} m/s is above the {model.name} maximum of {model.max_speed_ms:g} m/s")
    if model.max_altitude_m >= 10 and altitude_m > model.max_altitude_m:     # (ground rigs ignore the altitude)
        res.warnings.append(f"{altitude_m:g} m is above the {model.name} ceiling of {model.max_altitude_m:g} m")
    if not feasible:
        res.sorties = _sorties(c, pts, home, start_soc_pct)
        first = res.sorties[0] if res.sorties and res.sorties[0].start_soc_pct == round(start_soc_pct, 1) else None
        res.coverable_pct = round(min(100.0, (first.survey_m / survey * 100.0) if first and survey else 0.0), 1)
        if res.sorties and res.sorties[-1].to_wp < len(pts) - 1:
            res.warnings.append("a single survey line is longer than one full battery allows: fly faster or split "
                                "the zone")
    return res


def best_speed(model: Model) -> float:
    """Speed with the lowest energy per metre (P(v) / v) within the cruise table and the model's maximum."""
    speeds = sorted({float(s) for s, _ in model.cruise_power if 0 < float(s) <= model.max_speed_ms})
    if not speeds:
        return model.max_speed_ms
    fine = [speeds[0] + k * (speeds[-1] - speeds[0]) / 50 for k in range(51)] if len(speeds) > 1 else speeds
    return min(fine, key=lambda v: interp(model.cruise_power, v) / v)
