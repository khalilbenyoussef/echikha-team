"""Boustrophedon (lawnmower) coverage planner.

1. The polygon (WGS84) is projected to its UTM zone, so all geometry is in metres.
2. It is rotated so that its longest edge is horizontal: the sweep lines run along the longest
   edge, which minimises the number of turns for elongated areas such as beaches.
3. Line spacing = camera footprint width x (1 - overlap), footprint width = 2 * alt * tan(HFOV / 2).
   n = ceil(height / spacing) lines are centred on the polygon, so the spacing is exactly `spacing`.
4. Each line k covers the strip [y_k - s/2, y_k + s/2] of the polygon. Its endpoints are the x-extent of
   that strip, not just of the line itself, so slanted edges stay covered. Concave polygons can give
   several strips per line, and each one becomes its own segment.
5. Lines alternate direction, and the path is rotated back and unprojected to WGS84.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from pyproj import Transformer
import shapely
from shapely import affinity
from shapely.geometry import LineString, Polygon, box, mapping, shape
from shapely.geometry.base import BaseGeometry

# Simple multirotor time/energy model. drone_agent/agent/flight/sim.py uses the same constants,
# so the estimate shown before take-off matches what the simulator burns.
ENDURANCE_S = 1500.0      # 25 min of flight on a full battery
CLIMB_RATE_MS = 3.0
DESCENT_RATE_MS = 2.0
TURN_PENALTY_S = 4.0      # brake + yaw + accelerate at every line end
RESERVE_PCT = 20.0        # the drone returns home at 20 % battery


class PlanError(ValueError):
    pass


def utm_epsg(lon: float, lat: float) -> int:
    zone = min(max(int((lon + 180.0) // 6.0) + 1, 1), 60)
    return (32600 if lat >= 0 else 32700) + zone


class LocalMetric:
    """WGS84 <-> UTM (metres) for the zone of a reference point."""

    def __init__(self, lon: float, lat: float):
        self.epsg = utm_epsg(lon, lat)
        self._fwd = Transformer.from_crs(4326, self.epsg, always_xy=True)
        self._inv = Transformer.from_crs(self.epsg, 4326, always_xy=True)

    def to_m(self, geom: BaseGeometry) -> BaseGeometry:
        return shapely.transform(geom, self._fwd.transform, interleaved=False)

    def to_ll(self, geom: BaseGeometry) -> BaseGeometry:
        return shapely.transform(geom, self._inv.transform, interleaved=False)


def footprint_width_m(altitude_m: float, hfov_deg: float) -> float:
    return 2.0 * altitude_m * math.tan(math.radians(hfov_deg) / 2.0)


def line_spacing_m(altitude_m: float, hfov_deg: float, overlap: float) -> float:
    return footprint_width_m(altitude_m, hfov_deg) * (1.0 - overlap)


def longest_edge_angle(poly: Polygon) -> float:
    coords = list(poly.exterior.coords)
    best_len, best_angle = -1.0, 0.0
    for (x1, y1), (x2, y2) in zip(coords, coords[1:]):
        length = math.hypot(x2 - x1, y2 - y1)
        if length > best_len:
            best_len, best_angle = length, math.atan2(y2 - y1, x2 - x1)
    return best_angle


@dataclass
class Plan:
    waypoints: list[dict]
    path: dict                     # GeoJSON LineString
    polygon: dict                  # GeoJSON Polygon (cleaned)
    distance_m: float
    est_time_s: float
    est_battery_pct: float
    line_spacing_m: float
    footprint_m: float
    n_lines: int
    area_m2: float
    sweep_angle_deg: float         # direction of the sweep lines, degrees from East (counter-clockwise)
    warnings: list[str] = field(default_factory=list)


def _clean_polygon(polygon_geojson: dict) -> Polygon:
    try:
        geom = shape(polygon_geojson)
    except Exception as exc:  # noqa: BLE001
        raise PlanError(f"invalid GeoJSON: {exc}") from exc
    if geom.geom_type != "Polygon":
        raise PlanError("the zone must be a single Polygon")
    if not geom.is_valid:
        geom = geom.buffer(0)
        if geom.geom_type == "MultiPolygon":
            geom = max(geom.geoms, key=lambda g: g.area)
    if geom.is_empty:
        raise PlanError("empty polygon")
    return Polygon(geom.exterior.coords)  # holes are ignored: the drone flies over them anyway


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for lo, hi in sorted(intervals):
        if out and lo <= out[-1][1] + 0.5:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def plan_coverage(polygon_geojson: dict, altitude_m: float, overlap: float, hfov_deg: float,
                  speed_ms: float) -> Plan:
    if not 0.0 <= overlap < 1.0:
        raise PlanError("overlap must be in [0, 1)")
    if altitude_m <= 0 or speed_ms <= 0 or not 1.0 < hfov_deg < 170.0:
        raise PlanError("altitude, speed and HFOV must be positive")

    poly_ll = _clean_polygon(polygon_geojson)
    c = poly_ll.centroid
    lm = LocalMetric(c.x, c.y)
    poly = lm.to_m(poly_ll)
    if poly.area < 25.0:
        raise PlanError("polygon too small (< 25 m2)")

    angle = longest_edge_angle(poly)
    origin = poly.centroid
    rot = affinity.rotate(poly, -angle, origin=origin, use_radians=True)

    fw = footprint_width_m(altitude_m, hfov_deg)
    s = fw * (1.0 - overlap)
    minx, miny, maxx, maxy = rot.bounds
    height = maxy - miny
    n = max(1, math.ceil(height / s - 1e-9))
    y0 = miny + (height - (n - 1) * s) / 2.0

    rows: list[list[tuple[tuple[float, float], tuple[float, float]]]] = []
    for k in range(n):
        y = y0 + k * s
        lo = miny - 1.0 if k == 0 else y - s / 2.0
        hi = maxy + 1.0 if k == n - 1 else y + s / 2.0
        strip = rot.intersection(box(minx - 1.0, lo, maxx + 1.0, hi))
        parts = [g for g in getattr(strip, "geoms", [strip]) if g.geom_type == "Polygon" and g.area > 0.05]
        intervals = _merge_intervals([(p.bounds[0], p.bounds[2]) for p in parts])
        segs = [((x1, y), (x2, y)) for x1, x2 in intervals if x2 - x1 > 0.1]
        if segs:
            rows.append(segs)

    pts: list[tuple[float, float]] = []
    for i, segs in enumerate(rows):
        if i % 2 == 1:
            segs = [(b, a) for a, b in reversed(segs)]
        for a, b in segs:
            pts.extend((a, b))
    if len(pts) < 2:
        raise PlanError("could not generate a path for this polygon")

    path_m = affinity.rotate(LineString(pts), angle, origin=origin, use_radians=True)
    path_ll = lm.to_ll(path_m)
    waypoints = [{"lat": round(lat, 7), "lon": round(lon, 7), "alt": float(altitude_m)}
                 for lon, lat in path_ll.coords]

    distance = path_m.length
    n_turns = max(0, len(pts) // 2 - 1)
    est_time = (distance / speed_ms + n_turns * TURN_PENALTY_S
                + altitude_m / CLIMB_RATE_MS + altitude_m / DESCENT_RATE_MS)
    est_batt = est_time / ENDURANCE_S * 100.0

    warnings: list[str] = []
    if est_batt > 100.0 - RESERVE_PCT:
        warnings.append(f"Needs ~{est_batt:.0f}% battery: above the {100 - RESERVE_PCT:.0f}% budget "
                        f"(the drone returns home at {RESERVE_PCT:.0f}%). Split the zone or fly higher.")
    if poly.area > 2_000_000:
        warnings.append("Zone larger than 2 km2: consider several missions.")

    return Plan(
        waypoints=waypoints,
        path=mapping(path_ll),
        polygon=mapping(poly_ll),
        distance_m=round(distance, 1),
        est_time_s=round(est_time, 1),
        est_battery_pct=round(est_batt, 1),
        line_spacing_m=round(s, 2),
        footprint_m=round(fw, 2),
        n_lines=len(rows),
        area_m2=round(poly.area, 1),
        sweep_angle_deg=round(math.degrees(angle) % 180.0, 2),
        warnings=warnings,
    )
