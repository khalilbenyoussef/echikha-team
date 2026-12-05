"""Planner: the path covers the polygon, line spacing matches the camera geometry, lines follow the longest edge."""
import math

import pytest
from shapely import affinity
from shapely.geometry import LineString, Polygon, mapping, shape

from app.planner import LocalMetric, PlanError, footprint_width_m, line_spacing_m, plan_coverage

LON0, LAT0 = 11.06, 35.505  # Mahdia
HFOV = 68.9


def to_geojson(poly_m: Polygon) -> dict:
    """Polygon drawn in local metres around Mahdia -> GeoJSON WGS84."""
    lm = LocalMetric(LON0, LAT0)
    x0, y0 = lm._fwd.transform(LON0, LAT0)
    return mapping(lm.to_ll(affinity.translate(poly_m, x0, y0)))


def path_m(plan) -> LineString:
    lm = LocalMetric(LON0, LAT0)
    return lm.to_m(shape(plan.path))


def poly_m(plan) -> Polygon:
    lm = LocalMetric(LON0, LAT0)
    return lm.to_m(shape(plan.polygon))


def survey_segments(line: LineString):
    pts = list(line.coords)
    return [(pts[i], pts[i + 1]) for i in range(0, len(pts) - 1, 2)]


def coverage(plan) -> float:
    swath = path_m(plan).buffer(plan.footprint_m / 2.0, cap_style="flat")
    poly = poly_m(plan)
    return swath.intersection(poly).area / poly.area


RECT_30 = affinity.rotate(Polygon([(0, 0), (300, 0), (300, 120), (0, 120)]), 30, origin=(0, 0))
SHAPES = {
    "rectangle_rot30": RECT_30,
    "quadrilateral": Polygon([(0, 0), (260, -30), (310, 140), (40, 110)]),
    "pentagon": Polygon([(0, 0), (200, -20), (260, 90), (120, 180), (-30, 100)]),
}


@pytest.mark.parametrize("name", SHAPES)
@pytest.mark.parametrize("alt,overlap", [(20, 0.3), (30, 0.2), (45, 0.5)])
def test_path_covers_convex_polygon(name, alt, overlap):
    plan = plan_coverage(to_geojson(SHAPES[name]), alt, overlap, HFOV, 8)
    assert coverage(plan) >= 0.995, f"{name}: coverage {coverage(plan):.4f}"


def test_path_covers_concave_polygon():
    l_shape = Polygon([(0, 0), (300, 0), (300, 60), (80, 60), (80, 200), (0, 200)])
    plan = plan_coverage(to_geojson(l_shape), 20, 0.3, HFOV, 8)
    assert coverage(plan) >= 0.98


def test_line_spacing_matches_camera_geometry():
    alt, overlap = 30.0, 0.3
    expected = 2 * alt * math.tan(math.radians(HFOV / 2)) * (1 - overlap)
    assert line_spacing_m(alt, HFOV, overlap) == pytest.approx(expected)
    plan = plan_coverage(to_geojson(RECT_30), alt, overlap, HFOV, 8)
    assert plan.line_spacing_m == pytest.approx(expected, abs=0.01)
    assert plan.footprint_m == pytest.approx(footprint_width_m(alt, HFOV), abs=0.01)

    # measured on the generated path: perpendicular distance between consecutive sweep lines
    segs = survey_segments(path_m(plan))
    assert len(segs) == plan.n_lines >= 2
    (ax, ay), (bx, by) = segs[0]
    ux, uy = (bx - ax) / math.hypot(bx - ax, by - ay), (by - ay) / math.hypot(bx - ax, by - ay)
    offsets = [(-uy) * (p[0][0] - ax) + ux * (p[0][1] - ay) for p in segs]  # signed normal distance
    gaps = [abs(b - a) for a, b in zip(offsets, offsets[1:])]
    for g in gaps:
        assert g == pytest.approx(expected, abs=0.05)


def test_lines_follow_longest_edge():
    plan = plan_coverage(to_geojson(RECT_30), 25, 0.3, HFOV, 8)
    for (ax, ay), (bx, by) in survey_segments(path_m(plan)):
        ang = math.degrees(math.atan2(by - ay, bx - ax)) % 180
        assert ang == pytest.approx(30, abs=0.5)
    assert plan.sweep_angle_deg == pytest.approx(30, abs=0.5)


def test_lines_alternate_direction():
    plan = plan_coverage(to_geojson(RECT_30), 20, 0.3, HFOV, 8)
    dirs = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in survey_segments(path_m(plan))]
    for d1, d2 in zip(dirs, dirs[1:]):
        assert abs(abs(d1 - d2) - math.pi) < 0.02


def test_higher_altitude_means_fewer_lines():
    low = plan_coverage(to_geojson(RECT_30), 15, 0.3, HFOV, 8)
    high = plan_coverage(to_geojson(RECT_30), 50, 0.3, HFOV, 8)
    assert high.n_lines < low.n_lines
    assert high.distance_m < low.distance_m


def test_estimates_are_consistent():
    plan = plan_coverage(to_geojson(RECT_30), 20, 0.3, HFOV, 8)
    assert plan.distance_m == pytest.approx(path_m(plan).length, rel=1e-3)
    assert plan.est_time_s > plan.distance_m / 8
    assert plan.est_battery_pct == pytest.approx(plan.est_time_s / 1500 * 100, abs=0.2)
    assert plan.area_m2 == pytest.approx(300 * 120, rel=0.01)
    assert all(w["alt"] == 20 for w in plan.waypoints)


def test_rejects_bad_input():
    with pytest.raises(PlanError):
        plan_coverage({"type": "Point", "coordinates": [LON0, LAT0]}, 20, 0.3, HFOV, 8)
    with pytest.raises(PlanError):
        plan_coverage(to_geojson(Polygon([(0, 0), (2, 0), (2, 2), (0, 2)])), 20, 0.3, HFOV, 8)
    with pytest.raises(PlanError):
        plan_coverage(to_geojson(RECT_30), 20, 1.0, HFOV, 8)
