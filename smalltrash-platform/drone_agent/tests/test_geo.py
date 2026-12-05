import math

import pytest

from agent.geo import Geofence, distance_m, enu, gsd_m_per_px, offset, pixel_to_gps

LAT, LON = 35.5078, 11.0600
CAM = dict(sensor_width_mm=6.17, focal_mm=4.5)
W, H = 3840, 2160


def test_gsd_formula():
    # GSD = alt * sensor_w / (focal * img_w)
    assert gsd_m_per_px(20, 6.17, 4.5, 3840) == pytest.approx(20 * 6.17 / (4.5 * 3840))


def test_image_centre_is_below_the_drone():
    lat, lon = pixel_to_gps(LAT, LON, 20, 37, W / 2, H / 2, W, H, **CAM)
    assert distance_m(LAT, LON, lat, lon) < 1e-6


@pytest.mark.parametrize("heading,expected_bearing", [(0, 90), (90, 180), (180, 270), (270, 0)])
def test_right_of_centre_rotates_with_heading(heading, expected_bearing):
    """A pixel to the right of the image centre is on the drone's right-hand side."""
    gsd = gsd_m_per_px(20, CAM["sensor_width_mm"], CAM["focal_mm"], W)
    lat, lon = pixel_to_gps(LAT, LON, 20, heading, W / 2 + 500, H / 2, W, H, **CAM)
    e, n = enu(LAT, LON, lat, lon)
    assert math.hypot(e, n) == pytest.approx(500 * gsd, rel=1e-3)
    assert math.degrees(math.atan2(e, n)) % 360 == pytest.approx(expected_bearing, abs=0.1)


def test_top_of_image_is_ahead_of_the_drone():
    lat, lon = pixel_to_gps(LAT, LON, 30, 90, W / 2, 0, W, H, **CAM)   # heading East, top edge
    e, n = enu(LAT, LON, lat, lon)
    gsd = gsd_m_per_px(30, CAM["sensor_width_mm"], CAM["focal_mm"], W)
    assert e == pytest.approx(H / 2 * gsd, rel=1e-3) and abs(n) < 0.01


def test_offset_roundtrip():
    lat, lon = offset(LAT, LON, 120.0, -45.0)
    e, n = enu(LAT, LON, lat, lon)
    assert e == pytest.approx(-45.0, abs=0.01) and n == pytest.approx(120.0, abs=0.01)


def test_geofence_buffer():
    ring = []
    for dn, de in [(0, 0), (0, 200), (60, 200), (60, 0), (0, 0)]:
        lat, lon = offset(LAT, LON, dn, de)
        ring.append([lon, lat])
    gf = Geofence(ring, buffer_m=50)
    assert gf.contains(*offset(LAT, LON, 30, 100))               # inside
    assert gf.contains(*offset(LAT, LON, 60 + 40, 100))          # 40 m outside: inside the buffer
    assert not gf.contains(*offset(LAT, LON, 60 + 60, 100))      # 60 m outside
    assert gf.distance_outside(*offset(LAT, LON, -30, 100)) == pytest.approx(30, abs=0.1)
