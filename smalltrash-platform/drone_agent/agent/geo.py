"""Small-area geodesy without heavy dependencies (runs on the Jetson as-is).

Distances of a few km are handled in a local tangent plane (equirectangular), error < 0.1 %.
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

R_EARTH = 6378137.0


def offset(lat: float, lon: float, d_north: float, d_east: float) -> Tuple[float, float]:
    """Move (lat, lon) by metres north/east."""
    dlat = d_north / R_EARTH
    dlon = d_east / (R_EARTH * math.cos(math.radians(lat)))
    return lat + math.degrees(dlat), lon + math.degrees(dlon)


def enu(lat0: float, lon0: float, lat: float, lon: float) -> Tuple[float, float]:
    """(east, north) metres of (lat, lon) relative to (lat0, lon0)."""
    d_north = math.radians(lat - lat0) * R_EARTH
    d_east = math.radians(lon - lon0) * R_EARTH * math.cos(math.radians((lat + lat0) / 2.0))
    return d_east, d_north


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    e, n = enu(lat1, lon1, lat2, lon2)
    return math.hypot(e, n)


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Bearing from point 1 to point 2, degrees clockwise from North."""
    e, n = enu(lat1, lon1, lat2, lon2)
    return math.degrees(math.atan2(e, n)) % 360.0


def gsd_m_per_px(alt_m: float, sensor_width_mm: float, focal_mm: float, image_width_px: int) -> float:
    """Ground sampling distance of a nadir camera: GSD = alt * sensor_w / (focal * img_w)."""
    return alt_m * sensor_width_mm / (focal_mm * image_width_px)


def pixel_to_gps(drone_lat: float, drone_lon: float, alt_m: float, heading_deg: float,
                 px: float, py: float, frame_w: int, frame_h: int,
                 sensor_width_mm: float, focal_mm: float) -> Tuple[float, float]:
    """Pixel (px, py) of a nadir frame -> ground lat/lon.

    The image top points along the drone heading, image x grows to the drone's right.
    1. offset from the image centre in pixels -> metres via the GSD
    2. (right, forward) body offset rotated by the heading -> (east, north)
    """
    gsd = gsd_m_per_px(alt_m, sensor_width_mm, focal_mm, frame_w)
    right = (px - frame_w / 2.0) * gsd
    forward = -(py - frame_h / 2.0) * gsd
    h = math.radians(heading_deg)
    east = right * math.cos(h) + forward * math.sin(h)
    north = -right * math.sin(h) + forward * math.cos(h)
    return offset(drone_lat, drone_lon, north, east)


# ---------------------------------------------------------------- polygons (geofence)
def _point_in_ring(x: float, y: float, ring: Sequence[Tuple[float, float]]) -> bool:
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def _dist_point_segment(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


class Geofence:
    """Mission polygon + buffer (metres). `contains()` is true inside the polygon or within `buffer_m` of it."""

    def __init__(self, polygon_lonlat: List[Sequence[float]], buffer_m: float):
        if len(polygon_lonlat) < 3:
            raise ValueError("geofence polygon needs >= 3 vertices")
        self.lat0 = sum(p[1] for p in polygon_lonlat) / len(polygon_lonlat)
        self.lon0 = sum(p[0] for p in polygon_lonlat) / len(polygon_lonlat)
        self.ring = [enu(self.lat0, self.lon0, p[1], p[0]) for p in polygon_lonlat]
        if self.ring[0] != self.ring[-1]:
            self.ring.append(self.ring[0])
        self.buffer_m = buffer_m

    def distance_outside(self, lat: float, lon: float) -> float:
        """0 inside the polygon, otherwise the distance to its boundary in metres."""
        x, y = enu(self.lat0, self.lon0, lat, lon)
        if _point_in_ring(x, y, self.ring):
            return 0.0
        return min(_dist_point_segment(x, y, *a, *b) for a, b in zip(self.ring, self.ring[1:]))

    def contains(self, lat: float, lon: float) -> bool:
        return self.distance_outside(lat, lon) <= self.buffer_m
