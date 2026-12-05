"""Pack voltage <-> state of charge. Same default curve as the drone agent (drone_agent/agent/battery.py)."""
from __future__ import annotations

import math
from typing import Sequence

# resting LiPo voltage per cell -> state of charge (%)
DEFAULT_LIPO_CURVE: list[list[float]] = [
    [3.27, 0], [3.61, 5], [3.69, 10], [3.71, 15], [3.73, 20], [3.75, 25], [3.77, 30], [3.79, 35], [3.80, 40],
    [3.82, 45], [3.84, 50], [3.85, 55], [3.87, 60], [3.91, 65], [3.95, 70], [3.98, 75], [4.02, 80], [4.08, 85],
    [4.11, 90], [4.15, 95], [4.20, 100],
]


def normalise_curve(curve: Sequence[Sequence[float]] | None) -> list[list[float]]:
    """A valid curve has >= 2 points with strictly increasing volts and non-decreasing 0..100 %. Else: default."""
    try:
        pts = [[float(v), float(p)] for v, p in (curve or [])]
    except (TypeError, ValueError):
        return DEFAULT_LIPO_CURVE
    if len(pts) < 2 or any(b[0] <= a[0] or b[1] < a[1] for a, b in zip(pts, pts[1:])):
        return DEFAULT_LIPO_CURVE
    if any(not 0 <= p <= 100 for _, p in pts):
        return DEFAULT_LIPO_CURVE
    return pts


def soc_from_voltage(pack_v: float | None, cells: int, curve: Sequence[Sequence[float]] | None = None) -> float:
    """Percent (0..100) from the pack voltage; NaN when unknown."""
    if pack_v is None or not cells or pack_v <= 0 or math.isnan(pack_v):
        return float("nan")
    pts = normalise_curve(curve)
    v = pack_v / cells
    if v <= pts[0][0]:
        return pts[0][1]
    if v >= pts[-1][0]:
        return pts[-1][1]
    for (v0, p0), (v1, p1) in zip(pts, pts[1:]):
        if v <= v1:
            return p0 + (p1 - p0) * (v - v0) / (v1 - v0)
    return pts[-1][1]


def voltage_from_soc(soc: float, cells: int, curve: Sequence[Sequence[float]] | None = None) -> float:
    pts = normalise_curve(curve)
    soc = max(pts[0][1], min(pts[-1][1], soc))
    for (v0, p0), (v1, p1) in zip(pts, pts[1:]):
        if soc <= p1:
            return cells * (v0 + (v1 - v0) * ((soc - p0) / (p1 - p0) if p1 > p0 else 0.0))
    return cells * pts[-1][0]
