"""Battery state of charge from pack voltage (and back), using a per-cell voltage -> SoC curve.

The default curve is a typical LiPo resting-voltage table (per cell). A drone model sent by the backend in the
mission payload (`drone_model.soc_curve`, `drone_model.cells`) replaces it, so the drone and the planner agree.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

# (cell volts, SoC %), ascending
DEFAULT_LIPO_CURVE: List[Tuple[float, float]] = [
    (3.27, 0), (3.61, 5), (3.69, 10), (3.71, 15), (3.73, 20), (3.75, 25), (3.77, 30), (3.79, 35), (3.80, 40),
    (3.82, 45), (3.84, 50), (3.85, 55), (3.87, 60), (3.91, 65), (3.95, 70), (3.98, 75), (4.02, 80), (4.08, 85),
    (4.11, 90), (4.15, 95), (4.20, 100),
]


def normalise_curve(curve: Optional[Sequence[Sequence[float]]]) -> List[Tuple[float, float]]:
    """Validated, sorted copy of a curve; the default LiPo curve when missing or invalid."""
    try:
        pts = sorted((float(v), float(s)) for v, s in (curve or []))
    except (TypeError, ValueError):
        pts = []
    if len(pts) < 2 or any(b[0] <= a[0] for a, b in zip(pts, pts[1:])):
        return list(DEFAULT_LIPO_CURVE)
    return pts


def soc_from_voltage(pack_v: Optional[float], cells: int, curve: Optional[Sequence[Sequence[float]]] = None) -> float:
    """Pack voltage -> SoC % (0..100). NaN when the voltage is unknown."""
    if pack_v is None or cells <= 0 or not math.isfinite(pack_v) or pack_v <= 0:
        return float("nan")
    pts = normalise_curve(curve)
    v = pack_v / cells
    if v <= pts[0][0]:
        return pts[0][1]
    if v >= pts[-1][0]:
        return pts[-1][1]
    for (v1, s1), (v2, s2) in zip(pts, pts[1:]):
        if v1 <= v <= v2:
            return s1 + (s2 - s1) * (v - v1) / (v2 - v1)
    return float("nan")  # unreachable


def voltage_from_soc(soc_pct: float, cells: int, curve: Optional[Sequence[Sequence[float]]] = None) -> float:
    """SoC % -> pack voltage (inverse of soc_from_voltage), used by the simulator."""
    pts = normalise_curve(curve)
    s = max(pts[0][1], min(pts[-1][1], soc_pct))
    for (v1, s1), (v2, s2) in zip(pts, pts[1:]):
        if s1 <= s <= s2:
            v = v1 if s2 == s1 else v1 + (v2 - v1) * (s - s1) / (s2 - s1)
            return v * cells
    return pts[-1][0] * cells
