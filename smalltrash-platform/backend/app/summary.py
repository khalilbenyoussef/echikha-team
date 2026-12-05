"""Per-mission summary: counts per class, area actually covered, distance flown, duration."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from .models import Detection, Mission

_TRACK_SQL = text("""
WITH t AS (
    SELECT ST_MakeLine(geom ORDER BY ts) AS line
    FROM telemetry WHERE mission_id = :mid AND mode = 'AUTO'
)
SELECT
    CASE WHEN ST_NPoints(t.line) > 1 THEN ST_Length(t.line::geography) END AS flown_m,
    CASE WHEN ST_NPoints(t.line) > 1 THEN
        ST_Area(ST_Intersection(m.polygon::geography, ST_Buffer(t.line::geography, :half_w)))
    END AS covered_m2
FROM t, missions m WHERE m.id = :mid
""")


def mission_summary(s: Session, m: Mission) -> dict:
    by_class = dict(s.execute(
        select(Detection.cls, func.count()).where(Detection.mission_id == m.id).group_by(Detection.cls)).all())
    late = s.scalar(select(func.count()).select_from(Detection)
                    .where(Detection.mission_id == m.id, Detection.late.is_(True))) or 0
    avg_conf = s.scalar(select(func.avg(Detection.confidence)).where(Detection.mission_id == m.id))
    row = s.execute(_TRACK_SQL, {"mid": m.id, "half_w": m.footprint_m / 2.0}).first()
    flown = float(row.flown_m) if row and row.flown_m is not None else 0.0
    covered = float(row.covered_m2) if row and row.covered_m2 is not None else 0.0
    duration = None
    if m.started_at:
        end = m.finished_at or datetime.now(timezone.utc)
        duration = round((end - m.started_at).total_seconds(), 1)
    return {
        "detections": sum(by_class.values()),
        "by_class": by_class,
        "late": late,
        "avg_confidence": round(float(avg_conf), 3) if avg_conf is not None else None,
        "duplicates_ignored": m.duplicates_ignored,
        "distance_flown_m": round(flown, 1),
        "area_covered_m2": round(min(covered, m.area_m2), 1),
        "coverage_pct": round(min(100.0, covered / m.area_m2 * 100.0), 1) if m.area_m2 else 0.0,
        "duration_s": duration,
    }
