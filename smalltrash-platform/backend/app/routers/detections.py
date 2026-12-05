from __future__ import annotations

import csv
import io
import json
import uuid
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response, StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..access import Principal, can_see_detection, current_user, detection_scope
from ..db import get_db
from ..models import Detection
from ..serializers import detection_dict

router = APIRouter(prefix="/api/detections", tags=["detections"])


class Filters:
    def __init__(
        self,
        mission_id: str | None = Query(None),
        drone_id: str | None = Query(None),
        cls: str | None = Query(None, description="comma-separated classes, e.g. Plastic,Glass"),
        min_conf: float = Query(0.0, ge=0, le=1),
        bbox: str | None = Query(None, description="minLon,minLat,maxLon,maxLat"),
        since: datetime | None = Query(None),
        late: bool | None = Query(None),
        limit: int = Query(5000, ge=1, le=50000),
    ):
        self.mission_id, self.drone_id, self.cls, self.min_conf = mission_id, drone_id, cls, min_conf
        self.bbox, self.since, self.late, self.limit = bbox, since, late, limit

    def apply(self, q):
        if self.mission_id:
            try:
                q = q.where(Detection.mission_id == uuid.UUID(self.mission_id))
            except ValueError as exc:
                raise HTTPException(422, "bad mission_id") from exc
        if self.drone_id:
            q = q.where(Detection.drone_id == self.drone_id)
        if self.cls:
            q = q.where(Detection.cls.in_([c.strip() for c in self.cls.split(",") if c.strip()]))
        if self.min_conf:
            q = q.where(Detection.confidence >= self.min_conf)
        if self.bbox:
            try:
                x1, y1, x2, y2 = (float(v) for v in self.bbox.split(","))
            except ValueError as exc:
                raise HTTPException(422, "bbox must be minLon,minLat,maxLon,maxLat") from exc
            q = q.where(func.ST_Intersects(Detection.geom, func.ST_MakeEnvelope(x1, y1, x2, y2, 4326)))
        if self.since:
            q = q.where(Detection.ts >= self.since)
        if self.late is not None:
            q = q.where(Detection.late.is_(self.late))
        return q


def _query(db: Session, f: Filters, user: Principal) -> list[Detection]:
    q = f.apply(select(Detection).where(detection_scope(user)))
    return list(db.scalars(q.order_by(Detection.ts, Detection.seq).limit(f.limit)).all())


@router.get("")
def list_detections(f: Filters = Depends(), user: Principal = Depends(current_user), db: Session = Depends(get_db)):
    return [detection_dict(d) for d in _query(db, f, user)]


CSV_FIELDS = ["id", "seq", "drone_id", "mission_id", "ts", "class", "confidence", "lat", "lon", "size_m",
              "drone_lat", "drone_lon", "drone_alt", "drone_heading", "image_key", "late", "received_at"]


@router.get("/export.csv")
def export_csv(f: Filters = Depends(), user: Principal = Depends(current_user), db: Session = Depends(get_db)):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_FIELDS)
    w.writeheader()
    for d in _query(db, f, user):
        row = detection_dict(d)
        drone = row.pop("drone")
        row.pop("image_url")
        row.update({f"drone_{k}": v for k, v in drone.items()})
        w.writerow(row)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=detections.csv"})


@router.get("/export.geojson")
def export_geojson(f: Filters = Depends(), user: Principal = Depends(current_user), db: Session = Depends(get_db)):
    features = []
    for d in _query(db, f, user):
        props = detection_dict(d)
        features.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [d.lon, d.lat]},
                         "properties": props})
    body = json.dumps({"type": "FeatureCollection", "features": features})
    return Response(body, media_type="application/geo+json",
                    headers={"Content-Disposition": "attachment; filename=detections.geojson"})


@router.get("/{detection_id}")
def get_detection(detection_id: str, user: Principal = Depends(current_user), db: Session = Depends(get_db)):
    try:
        d = db.get(Detection, uuid.UUID(detection_id))
    except ValueError:
        d = None
    if d is None or not can_see_detection(db, user, d):
        raise HTTPException(404, "detection not found")
    return detection_dict(d)
