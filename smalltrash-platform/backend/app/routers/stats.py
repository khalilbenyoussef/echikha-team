from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select, true
from sqlalchemy.orm import Session

from ..access import Principal, current_user, detection_scope, drone_scope, mission_scope
from ..db import get_db
from ..models import Detection, Drone, Mission

router = APIRouter(prefix="/api/stats", tags=["stats"])


@router.get("")
def stats(mission_id: str | None = Query(None), user: Principal = Depends(current_user),
          db: Session = Depends(get_db)):
    det_cond, mis_cond = true(), true()
    if mission_id:
        try:
            mid = uuid.UUID(mission_id)
        except ValueError as exc:
            raise HTTPException(422, "bad mission_id") from exc
        det_cond, mis_cond = Detection.mission_id == mid, Mission.id == mid
    det_cond, mis_cond = det_cond & detection_scope(user), mis_cond & mission_scope(user)
    rows = db.execute(select(Detection.cls, func.count(), func.avg(Detection.confidence))
                      .where(det_cond).group_by(Detection.cls)).all()
    late = db.scalar(select(func.count()).select_from(Detection).where(det_cond, Detection.late.is_(True))) or 0
    dup = db.scalar(select(func.coalesce(func.sum(Mission.duplicates_ignored), 0)).where(mis_cond)) or 0
    return {
        "total": sum(r[1] for r in rows),
        "by_class": {r[0]: r[1] for r in rows},
        "avg_confidence_by_class": {r[0]: round(float(r[2]), 3) for r in rows},
        "late": late,
        "duplicates_ignored": int(dup),
        "missions": db.scalar(select(func.count()).select_from(Mission).where(mission_scope(user))),
        "drones_online": db.scalar(select(func.count()).select_from(Drone)
                                   .where(Drone.online.is_(True), drone_scope(user))),
    }
