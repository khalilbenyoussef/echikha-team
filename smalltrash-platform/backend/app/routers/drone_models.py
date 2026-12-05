"""Drone models (energy model of each drone type). Everyone signed in can read them; only admins edit."""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..access import Principal, current_user, require_admin
from ..battery import DEFAULT_LIPO_CURVE
from ..calibration import WINDOW, calibration_dict, refresh_factor
from ..db import get_db
from ..models import Drone, DroneModel, EnergyCalibration
from ..schemas import DroneModelIn, DroneModelUpdate
from ..serializers import model_dict

router = APIRouter(tags=["drone models"])

NOMINAL_CELL_V = {"LiPo": 3.7, "LiHV": 3.8, "Li-ion": 3.6}


def _model(db: Session, model_id: int) -> DroneModel:
    m = db.get(DroneModel, model_id)
    if m is None:
        raise HTTPException(404, "drone model not found")
    return m


@router.get("/api/models")
def list_models(_: Principal = Depends(current_user), db: Session = Depends(get_db)):
    return [model_dict(m) for m in db.scalars(select(DroneModel).order_by(DroneModel.name))]


@router.get("/api/models/{model_id}")
def get_model(model_id: int, _: Principal = Depends(current_user), db: Session = Depends(get_db)):
    return model_dict(_model(db, model_id))


@router.post("/api/admin/models", status_code=201)
def create_model(req: DroneModelIn, _: Principal = Depends(require_admin), db: Session = Depends(get_db)):
    if db.scalar(select(DroneModel.id).where(DroneModel.name == req.name.strip())):
        raise HTTPException(409, "a model with this name already exists")
    data = req.model_dump()
    data["name"] = req.name.strip()
    data["nominal_v"] = req.nominal_v or round(req.cells * NOMINAL_CELL_V[req.chemistry], 2)
    data["soc_curve"] = req.soc_curve or DEFAULT_LIPO_CURVE
    m = DroneModel(**data, correction_factor=1.0)
    db.add(m)
    db.commit()
    return model_dict(m)


@router.patch("/api/admin/models/{model_id}")
def update_model(model_id: int, req: DroneModelUpdate, _: Principal = Depends(require_admin),
                 db: Session = Depends(get_db)):
    m = _model(db, model_id)
    for k in req.model_fields_set:
        v = getattr(req, k)
        if v is None and k not in ("max_wind_ms", "soc_curve"):
            continue
        if k == "soc_curve" and v is None:
            v = DEFAULT_LIPO_CURVE
        if k == "name":
            v = v.strip()
            if db.scalar(select(DroneModel.id).where(DroneModel.name == v, DroneModel.id != m.id)):
                raise HTTPException(409, "a model with this name already exists")
        setattr(m, k, v)
    db.commit()
    return model_dict(m)


@router.delete("/api/admin/models/{model_id}", status_code=204)
def delete_model(model_id: int, _: Principal = Depends(require_admin), db: Session = Depends(get_db)):
    m = _model(db, model_id)
    if db.scalar(select(Drone.id).where(Drone.model_id == m.id).limit(1)):
        raise HTTPException(409, "drones use this model: change their model first")
    db.delete(m)
    db.commit()


@router.get("/api/admin/models/{model_id}/calibrations")
def list_calibrations(model_id: int, _: Principal = Depends(require_admin), db: Session = Depends(get_db)):
    """Predicted vs measured energy of the model's finished missions; `used` = in the current median window."""
    dm = _model(db, model_id)
    rows = db.scalars(select(EnergyCalibration).where(EnergyCalibration.model_id == model_id)
                      .order_by(EnergyCalibration.created_at.desc(), EnergyCalibration.id.desc()).limit(50)).all()
    used = [c.id for c in rows if dm.calibration_reset_at is None or c.created_at > dm.calibration_reset_at][:WINDOW]
    return {"correction_factor": dm.correction_factor,
            "calibration_reset_at": dm.calibration_reset_at.isoformat() if dm.calibration_reset_at else None,
            "window": WINDOW, "samples": [calibration_dict(c, c.id in used) for c in rows]}


@router.post("/api/admin/models/{model_id}/calibration/reset")
def reset_calibration(model_id: int, _: Principal = Depends(require_admin), db: Session = Depends(get_db)):
    """Back to the nominal model (factor 1); older samples stay listed but no longer count."""
    dm = _model(db, model_id)
    dm.calibration_reset_at = datetime.now(timezone.utc)
    refresh_factor(db, dm)
    db.commit()
    return model_dict(dm)
