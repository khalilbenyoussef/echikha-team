from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from geoalchemy2.shape import from_shape
from shapely.geometry import shape
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from ..access import Principal, current_user, get_drone, get_mission, mission_scope
from ..db import get_db
from ..ingest import TERMINAL
from ..models import Detection, Drone, DroneModel, Mission, Telemetry
from ..mqtt_service import BrokerUnavailable
from ..planner import PlanError, plan_coverage
from ..battery import soc_from_voltage
from ..energy import Model, best_speed, dist_m, evaluate
from ..schemas import FeasibilityRequest, MissionCreate, MissionUpdate, PlanRequest, SendRequest
from ..serializers import mission_dict
from ..state import mqtt_service, settings
from ..summary import mission_summary
from ..ws_hub import hub

router = APIRouter(prefix="/api/missions", tags=["missions"])


def _hfov(req: PlanRequest, dm: DroneModel | None) -> float:
    return req.hfov_deg or (dm.camera_hfov_deg if dm else settings.camera_hfov_deg)


def _plan(req: PlanRequest, dm: DroneModel | None = None, altitude: float | None = None,
          overlap: float | None = None):
    try:
        return plan_coverage(req.polygon, altitude or req.altitude_m, req.overlap if overlap is None else overlap,
                             _hfov(req, dm), req.speed_ms)
    except PlanError as exc:
        raise HTTPException(422, str(exc)) from exc


def _drone_model(db: Session, user: Principal, drone_id: str | None) -> tuple[Drone | None, DroneModel | None]:
    if not drone_id:
        return None, None
    d = get_drone(db, user, drone_id)
    return d, (db.get(DroneModel, d.model_id) if d.model_id else None)


def start_soc(drone: Drone, dm: DroneModel, battery: str) -> tuple[float, str]:
    """State of charge at take-off: a fresh pack, or the drone's (live / last known) pack voltage."""
    if battery == "full":
        return 100.0, "fresh battery"
    if drone.battery_v:
        soc = soc_from_voltage(drone.battery_v, dm.cells, dm.soc_curve)
        if soc == soc:   # not NaN
            return soc, f"{drone.battery_v:.2f} V {'now' if drone.online else '(last known)'}"
    if drone.battery is not None:
        return float(drone.battery), f"{drone.battery:.0f}% reported{'' if drone.online else ' (last known)'}"
    return 100.0, "unknown: full battery assumed"


def feasibility_of(drone: Drone, dm: DroneModel, waypoints: list, speed_ms: float, area_m2: float,
                   altitude_m: float, battery: str) -> dict:
    soc, source = start_soc(drone, dm, battery)
    home = None
    if drone.lat is not None and drone.lon is not None and waypoints:
        here = (drone.lat, drone.lon)
        if dist_m(here, (waypoints[0]["lat"], waypoints[0]["lon"])) < 5000:   # farther: it is driven to the site
            home = here
    r = evaluate(Model.of(dm), waypoints, speed_ms, area_m2, altitude_m, soc, home)
    out = asdict(r)
    out.update(soc_source=source, battery=battery, model={"id": dm.id, "name": dm.name}, home_known=home is not None)
    return out


def model_payload(dm: DroneModel | None) -> dict | None:
    """Optional `drone_model` block of the mission message: lets the drone convert voltage -> % with its own
    curve and lets the simulator draw power like the real model."""
    if dm is None:
        return None
    return {"name": dm.name, "chemistry": dm.chemistry, "cells": dm.cells, "capacity_mah": dm.capacity_mah,
            "nominal_v": dm.nominal_v, "soc_curve": dm.soc_curve, "usable_pct": dm.usable_pct,
            "reserve_pct": dm.reserve_pct, "hover_power_w": dm.hover_power_w, "cruise_power": dm.cruise_power,
            "takeoff_climb_wh": dm.takeoff_climb_wh, "landing_wh": dm.landing_wh, "turn_s": dm.turn_s,
            "correction_factor": dm.correction_factor}


def mission_payload(m: Mission, dm: DroneModel | None = None) -> dict:
    """drones/{id}/mission message (docs/mqtt.md)."""
    out = {
        "mission_id": str(m.id),
        "polygon": mission_dict(m, full=False)["polygon"],
        "waypoints": m.waypoints,
        "altitude_m": m.altitude_m,
        "speed_ms": m.speed_ms,
        "overlap": m.overlap,
    }
    if dm is not None:
        out["drone_model"] = model_payload(dm)
    return out


@router.post("/plan")
def plan(req: PlanRequest, user: Principal = Depends(current_user), db: Session = Depends(get_db)):
    """Polygon -> lawnmower path + distance / time / battery estimate (nothing stored)."""
    _, dm = _drone_model(db, user, req.drone_id)
    p = _plan(req, dm)
    return {**asdict(p), "altitude_m": req.altitude_m, "speed_ms": req.speed_ms, "overlap": req.overlap,
            "hfov_deg": _hfov(req, dm)}


@router.post("/feasibility")
def feasibility(req: FeasibilityRequest, user: Principal = Depends(current_user), db: Session = Depends(get_db)):
    """Can this drone fly this zone on its current (or a fresh) battery? Margin, landing %, sorties, suggestions."""
    drone, dm = _drone_model(db, user, req.drone_id)
    if dm is None:
        raise HTTPException(409, f"drone {req.drone_id} has no model: an administrator must set it")
    p = _plan(req, dm)
    out = feasibility_of(drone, dm, p.waypoints, req.speed_ms, p.area_m2, req.altitude_m, req.battery)
    out.update(n_lines=p.n_lines, line_spacing_m=p.line_spacing_m)
    if out["level"] == "green":
        return out

    def variant(label: str, **kw) -> bool:
        alt, ov = kw.get("altitude", req.altitude_m), kw.get("overlap", req.overlap)
        speed, battery = kw.get("speed", req.speed_ms), kw.get("battery", req.battery)
        try:
            q = _plan(req, dm, altitude=alt, overlap=ov)
        except HTTPException:
            return False
        r = feasibility_of(drone, dm, q.waypoints, speed, q.area_m2, alt, battery)
        if r["feasible"] and r["margin_pct"] > out["margin_pct"]:
            out["suggestions"].append(f"{label}: {q.n_lines} lines, margin {r['margin_pct']:.0f}%, "
                                      f"landing at {r['landing_soc_pct']:.0f}%")
            return True
        return False

    if req.battery == "current" and out["start_soc_pct"] < 95:
        variant("Fit a fresh battery", battery="full")
    ceiling = min(60.0, dm.max_altitude_m)
    for alt in (req.altitude_m + 10, req.altitude_m + 20):
        if alt <= ceiling and variant(f"Fly higher, at {alt:g} m", altitude=alt):
            break
    for ov in (round(req.overlap - 0.1, 2), round(req.overlap - 0.2, 2)):
        if ov >= 0.05 and variant(f"Lower the overlap to {ov * 100:.0f}%", overlap=ov):
            break
    v = round(best_speed(Model.of(dm)), 1)
    if abs(v - req.speed_ms) >= 0.5:
        variant(f"Fly at {v:g} m/s (least energy per metre)", speed=v)
    if out["sorties"] and len(out["sorties"]) > 1:
        n = len(out["sorties"])
        out["suggestions"].append(f"Split into {n} sorties with {n - 1} battery swap{'s' if n > 2 else ''} "
                                  f"(at waypoints {', '.join(str(s['to_wp']) for s in out['sorties'][:-1])})")
    return out


@router.post("", status_code=201)
def create(req: MissionCreate, user: Principal = Depends(current_user), db: Session = Depends(get_db)):
    _, dm = _drone_model(db, user, req.drone_id)
    p = _plan(req, dm)
    m = Mission(
        name=req.name.strip() or "Untitled mission", drone_id=req.drone_id, status="planned", owner_id=user.id,
        polygon=from_shape(shape(p.polygon), srid=4326), path=from_shape(shape(p.path), srid=4326),
        waypoints=p.waypoints, altitude_m=req.altitude_m, speed_ms=req.speed_ms, overlap=req.overlap,
        hfov_deg=_hfov(req, dm), line_spacing_m=p.line_spacing_m,
        footprint_m=p.footprint_m, n_lines=p.n_lines, distance_m=p.distance_m, est_time_s=p.est_time_s,
        est_battery_pct=p.est_battery_pct, area_m2=p.area_m2,
    )
    db.add(m)
    db.commit()
    db.refresh(m)
    return {**mission_dict(m), "warnings": p.warnings}


@router.get("")
def list_missions(user: Principal = Depends(current_user), db: Session = Depends(get_db)):
    missions = db.scalars(select(Mission).where(mission_scope(user)).order_by(Mission.created_at.desc())).all()
    return [mission_dict(m, summary=mission_summary(db, m), full=False) for m in missions]


@router.get("/{mission_id}")
def read_mission(mission_id: str, user: Principal = Depends(current_user),
                db: Session = Depends(get_db)):
    m = get_mission(db, user, mission_id)
    return mission_dict(m, summary=mission_summary(db, m))


@router.patch("/{mission_id}")
def update_mission(mission_id: str, req: MissionUpdate, user: Principal = Depends(current_user),
                   db: Session = Depends(get_db)):
    m = get_mission(db, user, mission_id)
    if req.name is not None:
        m.name = req.name.strip() or m.name
    db.commit()
    return mission_dict(m)


@router.delete("/{mission_id}", status_code=204)
def delete_mission(mission_id: str, user: Principal = Depends(current_user),
                   db: Session = Depends(get_db)):
    m = get_mission(db, user, mission_id)
    if m.status in ("flying", "paused", "returning"):
        raise HTTPException(409, "mission in progress: return home or abort first")
    if m.drone_id and m.status in ("sent", "ready"):
        drone = db.get(Drone, m.drone_id)
        if drone is not None and drone.mission_id == m.id:
            try:
                mqtt_service.clear_mission(m.drone_id)  # remove the retained mission
            except BrokerUnavailable:
                pass
    db.execute(delete(Detection).where(Detection.mission_id == m.id))
    db.execute(delete(Telemetry).where(Telemetry.mission_id == m.id))
    db.delete(m)
    db.commit()


@router.post("/{mission_id}/send")
def send_mission(mission_id: str, req: SendRequest, user: Principal = Depends(current_user),
                 db: Session = Depends(get_db)):
    """Publish the mission (QoS1, retained) to drones/{drone_id}/mission."""
    m = get_mission(db, user, mission_id)
    if m.status in TERMINAL or m.status in ("flying", "paused", "returning"):
        raise HTTPException(409, f"mission is {m.status}")
    drone = get_drone(db, user, req.drone_id)
    if not drone.enabled:
        raise HTTPException(409, f"drone {drone.id} is disabled")
    dm = db.get(DroneModel, drone.model_id) if drone.model_id else None
    try:
        mqtt_service.send_mission(req.drone_id, mission_payload(m, dm))
    except BrokerUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    m.drone_id = req.drone_id
    m.status = "sent"
    m.sent_at = datetime.now(timezone.utc)
    drone.mission_id = m.id
    db.commit()
    hub.emit({"type": "mission", "data": {"id": str(m.id), "status": m.status, "drone_id": m.drone_id}})
    return mission_dict(m)


@router.get("/{mission_id}/track")
def mission_track(mission_id: str, user: Principal = Depends(current_user), db: Session = Depends(get_db)):
    """Stored (downsampled) flight track: live points and points replayed from offline batches."""
    m = get_mission(db, user, mission_id)
    rows = db.execute(select(Telemetry.ts, Telemetry.lat, Telemetry.lon, Telemetry.alt, Telemetry.mode,
                             Telemetry.source)
                      .where(Telemetry.mission_id == m.id).order_by(Telemetry.ts)).all()
    return {"mission_id": str(m.id),
            "points": [[r.ts.timestamp(), r.lat, r.lon, r.alt, r.mode, r.source] for r in rows]}


@router.get("/{mission_id}/summary")
def get_summary(mission_id: str, user: Principal = Depends(current_user),
                db: Session = Depends(get_db)):
    m = get_mission(db, user, mission_id)
    return mission_summary(db, m)
