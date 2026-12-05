"""Row -> JSON dicts shared by the REST API and the WebSocket events."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from geoalchemy2.shape import to_shape
from shapely.geometry import mapping

from .models import Detection, Drone, DroneModel, Mission, User

IMAGE_URL_TTL_S = 6 * 3600


def _iso(v: datetime | None) -> str | None:
    return v.isoformat() if v else None


def image_url(key: str | None) -> str | None:
    """Presigned GET through the front-end proxy (/s3/...). Only built for responses / live events that the caller
    is allowed to see (see access.py and ws_hub.py), so an image link is never handed to someone else."""
    if not key:
        return None
    from .storage import get_storage

    try:
        return get_storage().presign_get(key, IMAGE_URL_TTL_S)["public_url"]
    except Exception:  # noqa: BLE001 - a broken S3 config must not break the detection list
        return None


def user_dict(u: User) -> dict[str, Any]:
    return {"id": str(u.id), "email": u.email, "name": u.name, "role": u.role, "active": u.active,
            "created_at": _iso(u.created_at), "last_login_at": _iso(u.last_login_at)}


def model_dict(m: DroneModel) -> dict[str, Any]:
    return {
        "id": m.id, "name": m.name, "chemistry": m.chemistry, "cells": m.cells, "capacity_mah": m.capacity_mah,
        "nominal_v": m.nominal_v, "soc_curve": m.soc_curve, "usable_pct": m.usable_pct, "reserve_pct": m.reserve_pct,
        "hover_power_w": m.hover_power_w, "cruise_power": m.cruise_power, "takeoff_climb_wh": m.takeoff_climb_wh,
        "landing_wh": m.landing_wh, "turn_s": m.turn_s, "max_speed_ms": m.max_speed_ms,
        "max_altitude_m": m.max_altitude_m, "camera_hfov_deg": m.camera_hfov_deg, "max_wind_ms": m.max_wind_ms,
        "correction_factor": m.correction_factor, "calibration_reset_at": _iso(m.calibration_reset_at),
        "energy_wh": round(m.capacity_mah / 1000.0 * m.nominal_v, 1),
    }


def model_brief(m: DroneModel | None) -> dict[str, Any] | None:
    if m is None:
        return None
    return {"id": m.id, "name": m.name, "chemistry": m.chemistry, "cells": m.cells, "capacity_mah": m.capacity_mah,
            "nominal_v": m.nominal_v}


def detection_dict(d: Detection | dict) -> dict[str, Any]:
    g = (lambda k: d.get(k)) if isinstance(d, dict) else (lambda k: getattr(d, k))
    mission_id = g("mission_id")
    ts = g("ts")
    received = g("received_at")
    return {
        "id": str(g("id")),
        "seq": g("seq"),
        "drone_id": g("drone_id"),
        "mission_id": str(mission_id) if mission_id else None,
        "ts": ts.isoformat() if isinstance(ts, datetime) else ts,
        "class": g("cls"),
        "confidence": g("confidence"),
        "lat": g("lat"),
        "lon": g("lon"),
        "size_m": g("size_m"),
        "drone": {"lat": g("drone_lat"), "lon": g("drone_lon"), "alt": g("drone_alt"), "heading": g("drone_heading")},
        "image_key": g("image_key"),
        "image_url": image_url(g("image_key")),
        "late": bool(g("late")),
        "received_at": received.isoformat() if isinstance(received, datetime) else received,
    }


def drone_dict(d: Drone, model: DroneModel | None = None, owner: User | None = None,
               admin: bool = False) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    out = {
        "id": d.id,
        "name": d.name,
        "serial_number": d.serial_number,
        "model": model_brief(model),
        "enabled": d.enabled,
        "claimed_at": _iso(d.claimed_at),
        "state": d.state,
        "online": d.online,
        "mission_id": str(d.mission_id) if d.mission_id else None,
        "last_seen": _iso(d.last_seen),
        "last_seen_s_ago": round((now - d.last_seen).total_seconds(), 1) if d.last_seen else None,
        "lat": d.lat, "lon": d.lon, "alt": d.alt, "heading": d.heading, "speed": d.speed,
        "battery": d.battery, "progress": d.progress, "mode": d.mode,
        "battery_v": d.battery_v, "gps_fix": d.gps_fix, "sats": d.sats, "hdop": d.hdop, "mock": d.mock,
        "instruction": d.instruction,
    }
    if admin:
        out.update({
            "owner": {"id": str(owner.id), "email": owner.email, "name": owner.name} if owner else None,
            "managed": d.managed, "has_claim_code": d.claim_code_hash is not None, "created_at": _iso(d.created_at),
        })
    return out


def drone_list(db, drones: list[Drone], admin: bool) -> list[dict[str, Any]]:
    """drone_dict for many drones with one query for their models (and owners for admins)."""
    from sqlalchemy import select

    model_ids = {d.model_id for d in drones if d.model_id is not None}
    models = {m.id: m for m in db.scalars(select(DroneModel).where(DroneModel.id.in_(model_ids)))} if model_ids else {}
    owners: dict = {}
    if admin:
        owner_ids = {d.owner_id for d in drones if d.owner_id is not None}
        if owner_ids:
            owners = {u.id: u for u in db.scalars(select(User).where(User.id.in_(owner_ids)))}
    return [drone_dict(d, models.get(d.model_id), owners.get(d.owner_id), admin) for d in drones]


def mission_dict(m: Mission, summary: dict | None = None, full: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": str(m.id),
        "name": m.name,
        "drone_id": m.drone_id,
        "owner_id": str(m.owner_id) if m.owner_id else None,
        "status": m.status,
        "altitude_m": m.altitude_m,
        "speed_ms": m.speed_ms,
        "overlap": m.overlap,
        "hfov_deg": m.hfov_deg,
        "line_spacing_m": m.line_spacing_m,
        "footprint_m": m.footprint_m,
        "n_lines": m.n_lines,
        "distance_m": m.distance_m,
        "est_time_s": m.est_time_s,
        "est_battery_pct": m.est_battery_pct,
        "area_m2": m.area_m2,
        "duplicates_ignored": m.duplicates_ignored,
        "created_at": _iso(m.created_at),
        "sent_at": _iso(m.sent_at),
        "started_at": _iso(m.started_at),
        "finished_at": _iso(m.finished_at),
        "scheduled_at": _iso(m.scheduled_at),
        "repeat": m.repeat or "none",
        "repeat_until": _iso(m.repeat_until),
        "status_reason": m.status_reason,
        "polygon": mapping(to_shape(m.polygon)),
    }
    if full:
        out["path"] = mapping(to_shape(m.path)) if m.path is not None else None
        out["waypoints"] = m.waypoints
    if summary is not None:
        out["summary"] = summary
    return out
