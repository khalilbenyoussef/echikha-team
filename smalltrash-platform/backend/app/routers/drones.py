from __future__ import annotations

import hmac
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..access import Principal, current_user, drone_scope, get_drone, require_admin
from ..db import get_db
from ..dynsec import DynSecError
from ..ingest import ACTIVE
from ..models import Drone, DroneModel, Mission, User
from ..mqtt_service import BrokerUnavailable
from ..schemas import (ClaimRequest, CommandRequest, DroneAdminUpdate, DroneCreate, DroneRename, NetworkLossRequest,
                       UploadRequest)
from ..security import hash_password, new_claim_code, new_drone_secret, normalise_claim_code, sha256, verify_password
from ..serializers import drone_list
from ..state import claim_limiter, dynsec, ingestor, mqtt_service, settings
from ..storage import get_storage
from ..ws_hub import hub
from .auth import client_ip

router = APIRouter(tags=["drones"])


def _one(db: Session, d: Drone, admin: bool) -> dict:
    return drone_list(db, [d], admin)[0]


def _active_mission(db: Session, d: Drone) -> Mission | None:
    """The drone's current mission, if it is still pending or under way. (Older 'sent' missions it replaced are not:
    the broker only keeps the latest retained mission per drone.)"""
    m = db.get(Mission, d.mission_id) if d.mission_id else None
    return m if m is not None and m.status in ACTIVE else None


def _set_owner(d: Drone, owner_id: uuid.UUID | None) -> None:
    d.owner_id = owner_id
    d.claimed_at = datetime.now(timezone.utc) if owner_id else None
    d.mission_id = None            # the new owner must not inherit a link to the previous owner's mission
    hub.audience.invalidate()


# ------------------------------------------------------------------ customer + admin
@router.get("/api/drones")
def list_drones(user: Principal = Depends(current_user), db: Session = Depends(get_db)):
    drones = list(db.scalars(select(Drone).where(drone_scope(user)).order_by(Drone.id)))
    return drone_list(db, drones, user.is_admin)


@router.get("/api/drones/{drone_id}")
def get_one(drone_id: str, user: Principal = Depends(current_user), db: Session = Depends(get_db)):
    return _one(db, get_drone(db, user, drone_id), user.is_admin)


@router.post("/api/drones/claim")
def claim(req: ClaimRequest, request: Request, user: Principal = Depends(current_user), db: Session = Depends(get_db)):
    """"Add drone": serial number + claim code (single use). Every failure gives the same answer."""
    keys = (f"claim:{user.id}", f"claimip:{client_ip(request)}")
    wait = claim_limiter.retry_after(*keys)
    if wait:
        raise HTTPException(429, f"too many attempts: try again in {wait} s", headers={"Retry-After": str(wait)})
    d = db.scalar(select(Drone).where(Drone.serial_number == req.serial_number.strip()).with_for_update())
    ok = (d is not None and d.enabled and d.owner_id is None and d.claim_code_hash is not None
          and verify_password(d.claim_code_hash, normalise_claim_code(req.claim_code)))
    if not ok:
        claim_limiter.fail(*keys)
        raise HTTPException(404, "serial number or claim code not recognised (or the drone already has an owner)")
    claim_limiter.success(*keys)
    _set_owner(d, user.id)
    d.claim_code_hash = None
    db.commit()
    return _one(db, d, user.is_admin)


@router.patch("/api/drones/{drone_id}")
def rename(drone_id: str, req: DroneRename, user: Principal = Depends(current_user), db: Session = Depends(get_db)):
    d = get_drone(db, user, drone_id)
    d.name = (req.name or "").strip() or None
    db.commit()
    return _one(db, d, user.is_admin)


@router.delete("/api/drones/{drone_id}", status_code=204)
def release(drone_id: str, user: Principal = Depends(current_user), db: Session = Depends(get_db)):
    """"Delete drone" = release it from the fleet. Its missions and detections stay in the history."""
    d = get_drone(db, user, drone_id)
    if d.owner_id is None:
        raise HTTPException(409, "this drone has no owner")
    if m := _active_mission(db, d):
        raise HTTPException(409, f"mission '{m.name}' is {m.status}: finish or abort it first")
    _set_owner(d, None)
    db.commit()


def _send_cmd(drone_id: str, payload: dict, mission_id: str | None) -> dict:
    cmd_id = str(uuid.uuid4())
    payload = {**payload, "mission_id": mission_id, "cmd_id": cmd_id}
    ingestor.pending_cmds[cmd_id] = {"cmd": payload["cmd"], "mission_id": mission_id, "drone_id": drone_id}
    try:
        mqtt_service.send_cmd(drone_id, payload)
    except BrokerUnavailable as exc:
        ingestor.pending_cmds.pop(cmd_id, None)
        raise HTTPException(503, str(exc)) from exc
    return {"cmd_id": cmd_id, "sent": payload}


@router.post("/api/drones/{drone_id}/cmd")
def command(drone_id: str, req: CommandRequest, user: Principal = Depends(current_user), db: Session = Depends(get_db)):
    """start | pause | resume | return_home | abort -> drones/{id}/cmd (QoS1). The drone answers on .../ack."""
    d = get_drone(db, user, drone_id)
    mission_id = req.mission_id or (str(d.mission_id) if d.mission_id else None)
    return _send_cmd(drone_id, {"cmd": req.cmd}, mission_id)


@router.post("/api/drones/{drone_id}/simulate/network-loss")
def simulate_network_loss(drone_id: str, req: NetworkLossRequest, user: Principal = Depends(current_user),
                          db: Session = Depends(get_db)):
    """Demo kill switch: the simulator drops its MQTT link (no DISCONNECT, so the broker fires the Last Will)
    and refuses to reconnect for `seconds`. A real agent refuses it unless DEMO_KILL_SWITCH=true."""
    d = get_drone(db, user, drone_id)
    return _send_cmd(drone_id, {"cmd": "sim_network_loss", "seconds": req.seconds},
                     str(d.mission_id) if d.mission_id else None)


@router.post("/api/drones/{drone_id}/uploads")
def presign_upload(drone_id: str, req: UploadRequest, authorization: str = Header(""), db: Session = Depends(get_db)):
    """Presigned PUT URL for a detection image. Auth: `Authorization: Bearer <DRONE_TOKEN>`."""
    token = authorization.removeprefix("Bearer ").strip()
    d = db.get(Drone, drone_id)
    expected = settings.token_map().get(drone_id)
    ok = bool(token) and ((expected is not None and hmac.compare_digest(token, expected))
                          or (d is not None and d.enabled and d.api_token_hash is not None
                              and hmac.compare_digest(sha256(token), d.api_token_hash)))
    if not ok:
        raise HTTPException(401, "bad drone token")
    if not req.key.startswith(f"{drone_id}/") or ".." in req.key or req.key.endswith("/"):
        raise HTTPException(400, f"key must look like {drone_id}/<mission>/<file>.jpg")
    return get_storage().presign_put(req.key)


# ------------------------------------------------------------------ admin
def _credentials(drone_id: str, mqtt_password: str, token: str) -> dict:
    return {"drone_id": drone_id, "mqtt_username": drone_id, "mqtt_password": mqtt_password, "drone_token": token,
            "env": f"DRONE_ID={drone_id}\nMQTT_PASSWORD={mqtt_password}\nDRONE_TOKEN={token}\n"}


def _owner_uuid(db: Session, owner_id: str | None) -> uuid.UUID | None:
    if not owner_id:
        return None
    try:
        u = db.get(User, uuid.UUID(owner_id))
    except ValueError:
        u = None
    if u is None:
        raise HTTPException(404, "owner not found")
    return u.id


@router.post("/api/admin/drones", status_code=201)
def create_drone(req: DroneCreate, admin: Principal = Depends(require_admin), db: Session = Depends(get_db)):
    """New drone: broker account (live, no restart), HTTP upload token and claim code, all shown ONCE."""
    serial = req.serial_number.strip()
    drone_id = req.drone_id or serial.lower().replace(".", "-")
    if db.get(Drone, drone_id) or db.scalar(select(Drone.id).where(Drone.serial_number == serial)):
        raise HTTPException(409, "a drone with this id or serial number already exists")
    if db.get(DroneModel, req.model_id) is None:
        raise HTTPException(404, "drone model not found")
    owner = _owner_uuid(db, req.owner_id)
    mqtt_password, token, code = new_drone_secret(), new_drone_secret(), new_claim_code()
    if not settings.mqtt_dynsec:
        raise HTTPException(409, "MQTT_DYNSEC=false: add the drone to MQTT_DRONES in .env instead")
    try:
        dynsec.ensure_drone(drone_id, mqtt_password, textname=serial)
    except BrokerUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except DynSecError as exc:
        raise HTTPException(502, f"broker refused: {exc}") from exc
    d = Drone(id=drone_id, serial_number=serial, name=(req.name or "").strip() or None, model_id=req.model_id,
              state="offline", online=False, managed=True, enabled=True, api_token_hash=sha256(token),
              claim_code_hash=None if owner else hash_password(code), owner_id=owner,
              claimed_at=datetime.now(timezone.utc) if owner else None)
    db.add(d)
    db.commit()
    hub.audience.invalidate()
    return {"drone": _one(db, d, True), "credentials": _credentials(drone_id, mqtt_password, token),
            "claim_code": None if owner else code}


@router.patch("/api/admin/drones/{drone_id}")
def admin_update(drone_id: str, req: DroneAdminUpdate, admin: Principal = Depends(require_admin),
                 db: Session = Depends(get_db)):
    d = get_drone(db, admin, drone_id)
    fields = req.model_fields_set
    if "owner_id" in fields:
        owner = _owner_uuid(db, req.owner_id)
        if owner != d.owner_id:
            if m := _active_mission(db, d):
                raise HTTPException(409, f"mission '{m.name}' is {m.status}: finish or abort it first")
            _set_owner(d, owner)
            if owner:
                d.claim_code_hash = None
    if "model_id" in fields and req.model_id is not None:
        if db.get(DroneModel, req.model_id) is None:
            raise HTTPException(404, "drone model not found")
        d.model_id = req.model_id
    if "name" in fields:
        d.name = (req.name or "").strip() or None
    if "enabled" in fields and req.enabled is not None and req.enabled != d.enabled:
        if d.managed:
            try:
                dynsec.set_enabled(d.id, req.enabled)
            except (BrokerUnavailable, DynSecError) as exc:
                raise HTTPException(503, str(exc)) from exc
        d.enabled = req.enabled
    db.commit()
    return _one(db, d, True)


@router.post("/api/admin/drones/{drone_id}/claim-code")
def new_code(drone_id: str, admin: Principal = Depends(require_admin), db: Session = Depends(get_db)):
    """A new single-use claim code (shown once; any previous code stops working)."""
    d = get_drone(db, admin, drone_id)
    if d.owner_id is not None:
        raise HTTPException(409, "the drone has an owner: release it first")
    if not d.serial_number:
        raise HTTPException(409, "the drone has no serial number")
    code = new_claim_code()
    d.claim_code_hash = hash_password(code)
    db.commit()
    return {"drone_id": d.id, "serial_number": d.serial_number, "claim_code": code}


@router.post("/api/admin/drones/{drone_id}/credentials")
def rotate_credentials(drone_id: str, admin: Principal = Depends(require_admin), db: Session = Depends(get_db)):
    """New MQTT password + HTTP token (shown once). The connected drone is disconnected."""
    d = get_drone(db, admin, drone_id)
    if not d.managed:
        raise HTTPException(409, "this drone's credentials come from .env (MQTT_DRONES / DRONE_TOKENS)")
    mqtt_password, token = new_drone_secret(), new_drone_secret()
    try:
        dynsec.ensure_drone(d.id, mqtt_password, textname=d.serial_number or d.id)
        dynsec.set_password(d.id, mqtt_password)
    except (BrokerUnavailable, DynSecError) as exc:
        raise HTTPException(503, str(exc)) from exc
    d.api_token_hash = sha256(token)
    db.commit()
    return {"credentials": _credentials(d.id, mqtt_password, token)}
