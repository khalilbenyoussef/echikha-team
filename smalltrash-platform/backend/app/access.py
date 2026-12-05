"""Who is calling, and what they may see.

Rule: an admin sees everything. A customer sees the drones they own, the missions they created (history stays
theirs after they release a drone) and the detections / telemetry / images of those missions. Anything else
answers 404, exactly as if it did not exist; admin-only routes answer 403.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select, true
from sqlalchemy.orm import Session

from .db import get_db
from .models import Detection, Drone, Mission, User
from .security import decode_access_token

bearer = HTTPBearer(auto_error=False, description="access token from POST /api/auth/login")


@dataclass(frozen=True)
class Principal:
    id: uuid.UUID
    role: str
    email: str
    name: str

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


def principal_from_token(db: Session, token: str) -> Principal | None:
    claims = decode_access_token(token)
    if not claims:
        return None
    try:
        user = db.get(User, uuid.UUID(claims["sub"]))
    except ValueError:
        return None
    if user is None or not user.active:
        return None
    # tokens issued before a password change (or reset) are void
    if user.password_changed_at is not None and int(claims.get("iat", 0)) < int(user.password_changed_at.timestamp()):
        return None
    return Principal(user.id, user.role, user.email, user.name)


def current_user(cred: HTTPAuthorizationCredentials | None = Depends(bearer), db: Session = Depends(get_db)) -> Principal:
    p = principal_from_token(db, cred.credentials) if cred else None
    if p is None:
        raise HTTPException(401, "not authenticated", headers={"WWW-Authenticate": "Bearer"})
    return p


def require_admin(user: Principal = Depends(current_user)) -> Principal:
    if not user.is_admin:
        raise HTTPException(403, "administrators only")
    return user


# ------------------------------------------------------------------ scopes (SQL conditions)
def mission_scope(user: Principal):
    return true() if user.is_admin else Mission.owner_id == user.id


def drone_scope(user: Principal):
    return true() if user.is_admin else Drone.owner_id == user.id


def detection_scope(user: Principal):
    if user.is_admin:
        return true()
    return Detection.mission_id.in_(select(Mission.id).where(Mission.owner_id == user.id))


# ------------------------------------------------------------------ single objects
def get_mission(db: Session, user: Principal, mission_id: str) -> Mission:
    try:
        m = db.get(Mission, uuid.UUID(mission_id))
    except ValueError:
        m = None
    if m is None or not (user.is_admin or m.owner_id == user.id):
        raise HTTPException(404, "mission not found")
    return m


def get_drone(db: Session, user: Principal, drone_id: str) -> Drone:
    d = db.get(Drone, drone_id)
    if d is None or not (user.is_admin or d.owner_id == user.id):
        raise HTTPException(404, f"unknown drone {drone_id}")
    return d


def can_see_detection(db: Session, user: Principal, d: Detection) -> bool:
    if user.is_admin:
        return True
    if d.mission_id is None:
        return False
    owner = db.scalar(select(Mission.owner_id).where(Mission.id == d.mission_id))
    return owner == user.id
