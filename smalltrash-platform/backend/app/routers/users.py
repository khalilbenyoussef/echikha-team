"""Admin: user accounts."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..access import Principal, require_admin
from ..db import get_db
from ..models import Drone, Mission, User
from ..routers.auth import revoke_all
from ..schemas import UserCreate, UserUpdate
from ..security import hash_password, new_temp_password, password_problem
from ..serializers import user_dict
from ..ws_hub import hub

router = APIRouter(prefix="/api/admin/users", tags=["admin"])


def _user(db: Session, user_id: str) -> User:
    try:
        u = db.get(User, uuid.UUID(user_id))
    except ValueError:
        u = None
    if u is None:
        raise HTTPException(404, "user not found")
    return u


@router.get("")
def list_users(_: Principal = Depends(require_admin), db: Session = Depends(get_db)):
    drones = dict(db.execute(select(Drone.owner_id, func.count()).where(Drone.owner_id.is_not(None))
                             .group_by(Drone.owner_id)).all())
    missions = dict(db.execute(select(Mission.owner_id, func.count()).where(Mission.owner_id.is_not(None))
                               .group_by(Mission.owner_id)).all())
    return [{**user_dict(u), "drones": drones.get(u.id, 0), "missions": missions.get(u.id, 0)}
            for u in db.scalars(select(User).order_by(User.role, User.email))]


@router.post("", status_code=201)
def create_user(req: UserCreate, _: Principal = Depends(require_admin), db: Session = Depends(get_db)):
    email = req.email.strip().lower()
    if db.scalar(select(User.id).where(User.email == email)):
        raise HTTPException(409, "a user with this e-mail already exists")
    temp = None
    password = req.password
    if not password:
        password = temp = new_temp_password()
    elif problem := password_problem(password):
        raise HTTPException(422, problem)
    u = User(email=email, name=req.name.strip() or email.split("@")[0], role=req.role, active=True,
             password_hash=hash_password(password))
    db.add(u)
    db.commit()
    return {**user_dict(u), "temporary_password": temp}


@router.patch("/{user_id}")
def update_user(user_id: str, req: UserUpdate, me: Principal = Depends(require_admin), db: Session = Depends(get_db)):
    u = _user(db, user_id)
    if u.id == me.id and (req.active is False or req.role == "customer"):
        raise HTTPException(409, "you cannot disable or demote your own account")
    if req.name is not None:
        u.name = req.name.strip() or u.name
    if req.role is not None:
        u.role = req.role
    if req.active is not None:
        u.active = req.active
        if not req.active:
            revoke_all(db, u.id)
    db.commit()
    if req.active is False or req.role is not None:
        hub.kick(u.id)         # live sockets reconnect with the new rights (or not at all)
    return user_dict(u)


@router.post("/{user_id}/reset-password")
def reset_password(user_id: str, _: Principal = Depends(require_admin), db: Session = Depends(get_db)):
    """New temporary password (shown once). Every session of that user ends."""
    u = _user(db, user_id)
    temp = new_temp_password()
    u.password_hash = hash_password(temp)
    u.password_changed_at = datetime.now(timezone.utc)
    revoke_all(db, u.id)
    db.commit()
    hub.kick(u.id)
    return {**user_dict(u), "temporary_password": temp}
