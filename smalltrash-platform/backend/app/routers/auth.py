"""Login / refresh / logout / password change.

* access token: JWT, 15 min, returned in the JSON body and kept in browser memory only (never in localStorage)
* refresh token: opaque, httpOnly + SameSite=Strict cookie limited to /api/auth, rotated on every refresh.
  A rotated token presented again (after a short grace for concurrent tabs) revokes the whole session family.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Cookie, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from ..access import Principal, current_user
from ..db import get_db
from ..models import RefreshToken, User
from ..security import (create_access_token, hash_password, needs_rehash, new_refresh_token, password_problem,
                        sha256, verify_password)
from ..serializers import user_dict
from ..state import login_ip_limiter, login_limiter, settings
from ..ws_hub import hub

router = APIRouter(prefix="/api/auth", tags=["auth"])

COOKIE = "st_refresh"
COOKIE_PATH = "/api/auth"
REUSE_GRACE_S = 15


class LoginRequest(BaseModel):
    email: str = Field(..., max_length=254)
    password: str = Field(..., max_length=256)


class PasswordChange(BaseModel):
    current_password: str = Field(..., max_length=256)
    new_password: str = Field(..., max_length=256)


def client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _secure(request: Request) -> bool:
    return settings.cookie_secure or request.headers.get("x-forwarded-proto") == "https" or request.url.scheme == "https"


def issue_session(db: Session, request: Request, response: Response, user: User,
                  family: uuid.UUID | None = None) -> dict:
    raw = new_refresh_token()
    ttl = timedelta(days=settings.refresh_token_ttl_days)
    db.add(RefreshToken(token_hash=sha256(raw), user_id=user.id, family=family or uuid.uuid4(),
                        expires_at=datetime.now(timezone.utc) + ttl))
    response.set_cookie(COOKIE, raw, max_age=int(ttl.total_seconds()), httponly=True, secure=_secure(request),
                        samesite="strict", path=COOKIE_PATH)
    access, expires_in = create_access_token(user.id, user.role)
    return {"access_token": access, "token_type": "bearer", "expires_in": expires_in, "user": user_dict(user)}


def revoke_all(db: Session, user_id: uuid.UUID) -> None:
    db.execute(update(RefreshToken).where(RefreshToken.user_id == user_id, RefreshToken.revoked_at.is_(None))
               .values(revoked_at=datetime.now(timezone.utc)))


@router.post("/login")
def login(req: LoginRequest, request: Request, response: Response, db: Session = Depends(get_db)):
    email = req.email.strip().lower()
    ip = client_ip(request)
    key = f"{email}|{ip}"
    wait = max(login_limiter.retry_after(key), login_ip_limiter.retry_after(ip))
    if wait:
        raise HTTPException(429, f"too many failed logins: try again in {wait} s", headers={"Retry-After": str(wait)})
    user = db.scalar(select(User).where(User.email == email))
    if not verify_password(user.password_hash if user else None, req.password):
        login_limiter.fail(key)
        login_ip_limiter.fail(ip)
        raise HTTPException(401, "wrong e-mail or password")
    if not user.active:
        raise HTTPException(403, "this account is disabled")
    login_limiter.success(key)
    if needs_rehash(user.password_hash):
        user.password_hash = hash_password(req.password)
    user.last_login_at = datetime.now(timezone.utc)
    out = issue_session(db, request, response, user)
    db.commit()
    return out


@router.post("/refresh")
def refresh(request: Request, response: Response, db: Session = Depends(get_db),
            st_refresh: str | None = Cookie(None)):
    if not st_refresh:
        raise HTTPException(401, "no session")
    now = datetime.now(timezone.utc)
    row = db.scalar(select(RefreshToken).where(RefreshToken.token_hash == sha256(st_refresh)).with_for_update())
    if row is None or row.expires_at <= now:
        response.delete_cookie(COOKIE, path=COOKIE_PATH)
        raise HTTPException(401, "session expired")
    if row.revoked_at is not None and (now - row.revoked_at).total_seconds() > REUSE_GRACE_S:
        # a token that was already rotated is being replayed: assume theft, end that session everywhere
        db.execute(update(RefreshToken).where(RefreshToken.family == row.family, RefreshToken.revoked_at.is_(None))
                   .values(revoked_at=now))
        db.commit()
        response.delete_cookie(COOKIE, path=COOKIE_PATH)
        raise HTTPException(401, "session revoked")
    user = db.get(User, row.user_id)
    if user is None or not user.active:
        raise HTTPException(401, "account disabled")
    if row.revoked_at is None:
        row.revoked_at = now
    out = issue_session(db, request, response, user, family=row.family)
    db.commit()
    return out


@router.post("/logout", status_code=204)
def logout(response: Response, db: Session = Depends(get_db), st_refresh: str | None = Cookie(None)):
    if st_refresh:
        row = db.get(RefreshToken, sha256(st_refresh))
        if row is not None:
            db.execute(update(RefreshToken).where(RefreshToken.family == row.family, RefreshToken.revoked_at.is_(None))
                       .values(revoked_at=datetime.now(timezone.utc)))
            db.commit()
    response.delete_cookie(COOKIE, path=COOKIE_PATH)


@router.get("/me")
def me(user: Principal = Depends(current_user), db: Session = Depends(get_db)):
    return user_dict(db.get(User, user.id))


@router.post("/password")
def change_password(req: PasswordChange, request: Request, response: Response,
                    user: Principal = Depends(current_user), db: Session = Depends(get_db)):
    key = f"pw:{user.id}"
    wait = login_limiter.retry_after(key)
    if wait:
        raise HTTPException(429, f"too many attempts: try again in {wait} s", headers={"Retry-After": str(wait)})
    u = db.get(User, user.id)
    if not verify_password(u.password_hash, req.current_password):
        login_limiter.fail(key)
        raise HTTPException(400, "the current password is wrong")
    problem = password_problem(req.new_password)
    if problem:
        raise HTTPException(422, problem)
    login_limiter.success(key)
    u.password_hash = hash_password(req.new_password)
    u.password_changed_at = datetime.now(timezone.utc)
    revoke_all(db, u.id)                                   # every other device has to sign in again
    out = issue_session(db, request, response, u)
    db.commit()
    hub.kick(u.id)                                         # live sockets re-authenticate with the new token
    return out
