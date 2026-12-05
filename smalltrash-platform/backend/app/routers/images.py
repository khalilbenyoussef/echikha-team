from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import RedirectResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..access import Principal, can_see_detection, current_user
from ..db import get_db
from ..models import Detection
from ..storage import get_storage

router = APIRouter(prefix="/api/images", tags=["images"])


def _check(db: Session, user: Principal, key: str) -> str:
    """Only the owner of the detection's mission (or an admin) gets a URL for an image."""
    if not key or ".." in key or key.startswith("/"):
        raise HTTPException(400, "bad key")
    d = db.scalar(select(Detection).where(Detection.image_key == key).limit(1))
    if d is None or not can_see_detection(db, user, d):
        raise HTTPException(404, "image not found")
    return key


@router.get("/presign")
def presign_download(key: str = Query(...), expires_s: int = Query(3600, ge=60, le=7 * 86400),
                     user: Principal = Depends(current_user), db: Session = Depends(get_db)):
    """Presigned GET URL. `public_url` goes through the front-end proxy (/s3/...), `url` is MinIO-internal."""
    return get_storage().presign_get(_check(db, user, key), expires_s)


@router.get("/{key:path}")
def image(key: str, user: Principal = Depends(current_user), db: Session = Depends(get_db)):
    """307 redirect to a fresh presigned URL (API clients; the UI uses the presigned `image_url` directly)."""
    return RedirectResponse(get_storage().presign_get(_check(db, user, key))["public_url"], status_code=307)
