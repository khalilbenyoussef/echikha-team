"""Request bodies (responses are plain dicts built in serializers.py)."""
from __future__ import annotations

from datetime import datetime

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class PlanRequest(BaseModel):
    polygon: dict = Field(..., description="GeoJSON Polygon geometry, WGS84 [lon, lat]")
    altitude_m: float = Field(30.0, ge=10, le=60)
    speed_ms: float = Field(8.0, ge=1, le=15)
    overlap: float = Field(0.3, ge=0.0, le=0.9, description="side overlap between adjacent camera swaths")
    hfov_deg: float | None = Field(None, gt=1, lt=170, description="camera HFOV (default: the drone model's)")
    drone_id: str | None = None


class MissionCreate(PlanRequest):
    name: str = Field("Untitled mission", max_length=200)


class FeasibilityRequest(PlanRequest):
    drone_id: str
    battery: Literal["current", "full"] = Field("current", description="current charge (live voltage) or a fresh pack")


class MissionUpdate(BaseModel):
    name: str | None = Field(None, max_length=200)


class SendRequest(BaseModel):
    drone_id: str = "drone-01"


class ScheduleRequest(BaseModel):
    drone_id: str
    scheduled_at: datetime = Field(description="ISO 8601; without a time zone it is read as UTC")
    repeat: Literal["none", "daily", "weekly"] = "none"
    repeat_until: datetime | None = None


class CommandRequest(BaseModel):
    cmd: Literal["start", "pause", "resume", "return_home", "abort"]
    mission_id: str | None = None


class NetworkLossRequest(BaseModel):
    seconds: int = Field(30, ge=3, le=600)


class UploadRequest(BaseModel):
    key: str = Field(..., max_length=300, description="object key, must start with '<drone_id>/'")
    content_type: str = "image/jpeg"


# ------------------------------------------------------------------ accounts / fleet
class UserCreate(BaseModel):
    email: str = Field(..., max_length=254, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    name: str = Field("", max_length=120)
    role: Literal["admin", "customer"] = "customer"
    password: str | None = Field(None, max_length=256, description="empty: a temporary password is generated")


class UserUpdate(BaseModel):
    name: str | None = Field(None, max_length=120)
    role: Literal["admin", "customer"] | None = None
    active: bool | None = None


def _points(v: list, what: str, x_name: str) -> list[list[float]]:
    try:
        pts = [[float(a), float(b)] for a, b in v]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what}: a list of [{x_name}, value] pairs") from exc
    if len(pts) < 2:
        raise ValueError(f"{what}: at least 2 points")
    if any(b[0] <= a[0] for a, b in zip(pts, pts[1:])):
        raise ValueError(f"{what}: {x_name} must increase strictly")
    return pts


def _check_soc(v):
    if v is None:
        return v
    pts = _points(v, "soc_curve", "volts")
    if any(not 0 <= p <= 100 for _, p in pts) or any(b[1] < a[1] for a, b in zip(pts, pts[1:])):
        raise ValueError("soc_curve: percent must stay within 0..100 and never decrease")
    return pts


def _check_cruise(v):
    if v is None:
        return v
    pts = _points(v, "cruise_power", "speed")
    if any(p <= 0 for _, p in pts) or pts[0][0] < 0:
        raise ValueError("cruise_power: speeds >= 0 and watts > 0")
    return pts


class DroneModelIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    chemistry: Literal["LiPo", "LiHV", "Li-ion"] = "LiPo"
    cells: int = Field(..., ge=1, le=14)
    capacity_mah: int = Field(..., ge=100, le=100000)
    nominal_v: float | None = Field(None, gt=0, le=60, description="default: cells x 3.7 V (3.6 V Li-ion, 3.8 V LiHV)")
    soc_curve: list[list[float]] | None = Field(None, description="per cell [[volts, percent], ...]; default LiPo")
    usable_pct: float = Field(90.0, gt=0, le=100)
    reserve_pct: float = Field(20.0, ge=0, lt=100)
    hover_power_w: float = Field(..., gt=0, le=20000)
    cruise_power: list[list[float]] = Field(..., description="[[speed m/s, watts], ...]")
    takeoff_climb_wh: float = Field(0.0, ge=0, le=1000)
    landing_wh: float = Field(0.0, ge=0, le=1000)
    turn_s: float = Field(4.0, ge=0, le=60)
    max_speed_ms: float = Field(..., gt=0, le=60)
    max_altitude_m: float = Field(..., gt=0, le=500)
    camera_hfov_deg: float = Field(..., gt=1, lt=170)
    max_wind_ms: float | None = Field(None, ge=0, le=60)

    _v_soc = field_validator("soc_curve")(classmethod(lambda cls, v: _check_soc(v)))
    _v_cruise = field_validator("cruise_power")(classmethod(lambda cls, v: _check_cruise(v)))


class DroneModelUpdate(DroneModelIn):
    name: str | None = Field(None, min_length=1, max_length=100)
    cells: int | None = Field(None, ge=1, le=14)
    capacity_mah: int | None = Field(None, ge=100, le=100000)
    usable_pct: float | None = Field(None, gt=0, le=100)
    reserve_pct: float | None = Field(None, ge=0, lt=100)
    hover_power_w: float | None = Field(None, gt=0, le=20000)
    cruise_power: list[list[float]] | None = None
    takeoff_climb_wh: float | None = Field(None, ge=0, le=1000)
    landing_wh: float | None = Field(None, ge=0, le=1000)
    turn_s: float | None = Field(None, ge=0, le=60)
    max_speed_ms: float | None = Field(None, gt=0, le=60)
    max_altitude_m: float | None = Field(None, gt=0, le=500)
    camera_hfov_deg: float | None = Field(None, gt=1, lt=170)
    chemistry: Literal["LiPo", "LiHV", "Li-ion"] | None = None


DRONE_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]{1,62}$"


class DroneCreate(BaseModel):
    serial_number: str = Field(..., min_length=3, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    model_id: int
    drone_id: str | None = Field(None, pattern=DRONE_ID_PATTERN,
                                 description="MQTT username / topic id; default: the serial number in lower case")
    name: str | None = Field(None, max_length=100)
    owner_id: str | None = None


class DroneAdminUpdate(BaseModel):
    owner_id: str | None = Field(None, description="null releases the drone; omit to keep the owner")
    model_id: int | None = None
    name: str | None = Field(None, max_length=100)
    enabled: bool | None = None


class DroneRename(BaseModel):
    name: str | None = Field(None, max_length=100)


class ClaimRequest(BaseModel):
    serial_number: str = Field(..., min_length=1, max_length=64)
    claim_code: str = Field(..., min_length=4, max_length=32)
