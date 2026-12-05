"""PostGIS tables."""
import uuid
from datetime import datetime

from geoalchemy2 import Geometry
from sqlalchemy import BigInteger, Boolean, DateTime, Float, ForeignKey, Index, Integer, String, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base


class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(String(254), unique=True)      # stored lower-case
    name: Mapped[str] = mapped_column(String(120), default="")
    password_hash: Mapped[str] = mapped_column(String(255))           # argon2id
    role: Mapped[str] = mapped_column(String(16), default="customer")  # admin | customer
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    password_changed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class RefreshToken(Base):
    """Opaque refresh tokens (only their SHA-256 is stored). Rotated on every use; a revoked token presented again
    revokes its whole family (token theft detection)."""
    __tablename__ = "refresh_tokens"

    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"),
                                               index=True)
    family: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class DroneModel(Base):
    """A drone type and its energy model (used by the feasibility check, the scheduler and the simulator)."""
    __tablename__ = "drone_models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    chemistry: Mapped[str] = mapped_column(String(16), default="LiPo")
    cells: Mapped[int] = mapped_column(Integer)                        # in series (S)
    capacity_mah: Mapped[int] = mapped_column(Integer)
    nominal_v: Mapped[float] = mapped_column(Float)                    # pack nominal voltage
    soc_curve: Mapped[list] = mapped_column(JSONB)                     # per cell: [[volts, percent], ...]
    usable_pct: Mapped[float] = mapped_column(Float, default=90.0)     # usable share of the rated capacity
    reserve_pct: Mapped[float] = mapped_column(Float, default=20.0)    # mandatory reserve at landing (% of capacity)
    hover_power_w: Mapped[float] = mapped_column(Float)
    cruise_power: Mapped[list] = mapped_column(JSONB)                  # [[speed m/s, watts], ...] (interpolated)
    takeoff_climb_wh: Mapped[float] = mapped_column(Float, default=0.0)
    landing_wh: Mapped[float] = mapped_column(Float, default=0.0)
    turn_s: Mapped[float] = mapped_column(Float, default=4.0)          # time lost per line turn (at hover power)
    max_speed_ms: Mapped[float] = mapped_column(Float)
    max_altitude_m: Mapped[float] = mapped_column(Float)
    camera_hfov_deg: Mapped[float] = mapped_column(Float)
    max_wind_ms: Mapped[float | None] = mapped_column(Float, nullable=True)   # information only
    correction_factor: Mapped[float] = mapped_column(Float, default=1.0)       # learned: measured / predicted energy
    calibration_reset_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Drone(Base):
    __tablename__ = "drones"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    state: Mapped[str] = mapped_column(String(16), default="offline")  # online|offline|flying|done
    online: Mapped[bool] = mapped_column(Boolean, default=False)
    mission_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    last_seen: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_status_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    lon: Mapped[float | None] = mapped_column(Float, nullable=True)
    alt: Mapped[float | None] = mapped_column(Float, nullable=True)
    heading: Mapped[float | None] = mapped_column(Float, nullable=True)
    speed: Mapped[float | None] = mapped_column(Float, nullable=True)
    battery: Mapped[float | None] = mapped_column(Float, nullable=True)
    progress: Mapped[float | None] = mapped_column(Float, nullable=True)
    mode: Mapped[str | None] = mapped_column(String(16), nullable=True)
    # optional telemetry (rig prototype / any drone that reports them)
    battery_v: Mapped[float | None] = mapped_column(Float, nullable=True)
    gps_fix: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sats: Mapped[int | None] = mapped_column(Integer, nullable=True)
    hdop: Mapped[float | None] = mapped_column(Float, nullable=True)
    mock: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    instruction: Mapped[str | None] = mapped_column(String(300), nullable=True)
    # fleet management
    serial_number: Mapped[str | None] = mapped_column(String(64), unique=True, nullable=True)
    name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    model_id: Mapped[int | None] = mapped_column(Integer, ForeignKey("drone_models.id", ondelete="RESTRICT"),
                                                 nullable=True)
    owner_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"),
                                                       nullable=True, index=True)
    claim_code_hash: Mapped[str | None] = mapped_column(String(255), nullable=True)   # argon2, single use
    claimed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    api_token_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)     # SHA-256 of the HTTP token
    managed: Mapped[bool] = mapped_column(Boolean, default=False)   # MQTT account in the broker's dynamic security
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), server_default=func.now(),
                                                        nullable=True)


class Mission(Base):
    __tablename__ = "missions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(200))
    drone_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    owner_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"),
                                                       nullable=True, index=True)
    # planned -> sent -> ready (drone acked) -> flying <-> paused -> returning -> done|incomplete|aborted
    # scheduled -> (at scheduled_at) sent -> ... | missed (status_reason) ; scheduled -> cancelled
    status: Mapped[str] = mapped_column(String(16), default="planned", index=True)
    scheduled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, index=True)
    repeat: Mapped[str] = mapped_column(String(8), default="none", server_default="none")   # none | daily | weekly
    repeat_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status_reason: Mapped[str | None] = mapped_column(String(300), nullable=True)
    autostart: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")  # start after the ack
    polygon = mapped_column(Geometry("POLYGON", srid=4326), nullable=False)
    path = mapped_column(Geometry("LINESTRING", srid=4326), nullable=True)
    waypoints: Mapped[list] = mapped_column(JSONB, default=list)
    altitude_m: Mapped[float] = mapped_column(Float)
    speed_ms: Mapped[float] = mapped_column(Float)
    overlap: Mapped[float] = mapped_column(Float)
    hfov_deg: Mapped[float] = mapped_column(Float)
    line_spacing_m: Mapped[float] = mapped_column(Float)
    footprint_m: Mapped[float] = mapped_column(Float)
    n_lines: Mapped[int] = mapped_column(Integer)
    distance_m: Mapped[float] = mapped_column(Float)
    est_time_s: Mapped[float] = mapped_column(Float)
    est_battery_pct: Mapped[float] = mapped_column(Float)
    area_m2: Mapped[float] = mapped_column(Float)
    duplicates_ignored: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Detection(Base):
    __tablename__ = "detections"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)  # generated by the drone
    seq: Mapped[int] = mapped_column(BigInteger)
    drone_id: Mapped[str] = mapped_column(String(64), index=True)
    mission_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True, index=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    cls: Mapped[str] = mapped_column(String(32), index=True)
    confidence: Mapped[float] = mapped_column(Float)
    geom = mapped_column(Geometry("POINT", srid=4326), nullable=False)
    lat: Mapped[float] = mapped_column(Float)
    lon: Mapped[float] = mapped_column(Float)
    size_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    drone_lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    drone_lon: Mapped[float | None] = mapped_column(Float, nullable=True)
    drone_alt: Mapped[float | None] = mapped_column(Float, nullable=True)
    drone_heading: Mapped[float | None] = mapped_column(Float, nullable=True)
    image_key: Mapped[str | None] = mapped_column(String(300), nullable=True)
    late: Mapped[bool] = mapped_column(Boolean, default=False)
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Telemetry(Base):
    __tablename__ = "telemetry"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    drone_id: Mapped[str] = mapped_column(String(64))
    mission_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    geom = mapped_column(Geometry("POINT", srid=4326), nullable=False)
    lat: Mapped[float] = mapped_column(Float)
    lon: Mapped[float] = mapped_column(Float)
    alt: Mapped[float | None] = mapped_column(Float, nullable=True)
    heading: Mapped[float | None] = mapped_column(Float, nullable=True)
    speed: Mapped[float | None] = mapped_column(Float, nullable=True)
    battery: Mapped[float | None] = mapped_column(Float, nullable=True)
    progress: Mapped[float | None] = mapped_column(Float, nullable=True)
    mode: Mapped[str | None] = mapped_column(String(16), nullable=True)
    battery_v: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String(8), default="live")  # live | track (replayed offline batch)

    __table_args__ = (
        Index("ix_telemetry_drone_ts", "drone_id", "ts"),
        Index("ix_telemetry_mission_ts", "mission_id", "ts"),
    )


class Notification(Base):
    __tablename__ = "notifications"
    __table_args__ = (Index("ix_notifications_user_created", "user_id", "created_at"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"))
    kind: Mapped[str] = mapped_column(String(16))              # missed | started | info
    title: Mapped[str] = mapped_column(String(200))
    body: Mapped[str] = mapped_column(String(500), default="")
    mission_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True),
                                                         ForeignKey("missions.id", ondelete="SET NULL"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    read_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class EnergyCalibration(Base):
    """One finished mission: energy predicted by the model (correction factor 1) vs measured from the voltages."""
    __tablename__ = "energy_calibrations"
    __table_args__ = (Index("ix_energy_calibrations_model_created", "model_id", "created_at"),
                      Index("ix_energy_calibrations_mission", "mission_id", unique=True))

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    model_id: Mapped[int] = mapped_column(Integer, ForeignKey("drone_models.id", ondelete="CASCADE"))
    mission_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), ForeignKey("missions.id", ondelete="SET NULL"),
                                                         nullable=True)
    drone_id: Mapped[str] = mapped_column(String(64))
    predicted_wh: Mapped[float] = mapped_column(Float)
    measured_wh: Mapped[float] = mapped_column(Float)
    ratio: Mapped[float] = mapped_column(Float)
    start_v: Mapped[float] = mapped_column(Float)
    end_v: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
