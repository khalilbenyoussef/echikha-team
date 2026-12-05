"""Demo data: a planned mission over the beach next to the Mahdia medina (Tunisia, ~35.508 N, 11.06 E).

    python -m app.seed            (inside the backend container: docker compose exec backend python -m app.seed)

The polygon follows the OSM beach outline (way 43917842) between the groynes, ~300 m x 60 m of sand.
"""
from __future__ import annotations

import logging

from geoalchemy2.shape import from_shape
from shapely.geometry import shape
from sqlalchemy import select, update

from .battery import DEFAULT_LIPO_CURVE
from .config import get_settings
from .db import SessionLocal, init_db
from .models import Drone, DroneModel, Mission, User
from .planner import plan_coverage
from .security import hash_password

log = logging.getLogger(__name__)

DEMO_NAME = "Mahdia beach - demo"
DEMO_POLYGON = {
    "type": "Polygon",
    "coordinates": [[
        [11.05890, 35.50820],
        [11.06170, 35.50680],
        [11.062046, 35.50726],
        [11.059246, 35.50866],
        [11.05890, 35.50820],
    ]],
}
DEMO_PARAMS = {"altitude_m": 20.0, "speed_ms": 8.0, "overlap": 0.3}


SEED_MODELS = [
    # 4S 5000 mAh quad, ~1.6 kg: ~18 min of useful flight at survey speed with a 20 % reserve
    dict(name="SmallTrash S1", chemistry="LiPo", cells=4, capacity_mah=5000, nominal_v=14.8,
         usable_pct=90.0, reserve_pct=20.0, hover_power_w=180.0,
         cruise_power=[[0, 180], [4, 168], [6, 160], [8, 162], [10, 175], [12, 205], [15, 290]],
         takeoff_climb_wh=1.2, landing_wh=0.6, turn_s=4.0, max_speed_ms=15.0, max_altitude_m=120.0,
         camera_hfov_deg=68.9, max_wind_ms=10.0),
    # the jury prototype carried by an operator: Jetson Nano (~10 W) + ESP32/GPS + webcam on a 3S 2200 mAh pack
    dict(name="SmallTrash Rig", chemistry="LiPo", cells=3, capacity_mah=2200, nominal_v=11.1,
         usable_pct=90.0, reserve_pct=15.0, hover_power_w=11.0, cruise_power=[[0, 11], [1.4, 12], [3, 12.5]],
         takeoff_climb_wh=0.0, landing_wh=0.0, turn_s=5.0, max_speed_ms=3.0, max_altitude_m=3.0,
         camera_hfov_deg=60.0, max_wind_ms=None),
]


def _ensure_user(s, email: str, password: str, name: str, role: str) -> User | None:
    email = email.strip().lower()
    if not email:
        return None
    u = s.scalar(select(User).where(User.email == email))
    if u is None:
        if not password:
            log.warning("%s account %s not created: its password is empty in .env", role, email)
            return None
        u = User(email=email, name=name, role=role, active=True, password_hash=hash_password(password))
        s.add(u)
        s.flush()
        log.info("created %s account %s", role, email)
    return u


def seed_accounts() -> None:
    """Admin (+ optional demo customer) from .env, created once (an existing password is never overwritten).
    Missions created before accounts existed are given to the admin: nothing is deleted."""
    st = get_settings()
    with SessionLocal() as s, s.begin():
        admin = _ensure_user(s, st.admin_email, st.admin_password, st.admin_name, "admin")
        _ensure_user(s, st.demo_customer_email, st.demo_customer_password, st.demo_customer_name, "customer")
        if admin is None:
            admin = s.scalar(select(User).where(User.role == "admin").order_by(User.created_at).limit(1))
        if admin is not None:
            n = s.execute(update(Mission).where(Mission.owner_id.is_(None)).values(owner_id=admin.id)).rowcount
            if n:
                log.info("%d existing missions assigned to %s", n, admin.email)


def seed_models() -> None:
    with SessionLocal() as s, s.begin():
        if s.scalar(select(DroneModel.id).limit(1)) is None:
            for m in SEED_MODELS:
                s.add(DroneModel(**m, soc_curve=DEFAULT_LIPO_CURVE, correction_factor=1.0))
            log.info("seeded %d drone models", len(SEED_MODELS))


def register_drones() -> None:
    """Drones whose credentials come from .env (MQTT_DRONES / DRONE_TOKENS, e.g. the simulator drone-01): visible in
    the UI before they ever connect, with a serial number (SIM-DRONE-01) and the S1 model when they have none."""
    ids = list(get_settings().token_map())
    with SessionLocal() as s, s.begin():
        s1 = s.scalar(select(DroneModel.id).where(DroneModel.name == "SmallTrash S1"))
        for drone_id in ids:
            d = s.get(Drone, drone_id)
            if d is None:
                d = Drone(id=drone_id, state="offline", online=False, enabled=True, managed=False)
                s.add(d)
            if d.serial_number is None and not s.scalar(select(Drone.id).where(
                    Drone.serial_number == f"SIM-{drone_id}".upper())):
                d.serial_number = f"SIM-{drone_id}".upper()
            if d.model_id is None:
                d.model_id = s1


def seed_demo(force: bool = False) -> bool:
    settings = get_settings()
    with SessionLocal() as s, s.begin():
        if not force and s.scalar(select(Mission.id).where(Mission.name == DEMO_NAME).limit(1)):
            return False
        p = plan_coverage(DEMO_POLYGON, DEMO_PARAMS["altitude_m"], DEMO_PARAMS["overlap"], settings.camera_hfov_deg,
                          DEMO_PARAMS["speed_ms"])
        admin = s.scalar(select(User.id).where(User.role == "admin").order_by(User.created_at).limit(1))
        s.add(Mission(
            name=DEMO_NAME, drone_id="drone-01", status="planned", owner_id=admin,
            polygon=from_shape(shape(p.polygon), srid=4326), path=from_shape(shape(p.path), srid=4326),
            waypoints=p.waypoints, hfov_deg=settings.camera_hfov_deg, line_spacing_m=p.line_spacing_m,
            footprint_m=p.footprint_m, n_lines=p.n_lines, distance_m=p.distance_m, est_time_s=p.est_time_s,
            est_battery_pct=p.est_battery_pct, area_m2=p.area_m2, **DEMO_PARAMS,
        ))
    log.info("seeded demo mission '%s'", DEMO_NAME)
    return True


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    init_db()
    seed_accounts()
    seed_models()
    register_drones()
    print("created" if seed_demo() else "demo mission already present")
