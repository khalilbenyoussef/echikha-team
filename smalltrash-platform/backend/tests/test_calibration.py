"""Energy calibration: measured Wh (pack voltages through the model curve) vs predicted Wh per finished mission;
the model's correction factor = median ratio of its last 10 missions; the admin lists the samples and resets."""
import os
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, text

TEST_DB = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not TEST_DB, reason="TEST_DATABASE_URL not set (needs PostGIS)")

ZONE = {"type": "Polygon", "coordinates": [[[11.0590, 35.5080], [11.0600, 35.5080], [11.0600, 35.5086],
                                            [11.0590, 35.5086], [11.0590, 35.5080]]]}
PW = {"admin@test.local": "Admin-pass-1", "carol@test.local": "Carol-pass-1"}


@pytest.fixture(scope="module")
def env():
    base, name = TEST_DB.rsplit("/", 1)
    eng = create_engine(f"{base}/postgres", isolation_level="AUTOCOMMIT")
    with eng.connect() as c:
        if not c.scalar(text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": name}):
            c.execute(text(f'CREATE DATABASE "{name}"'))
    eng.dispose()
    from app import state
    from app.db import SessionLocal, engine, init_db
    from app.models import Drone, DroneModel, User
    from app.security import hash_password
    from app.seed import seed_models

    init_db(engine)
    with engine.begin() as c:
        c.execute(text("TRUNCATE users, refresh_tokens, notifications, energy_calibrations, drones, missions, "
                       "detections, telemetry, drone_models CASCADE"))
    seed_models()
    with SessionLocal() as s, s.begin():
        for email, pw in PW.items():
            s.add(User(email=email, name=email.split("@")[0], role="admin" if email.startswith("admin") else "customer",
                       active=True, password_hash=hash_password(pw)))
        model_id = s.query(DroneModel.id).filter(DroneModel.name == "SmallTrash S1").scalar()
        s.add(Drone(id="cal-1", model_id=model_id))
    for lim in (state.login_limiter, state.login_ip_limiter):
        lim.reset()
    return model_id


def flight(ratio: float, status: str = "done"):
    """A finished mission whose telemetry voltages say it drew `ratio` x the model's prediction."""
    from geoalchemy2.shape import from_shape
    from shapely.geometry import Point, shape

    from app import calibration
    from app.battery import voltage_from_soc
    from app.db import SessionLocal
    from app.energy import Model, evaluate
    from app.models import DroneModel, Mission, Telemetry
    from app.planner import plan_coverage

    p = plan_coverage(ZONE, 20, 0.3, 68.9, 8)
    with SessionLocal() as s, s.begin():
        dm = s.query(DroneModel).filter(DroneModel.name == "SmallTrash S1").one()
        raw = Model.of(dm)
        raw.correction_factor = 1.0
        home = (p.waypoints[0]["lat"], p.waypoints[0]["lon"])
        predicted = evaluate(raw, p.waypoints, 8, p.area_m2, 20, 95.0, home).needed_wh
        soc_end = 95.0 - ratio * predicted / (raw.pack_wh * 0.9) * 100
        m = Mission(name=f"x{ratio}", drone_id="cal-1", status=status, polygon=from_shape(shape(p.polygon), 4326),
                    waypoints=p.waypoints, altitude_m=20, speed_ms=8, overlap=0.3, hfov_deg=68.9,
                    line_spacing_m=p.line_spacing_m, footprint_m=p.footprint_m, n_lines=p.n_lines,
                    distance_m=p.distance_m, est_time_s=p.est_time_s, est_battery_pct=p.est_battery_pct,
                    area_m2=p.area_m2, started_at=datetime.now(timezone.utc))
        s.add(m)
        s.flush()
        t0 = datetime.now(timezone.utc)
        for i, (soc, mode) in enumerate([(60.0, None), (95.0, "TAKEOFF"), (80.0, "AUTO"), (soc_end, "LAND")]):
            s.add(Telemetry(drone_id="cal-1", mission_id=m.id, ts=t0 + timedelta(seconds=i), lat=home[0], lon=home[1],
                            geom=from_shape(Point(home[1], home[0]), 4326), mode=mode,
                            battery_v=voltage_from_soc(soc, 4, dm.soc_curve)))
        mid = m.id
    return calibration.record(SessionLocal, mid), predicted, mid


def factor():
    from app.db import SessionLocal
    from app.models import DroneModel
    with SessionLocal() as s:
        return s.query(DroneModel.correction_factor).filter(DroneModel.name == "SmallTrash S1").scalar()


def test_measured_vs_predicted_sets_the_correction_factor(env):
    from app import calibration
    from app.db import SessionLocal

    c, predicted, mid = flight(1.2)
    assert c is not None and c.predicted_wh == pytest.approx(predicted, abs=0.01)
    assert c.measured_wh == pytest.approx(1.2 * predicted, rel=0.01) and c.ratio == pytest.approx(1.2, abs=0.01)
    assert factor() == pytest.approx(1.2, abs=0.01)
    assert calibration.record(SessionLocal, mid) is None                 # once per mission
    assert flight(1.2, status="incomplete")[0] is None                   # partial flights do not count
    assert flight(5.0)[0] is None                                        # implausible sample ignored


def test_median_of_the_last_ten_and_admin_reset(env):
    from fastapi.testclient import TestClient

    from app.main import app

    flight(2.5)
    for r in (1.05, 1.1, 1.15, 1.1, 1.1, 1.05, 1.15, 1.1, 1.1, 1.1):   # the 1.2 and 2.5 fall out of the window
        flight(r)
    assert factor() == pytest.approx(1.1, abs=0.01)

    client = TestClient(app)
    tok = {e: client.post("/api/auth/login", json={"email": e, "password": p}).json()["access_token"] for e, p in PW.items()}
    admin, carol = ({"Authorization": f"Bearer {t}"} for t in tok.values())
    url = f"/api/admin/models/{env}/calibrations"
    assert client.get(url, headers=carol).status_code == 403
    got = client.get(url, headers=admin).json()
    assert got["correction_factor"] == pytest.approx(1.1, abs=0.01) and len(got["samples"]) == 12
    assert sum(s["used"] for s in got["samples"]) == 10
    assert client.post(f"/api/admin/models/{env}/calibration/reset", headers=carol).status_code == 403
    r = client.post(f"/api/admin/models/{env}/calibration/reset", headers=admin)
    assert r.status_code == 200 and r.json()["correction_factor"] == 1.0
    assert not any(s["used"] for s in client.get(url, headers=admin).json()["samples"])
    flight(1.3)                                                          # new samples count again
    assert factor() == pytest.approx(1.3, abs=0.01)
