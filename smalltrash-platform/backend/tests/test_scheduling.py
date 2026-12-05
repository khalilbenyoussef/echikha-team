"""Scheduled missions through the real API + the scheduler tick (test database; MQTT stubbed).

Fires on time and starts after the drone's ack, books the next daily occurrence, is missed (with a reason and a
notification) when the drone is offline or its battery is too low, refuses overlapping bookings, and is owner-only.
"""
import os
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, text

TEST_DB = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not TEST_DB, reason="TEST_DATABASE_URL not set (needs PostGIS)")

ZONE = {"type": "Polygon", "coordinates": [[[11.0590, 35.5080], [11.0600, 35.5080], [11.0600, 35.5086],
                                            [11.0590, 35.5086], [11.0590, 35.5080]]]}
PW = {"admin@test.local": "Admin-pass-1", "alice@test.local": "Alice-pass-1", "bob@test.local": "Bob-pass-1"}
DID = "st-s1-2001"
T0 = (datetime.now(timezone.utc) + timedelta(minutes=5)).replace(second=0, microsecond=0)


@pytest.fixture(scope="module")
def env():
    base, name = TEST_DB.rsplit("/", 1)
    admin_eng = create_engine(f"{base}/postgres", isolation_level="AUTOCOMMIT")
    with admin_eng.connect() as c:
        if not c.scalar(text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": name}):
            c.execute(text(f'CREATE DATABASE "{name}"'))
    admin_eng.dispose()

    from fastapi.testclient import TestClient

    from app import state
    from app.db import SessionLocal, engine, init_db
    from app.main import app
    from app.models import User
    from app.security import hash_password
    from app.seed import seed_models

    init_db(engine)
    with engine.begin() as c:
        c.execute(text("TRUNCATE users, refresh_tokens, notifications, drones, missions, detections, telemetry, "
                       "drone_models CASCADE"))
    seed_models()
    with SessionLocal() as s, s.begin():
        for email, pw in PW.items():
            s.add(User(email=email, name=email.split("@")[0], role="admin" if email.startswith("admin") else "customer",
                       active=True, password_hash=hash_password(pw)))
    sent = []
    mp = pytest.MonkeyPatch()
    mp.setattr(state.mqtt_service, "publish_json",
               lambda topic, payload, qos=1, retain=False: sent.append((topic, payload)))
    mp.setattr(state.dynsec, "ensure_drone", lambda *a, **k: None)
    for lim in (state.login_limiter, state.login_ip_limiter, state.claim_limiter):
        lim.reset()
    client = TestClient(app)
    h = {e: login(client, e) for e in PW}
    with SessionLocal() as s:
        model_id = s.scalar(text("SELECT id FROM drone_models WHERE name = 'SmallTrash S1'"))
    r = client.post("/api/admin/drones", json={"serial_number": DID.upper(), "model_id": model_id},
                    headers=h["admin@test.local"])
    assert r.status_code == 201, r.text
    alice_id = client.get("/api/auth/me", headers=h["alice@test.local"]).json()["id"]
    assert client.patch(f"/api/admin/drones/{DID}", json={"owner_id": alice_id},
                        headers=h["admin@test.local"]).status_code == 200
    yield client, sent, h
    mp.undo()


def login(client, email):
    r = client.post("/api/auth/login", json={"email": email, "password": PW[email]})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def drone_state(**values):
    from app.db import SessionLocal
    from app.models import Drone
    with SessionLocal() as s, s.begin():
        d = s.get(Drone, DID)
        for k, v in values.items():
            setattr(d, k, v)


def tick(at):
    from app import state, scheduler
    from app.db import SessionLocal
    events = []
    n = scheduler.tick(SessionLocal, state.mqtt_service.send_mission, events.append, now=at)
    return n, events


def new_mission(client, h, name, drone_id=DID):
    r = client.post("/api/missions", json={"name": name, "polygon": ZONE, "altitude_m": 20, "speed_ms": 8,
                                           "overlap": 0.3, "drone_id": drone_id}, headers=h)
    assert r.status_code == 201, r.text
    return r.json()


def schedule(client, h, mid, at, drone_id=DID, **kw):
    return client.post(f"/api/missions/{mid}/schedule",
                       json={"drone_id": drone_id, "scheduled_at": at.isoformat(), **kw}, headers=h)


def by_status(client, h, status):
    return [m for m in client.get("/api/missions", headers=h).json() if m["status"] == status]


def test_fires_on_time_starts_after_the_ack_and_books_the_next_day(env):
    from app import state
    client, sent, h = env
    alice = h["alice@test.local"]
    drone_state(online=True, battery=95.0, battery_v=None)
    m = new_mission(client, alice, "daily sweep")
    r = schedule(client, alice, m["id"], T0, repeat="daily", repeat_until=(T0 + timedelta(days=3)).isoformat())
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "scheduled" and r.json()["repeat"] == "daily"

    assert tick(T0 - timedelta(seconds=1))[0] == 0                      # not yet
    n = len(sent)
    count, events = tick(T0 + timedelta(seconds=3))
    assert count == 1
    got = client.get(f"/api/missions/{m['id']}", headers=alice).json()
    assert got["status"] == "sent" and got["sent_at"]
    topic, payload = sent[n]
    assert topic == f"drones/{DID}/mission" and payload["mission_id"] == m["id"] and payload["drone_model"]
    assert any(e["type"] == "notification" and e["data"]["kind"] == "started" for e in events)
    nxt = by_status(client, alice, "scheduled")
    assert len(nxt) == 1 and datetime.fromisoformat(nxt[0]["scheduled_at"]) == T0 + timedelta(days=1)

    state.ingestor.on_ack(DID, {"ref": m["id"], "ok": True})           # the drone has it -> start follows
    assert client.get(f"/api/missions/{m['id']}", headers=alice).json()["status"] == "ready"
    topic, payload = sent[-1]
    assert topic == f"drones/{DID}/cmd" and payload["cmd"] == "start" and payload["mission_id"] == m["id"]


def test_missed_when_offline_or_low_battery_with_a_notification(env):
    client, _, h = env
    alice = h["alice@test.local"]
    from app.db import SessionLocal
    with SessionLocal() as s, s.begin():
        s.execute(text("UPDATE missions SET status = 'done' WHERE status = 'ready'"))
    drone_state(online=False)
    tick(T0 + timedelta(days=1, seconds=2))
    missed = by_status(client, alice, "missed")
    assert len(missed) == 1 and "offline" in missed[0]["status_reason"]
    notes = client.get("/api/notifications", headers=alice).json()
    assert notes["unread"] == 2 and notes["items"][0]["kind"] == "missed" and "offline" in notes["items"][0]["body"]

    drone_state(online=True, battery=10.0)                                # back online but nearly empty
    tick(T0 + timedelta(days=2, seconds=2))
    missed = by_status(client, alice, "missed")
    assert len(missed) == 2 and any("battery" in m["status_reason"] for m in missed)
    assert client.post("/api/notifications/read", headers=alice).status_code == 204
    assert client.get("/api/notifications", headers=alice).json()["unread"] == 0
    last = by_status(client, alice, "scheduled")                          # day 3 = repeat_until: still booked
    assert len(last) == 1
    assert client.post(f"/api/missions/{last[0]['id']}/cancel", headers=alice).json()["status"] == "cancelled"


def test_overlapping_bookings_on_one_drone_are_refused(env):
    client, _, h = env
    alice = h["alice@test.local"]
    drone_state(battery=95.0)
    base = T0 + timedelta(days=10)
    m1, m2, m3 = (new_mission(client, alice, f"slot {i}") for i in (1, 2, 3))
    assert schedule(client, alice, m1["id"], base).status_code == 200
    r = schedule(client, alice, m2["id"], base + timedelta(seconds=m1["est_time_s"] + 300))     # inside the margin
    assert r.status_code == 409 and "overlaps 'slot 1'" in r.json()["detail"]
    assert schedule(client, alice, m2["id"], base + timedelta(hours=1)).status_code == 200
    # a weekly series whose second flight lands on slot 1
    r = schedule(client, alice, m3["id"], base - timedelta(days=7) + timedelta(minutes=2), repeat="weekly",
                 repeat_until=(base + timedelta(days=1)).isoformat())
    assert r.status_code == 409
    assert schedule(client, alice, m3["id"], base + timedelta(hours=3), repeat="daily",
                    repeat_until=(base + timedelta(days=2)).isoformat()).status_code == 200
    assert schedule(client, alice, m3["id"], T0 - timedelta(days=1)).status_code == 422      # in the past


def test_scheduling_is_owner_only(env):
    client, _, h = env
    alice, bob = h["alice@test.local"], h["bob@test.local"]
    mine = by_status(client, alice, "scheduled")[0]
    theirs = new_mission(client, bob, "bob zone", drone_id=None)
    assert schedule(client, bob, mine["id"], T0 + timedelta(days=20)).status_code == 404     # alice's mission
    assert schedule(client, bob, theirs["id"], T0 + timedelta(days=20)).status_code == 404   # alice's drone
    assert client.post(f"/api/missions/{mine['id']}/cancel", headers=bob).status_code == 404
    assert client.get("/api/notifications", headers=bob).json() == {"unread": 0, "items": []}
    assert all(m["id"] != mine["id"] for m in client.get("/api/missions", headers=bob).json())
    assert client.post(f"/api/missions/{mine['id']}/cancel", headers=alice).status_code == 200
    assert client.post(f"/api/missions/{mine['id']}/cancel", headers=alice).status_code == 409
