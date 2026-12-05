"""Accounts and ownership through the real API (TestClient, test database; MQTT and the broker are stubbed).

A customer must never read or command another customer's drone, missions, detections or images (404),
customers get 403 on admin routes, and the live WebSocket only carries their own drones.
"""
import os
import uuid

import pytest
from sqlalchemy import create_engine, text

TEST_DB = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not TEST_DB, reason="TEST_DATABASE_URL not set (needs PostGIS)")

ZONE = {"type": "Polygon", "coordinates": [[[11.0590, 35.5080], [11.0600, 35.5080], [11.0600, 35.5086],
                                            [11.0590, 35.5086], [11.0590, 35.5080]]]}
PW = {"admin@test.local": "Admin-pass-1", "alice@test.local": "Alice-pass-1", "bob@test.local": "Bob-pass-1"}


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
    from app.seed import seed_models
    from app.security import hash_password

    init_db(engine)
    with engine.begin() as c:
        c.execute(text("TRUNCATE users, refresh_tokens, notifications, energy_calibrations, drones, missions, detections, telemetry, drone_models CASCADE"))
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
    state.login_limiter.reset()
    state.login_ip_limiter.reset()
    state.claim_limiter.reset()
    yield TestClient(app), sent          # no `with`: the lifespan (real MQTT connection) is not started
    mp.undo()


def login(client, email):
    r = client.post("/api/auth/login", json={"email": email, "password": PW[email]})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def new_drone(client, admin, serial):
    from app.models import DroneModel
    from app.db import SessionLocal
    from sqlalchemy import select

    with SessionLocal() as s:
        model_id = s.scalar(select(DroneModel.id).where(DroneModel.name == "SmallTrash S1"))
    r = client.post("/api/admin/drones", json={"serial_number": serial, "model_id": model_id}, headers=admin)
    assert r.status_code == 201, r.text
    return r.json()


def test_login_refresh_rotation_logout_and_rate_limit(env):
    client, _ = env
    assert client.get("/api/drones").status_code == 401
    r = client.post("/api/auth/login", json={"email": "ALICE@test.local", "password": PW["alice@test.local"]})
    assert r.status_code == 200 and r.json()["user"]["role"] == "customer"
    old_cookie = client.cookies.get("st_refresh")
    r = client.post("/api/auth/refresh")
    assert r.status_code == 200 and client.cookies.get("st_refresh") != old_cookie
    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {r.json()['access_token']}"})
    assert me.json()["email"] == "alice@test.local"
    client.post("/api/auth/logout")
    assert client.post("/api/auth/refresh").status_code == 401
    for _ in range(5):
        assert client.post("/api/auth/login", json={"email": "bob@test.local", "password": "wrong"}).status_code == 401
    r = client.post("/api/auth/login", json={"email": "bob@test.local", "password": PW["bob@test.local"]})
    assert r.status_code == 429 and int(r.headers["Retry-After"]) > 0
    from app import state
    state.login_limiter.reset()
    state.login_ip_limiter.reset()


def test_claim_release_and_customer_isolation(env):
    client, sent = env
    admin, alice, bob = (login(client, e) for e in PW)
    created = new_drone(client, admin, "ST-S1-1001")
    did, code = created["drone"]["id"], created["claim_code"]
    assert did == "st-s1-1001" and created["credentials"]["mqtt_password"] and code

    assert client.post("/api/drones/claim", json={"serial_number": "ST-S1-1001", "claim_code": "AAAA-BBBB"},
                       headers=alice).status_code == 404
    r = client.post("/api/drones/claim", json={"serial_number": "ST-S1-1001", "claim_code": code.lower()},
                    headers=alice)
    assert r.status_code == 200 and r.json()["id"] == did
    assert client.post("/api/drones/claim", json={"serial_number": "ST-S1-1001", "claim_code": code},
                       headers=bob).status_code == 404                        # single use

    m = client.post("/api/missions", json={"name": "alice zone", "polygon": ZONE, "altitude_m": 20, "speed_ms": 8,
                                           "overlap": 0.3, "drone_id": did}, headers=alice).json()
    # bob sees nothing of alice's and cannot act on it
    assert [d["id"] for d in client.get("/api/drones", headers=bob).json()] == []
    assert client.get(f"/api/drones/{did}", headers=bob).status_code == 404
    assert client.post(f"/api/drones/{did}/cmd", json={"cmd": "start"}, headers=bob).status_code == 404
    assert client.post(f"/api/drones/{did}/simulate/network-loss", json={"seconds": 5}, headers=bob).status_code == 404
    assert client.delete(f"/api/drones/{did}", headers=bob).status_code == 404
    assert client.get(f"/api/missions/{m['id']}", headers=bob).status_code == 404
    assert client.post(f"/api/missions/{m['id']}/send", json={"drone_id": did}, headers=bob).status_code == 404
    assert client.get("/api/missions", headers=bob).json() == []
    assert client.post("/api/missions", json={"name": "x", "polygon": ZONE, "drone_id": did},
                       headers=bob).status_code == 404
    # customers are not admins
    assert client.get("/api/admin/users", headers=bob).status_code == 403
    assert client.post("/api/admin/drones", json={"serial_number": "X-1", "model_id": 1}, headers=bob).status_code == 403
    # alice can; the mission message carries the drone model
    n = len(sent)
    assert client.post(f"/api/missions/{m['id']}/send", json={"drone_id": did}, headers=alice).status_code == 200
    assert client.post(f"/api/drones/{did}/cmd", json={"cmd": "start"}, headers=alice).status_code == 200
    topic, payload = sent[n]
    assert topic == f"drones/{did}/mission" and payload["drone_model"]["cells"] == 4
    # admin sees everything
    assert did in [d["id"] for d in client.get("/api/drones", headers=admin).json()]
    assert client.get(f"/api/missions/{m['id']}", headers=admin).status_code == 200


def test_detections_and_images_are_owner_only(env):
    client, _ = env
    from app.db import SessionLocal
    from app.ingest import insert_detection

    admin, alice, bob = (login(client, e) for e in PW)
    mid = client.get("/api/missions", headers=alice).json()[0]["id"]
    key = f"st-s1-1001/{mid}/1.jpg"
    with SessionLocal() as s, s.begin():
        insert_detection(s, "st-s1-1001", {"id": str(uuid.uuid4()), "seq": 1, "mission_id": mid, "ts": 1765000000.0,
                                            "class": "Plastic", "confidence": 0.9, "lat": 35.5082, "lon": 11.0595,
                                            "image_key": key})
    mine = client.get(f"/api/detections?mission_id={mid}", headers=alice).json()
    assert len(mine) == 1 and "X-Amz-Signature" in mine[0]["image_url"]
    assert client.get(f"/api/detections?mission_id={mid}", headers=bob).json() == []
    assert client.get(f"/api/detections/{mine[0]['id']}", headers=bob).status_code == 404
    assert client.get("/api/detections/export.csv", headers=bob).text.count("\n") == 1      # header only
    assert client.get("/api/images/presign", params={"key": key}, headers=bob).status_code == 404
    assert client.get("/api/images/presign", params={"key": key}, headers=alice).status_code == 200
    assert client.get("/api/stats", headers=bob).json()["total"] == 0


def test_release_keeps_history_and_websocket_is_filtered(env):
    client, _ = env
    from app.db import SessionLocal
    from app.ws_hub import Audience, Hub

    admin, alice, bob = (login(client, e) for e in PW)
    token = alice["Authorization"].split()[1]
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "auth", "token": token})
        snap = ws.receive_json()
    assert snap["type"] == "snapshot" and [d["id"] for d in snap["data"]["drones"]] == ["st-s1-1001"]
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "auth", "token": "forged"})
        with pytest.raises(Exception):
            ws.receive_json()

    me_alice = client.get("/api/auth/me", headers=alice).json()["id"]
    aud = Audience(SessionLocal, ttl_s=0)
    users = aud.users_for({"type": "telemetry", "drone_id": "st-s1-1001", "data": {}})
    assert {str(u) for u in users} == {me_alice}
    bob_p = type("P", (), {"is_admin": False, "id": uuid.UUID(client.get("/api/auth/me", headers=bob).json()["id"])})
    assert not Hub.allowed(bob_p, "telemetry", users) and Hub.allowed(bob_p, "broker", set())

    # release: the drone leaves alice's fleet, her mission history stays hers
    assert client.delete("/api/drones/st-s1-1001", headers=alice).status_code == 409   # mission still "sent"
    with SessionLocal() as s, s.begin():
        s.execute(text("UPDATE missions SET status = 'done'"))
    assert client.delete("/api/drones/st-s1-1001", headers=alice).status_code == 204
    assert client.get("/api/drones", headers=alice).json() == []
    assert len(client.get("/api/missions", headers=alice).json()) == 1
    assert aud.users_for({"type": "telemetry", "drone_id": "st-s1-1001", "data": {}}) == set()
    # the admin hands it to bob
    r = client.patch("/api/admin/drones/st-s1-1001", json={"owner_id": client.get("/api/auth/me", headers=bob)
                                                           .json()["id"]}, headers=admin)
    assert r.status_code == 200 and r.json()["owner"]["email"] == "bob@test.local"
    assert [d["id"] for d in client.get("/api/drones", headers=bob).json()] == ["st-s1-1001"]
    assert client.get(f"/api/missions/{client.get('/api/missions', headers=alice).json()[0]['id']}",
                      headers=bob).status_code == 404


def test_feasibility_is_owner_only_and_reports_a_level(env):
    client, _ = env
    admin, alice, bob = (login(client, e) for e in PW)
    body = {"polygon": ZONE, "altitude_m": 20, "speed_ms": 8, "overlap": 0.3, "drone_id": "st-s1-1001",
            "battery": "full"}
    r = client.post("/api/missions/feasibility", json=body, headers=bob)            # bob owns it now
    assert r.status_code == 200, r.text
    f = r.json()
    assert f["feasible"] and f["level"] == "green" and f["model"]["name"] == "SmallTrash S1"
    assert f["soc_source"] == "fresh battery" and f["landing_soc_pct"] < 100
    assert client.post("/api/missions/feasibility", json=body, headers=alice).status_code == 404
