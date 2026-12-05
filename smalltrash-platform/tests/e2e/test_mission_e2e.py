"""End-to-end: plan -> send -> fly -> kill the network 20 s -> reconnect -> all detections present exactly once.

Needs the running stack (docker compose up -d) and the docker CLI (to read the drone's on-board outbox):
    pip install pytest requests
    pytest tests/e2e -s
Environment: API_URL (default http://127.0.0.1:8000), DRONE_ID (default drone-01).
Accounts: ADMIN_EMAIL / ADMIN_PASSWORD and DEMO_CUSTOMER_EMAIL / DEMO_CUSTOMER_PASSWORD (environment or ../.env).
The test runs as the customer: the admin releases the drone and issues a claim code, the customer claims it,
and the drone goes back to its previous owner at the end.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import time

import pytest
import requests

API = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/") + "/api"
DRONE = os.getenv("DRONE_ID", "drone-01")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTAGE_S = 20
http = requests.Session()


def setting(name: str) -> str:
    if os.getenv(name):
        return os.environ[name]
    try:
        with open(os.path.join(ROOT, ".env"), encoding="utf-8") as f:
            for line in f:
                k, _, v = line.strip().partition("=")
                if k == name:
                    return v
    except OSError:
        pass
    pytest.skip(f"{name} not set (environment or .env)")


def login(email: str, password: str) -> dict:
    r = requests.post(API + "/auth/login", json={"email": email, "password": password}, timeout=10)
    r.raise_for_status()
    return {"Authorization": "Bearer " + r.json()["access_token"]}


def zone(lat0=35.50792, lon0=11.05960, length=170.0, width=55.0, bearing=121.5) -> dict:
    """Rectangle on the Mahdia beach: `length` m along `bearing`, `width` m to its left (towards the sea)."""
    def move(lat, lon, dist, brg):
        r = 6378137.0
        dn, de = dist * math.cos(math.radians(brg)), dist * math.sin(math.radians(brg))
        return lat + math.degrees(dn / r), lon + math.degrees(de / (r * math.cos(math.radians(lat))))
    a = (lat0, lon0)
    b = move(*a, length, bearing)
    c = move(*b, width, bearing - 90)
    d = move(*a, width, bearing - 90)
    ring = [[p[1], p[0]] for p in (a, b, c, d, a)]
    return {"type": "Polygon", "coordinates": [ring]}


def get(path, **params):
    r = http.get(API + path, params=params, timeout=10)
    r.raise_for_status()
    return r.json()


def post(path, body=None):
    r = http.post(API + path, json=body or {}, timeout=10)
    r.raise_for_status()
    return r.json()


def wait_for(what, fn, timeout, every=0.5):
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = fn()
        if v:
            return v
        time.sleep(every)
    pytest.fail(f"timeout after {timeout}s waiting for: {what}")


def outbox_stats(mission_id: str) -> dict | None:
    if not shutil.which("docker"):
        return None
    out = subprocess.run(["docker", "compose", "exec", "-T", "drone-sim", "python", "-m", "agent.tools.outbox_stats",
                          mission_id], cwd=ROOT, capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        print("outbox_stats failed:", out.stderr[-400:])
        return None
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module", autouse=True)
def stack_ready():
    try:
        wait_for("backend health", lambda: get("/health").get("mqtt"), 60)
    except requests.ConnectionError:
        pytest.skip(f"stack not running at {API} (docker compose up -d)")
    admin = login(setting("ADMIN_EMAIL"), setting("ADMIN_PASSWORD"))
    customer = login(setting("DEMO_CUSTOMER_EMAIL"), setting("DEMO_CUSTOMER_PASSWORD"))
    drone = requests.get(f"{API}/drones/{DRONE}", headers=admin, timeout=10).json()
    previous = drone["owner"]["id"] if drone["owner"] else None
    http.headers.update(customer)
    # a previous mission still in the air? let it land first
    wait_for(f"{DRONE} on the ground", lambda: requests.get(f"{API}/drones/{DRONE}", headers=admin, timeout=10)
             .json()["mode"] in (None, "LANDED"), 400, every=2)
    me = get("/auth/me")["id"]
    if previous != me:
        # admin: release + new claim code; customer: "Add drone" with serial number + claim code
        requests.patch(f"{API}/admin/drones/{DRONE}", json={"owner_id": None}, headers=admin,
                       timeout=10).raise_for_status()
        code = requests.post(f"{API}/admin/drones/{DRONE}/claim-code", headers=admin, timeout=10).json()["claim_code"]
        post("/drones/claim", {"serial_number": drone["serial_number"], "claim_code": code})
    wait_for(f"{DRONE} online", lambda: get(f"/drones/{DRONE}")["online"], 60)
    yield
    if previous != me:
        requests.patch(f"{API}/admin/drones/{DRONE}", json={"owner_id": previous}, headers=admin,
                       timeout=10).raise_for_status()


def test_offline_outage_exactly_once():
    # 1. plan + store
    m = post("/missions", {"name": "E2E outage test", "polygon": zone(), "altitude_m": 20, "speed_ms": 10,
                           "overlap": 0.2, "drone_id": DRONE})
    mid = m["id"]
    print(f"\nmission {mid}: {m['n_lines']} lines, {m['distance_m']} m, est {m['est_time_s']} s")
    assert m["n_lines"] >= 2

    # 2. send -> drone ack
    post(f"/missions/{mid}/send", {"drone_id": DRONE})
    wait_for("mission ack (ready)", lambda: get(f"/missions/{mid}")["status"] == "ready", 20)

    # 3. fly
    post(f"/drones/{DRONE}/cmd", {"cmd": "start", "mission_id": mid})
    wait_for("survey under way", lambda: (d := get(f"/drones/{DRONE}"))["mode"] == "AUTO" and (d["progress"] or 0) >= 0.12, 90)

    # 4. kill the data link for 20 s
    before = get(f"/drones/{DRONE}")
    n_before = len(get("/detections", mission_id=mid))
    t_kill = time.time()
    post(f"/drones/{DRONE}/simulate/network-loss", {"seconds": OUTAGE_S})
    wait_for("Last Will -> offline", lambda: not get(f"/drones/{DRONE}")["online"], 8, every=0.2)
    print(f"offline after {time.time() - t_kill:.1f} s (Last Will), progress {before['progress']:.2f}, "
          f"{n_before} detections so far")
    time.sleep(OUTAGE_S / 2)
    frozen = get(f"/drones/{DRONE}")
    assert not frozen["online"], "drone must stay offline during the outage"

    # 5. reconnect
    wait_for("reconnect", lambda: get(f"/drones/{DRONE}")["online"], OUTAGE_S + 40, every=0.5)
    offline_for = time.time() - t_kill
    # the retained status arrives a few hundred ms before the first fresh telemetry point
    after = wait_for("fresh telemetry", lambda: (d := get(f"/drones/{DRONE}"))["last_seen_s_ago"] < 1.5 and d, 10)
    print(f"back online after {offline_for:.1f} s, progress {before['progress']:.2f} -> {after['progress']:.2f}")
    assert offline_for >= OUTAGE_S - 1
    assert after["progress"] > before["progress"] + 0.1, "the flight must continue while offline"

    # 6. mission completes
    wait_for("mission done", lambda: get(f"/missions/{mid}")["status"] in ("done", "incomplete"), 300, every=2)
    final = get(f"/missions/{mid}")
    assert final["status"] == "done"

    # 7. outbox drained on board, backend stable
    stats = None
    for _ in range(30):
        stats = outbox_stats(mid)
        if stats is None or stats["stats"]["detection"]["n"] == stats["stats"]["detection"]["sent"]:
            break
        time.sleep(1)
    time.sleep(2)
    dets = get("/detections", mission_id=mid)
    seqs = sorted(d["seq"] for d in dets)
    ids = [d["id"] for d in dets]
    late = sum(d["late"] for d in dets)
    track = get(f"/missions/{mid}/track")["points"]
    replayed = [p for p in track if p[5] == "track"]
    print(f"backend: {len(dets)} detections ({late} late), {final['duplicates_ignored']} duplicates ignored, "
          f"{len(replayed)} track points recovered from the offline batch, coverage {final['summary']['coverage_pct']}%")

    assert len(ids) == len(set(ids)), "a detection id is stored twice"
    assert len(seqs) == len(set(seqs)), "a detection seq is stored twice"
    if seqs:
        assert seqs == list(range(seqs[0], seqs[0] + len(seqs))), "gap in detection seq: a detection was lost"
    if stats is not None:
        onboard = stats["stats"]["detection"]
        print(f"drone outbox: {onboard}")
        assert onboard["n"] == onboard["sent"], "drone still has unsent detections"
        assert seqs == stats["detection_seqs"], "backend and drone disagree: lost or extra detections"
        assert late == onboard["offline"], "every detection created offline must be flagged late"
    else:
        print("WARNING: docker CLI unavailable, on-board outbox not compared (seq continuity checked only)")
    if late == 0:
        print("note: no trash was detected during the outage window (detector found nothing in those frames)")
    assert replayed, "telemetry recorded offline must arrive as a track batch"
    assert final["summary"]["coverage_pct"] > 90
