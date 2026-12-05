"""Idempotent detection ingestion against a real PostGIS database.

Run inside the stack:  docker compose run --rm backend pytest
(TEST_DATABASE_URL points to a separate database `smalltrash_test`, created on the fly).
"""
import base64
import gzip
import json
import os
import random
import uuid

import pytest
from geoalchemy2.shape import from_shape
from shapely.geometry import Polygon
from sqlalchemy import create_engine, func, select, text
from sqlalchemy.orm import sessionmaker

TEST_DB = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not TEST_DB, reason="TEST_DATABASE_URL not set (needs PostGIS)")


@pytest.fixture(scope="module")
def sf():
    base, name = TEST_DB.rsplit("/", 1)
    admin = create_engine(f"{base}/postgres", isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        if not c.scalar(text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": name}):
            c.execute(text(f'CREATE DATABASE "{name}"'))
    admin.dispose()

    from app.db import init_db, make_engine

    eng = make_engine(TEST_DB)
    init_db(eng)
    yield sessionmaker(eng, expire_on_commit=False)
    eng.dispose()


@pytest.fixture()
def clean(sf):
    with sf() as s, s.begin():
        s.execute(text("TRUNCATE notifications, energy_calibrations, detections, telemetry, missions, drones"))
    return sf


def make_mission(sf) -> uuid.UUID:
    from app.models import Mission

    poly = Polygon([(11.06, 35.50), (11.061, 35.50), (11.061, 35.501), (11.06, 35.501)])
    m = Mission(name="t", drone_id="drone-01", status="flying", polygon=from_shape(poly, 4326),
                waypoints=[], altitude_m=20, speed_ms=8, overlap=0.3, hfov_deg=68.9, line_spacing_m=19,
                footprint_m=27, n_lines=3, distance_m=100, est_time_s=60, est_battery_pct=4, area_m2=1000)
    with sf() as s, s.begin():
        s.add(m)
    return m.id


def detection(mission_id, seq, late=False) -> dict:
    return {"id": str(uuid.uuid4()), "seq": seq, "mission_id": str(mission_id), "ts": 1765000000.0 + seq,
            "class": "Plastic", "confidence": 0.87, "lat": 35.5005, "lon": 11.0605, "size_m": 0.4,
            "drone": {"lat": 35.5004, "lon": 11.0604, "alt": 20, "heading": 90},
            "image_key": f"drone-01/{mission_id}/{seq}.jpg", "late": late}


def test_same_detection_twice_is_stored_once(clean):
    from app.ingest import insert_detection
    from app.models import Detection, Mission

    mid = make_mission(clean)
    det = detection(mid, 1)
    with clean() as s, s.begin():
        first, _ = insert_detection(s, "drone-01", det)
    with clean() as s, s.begin():
        second, _ = insert_detection(s, "drone-01", det)
    assert first is True and second is False
    with clean() as s:
        assert s.scalar(select(func.count()).select_from(Detection)) == 1
        assert s.get(Mission, mid).duplicates_ignored == 1
        row = s.scalar(select(Detection))
        assert s.scalar(select(func.ST_AsText(Detection.geom))) == "POINT(11.0605 35.5005)"
        assert row.cls == "Plastic" and row.seq == 1


def test_replayed_outbox_with_duplicates_yields_exactly_once(clean):
    """Simulates an outbox replay after a reconnect: same ids redelivered, out of order."""
    from app.ingest import Ingestor
    from app.models import Detection, Mission

    mid = make_mission(clean)
    events = []
    ing = Ingestor(clean, events.append)
    dets = [detection(mid, i, late=i > 30) for i in range(1, 51)]
    stream = dets + random.Random(1).sample(dets, 20)  # 20 redeliveries
    random.Random(2).shuffle(stream)
    for d in stream:
        ing.handle("drone-01", "detections", json.dumps(d).encode())

    with clean() as s:
        assert s.scalar(select(func.count()).select_from(Detection)) == 50
        seqs = sorted(s.scalars(select(Detection.seq)).all())
        assert seqs == list(range(1, 51))
        assert s.scalar(select(func.count()).select_from(Detection).where(Detection.late.is_(True))) == 20
        assert s.get(Mission, mid).duplicates_ignored == 20
    assert sum(e["type"] == "detection" for e in events) == 50
    assert sum(e["type"] == "duplicate" for e in events) == 20


def test_track_batch_is_decoded_and_stored(clean):
    from app.ingest import Ingestor
    from app.models import Telemetry

    mid = make_mission(clean)
    events = []
    ing = Ingestor(clean, events.append, store_every_s=2.0)
    points = [{"ts": 1765000000.0 + i * 0.5, "lat": 35.5 + i * 1e-5, "lon": 11.06, "alt": 20, "heading": 90,
               "speed": 8, "battery": 80, "progress": 0.5, "mode": "AUTO"} for i in range(40)]  # 20 s at 2 Hz
    payload = {"mission_id": str(mid), "count": len(points), "encoding": "gzip+base64",
               "data": base64.b64encode(gzip.compress(json.dumps(points).encode())).decode()}
    ing.handle("drone-01", "track", json.dumps(payload).encode())
    with clean() as s:
        stored = s.scalars(select(Telemetry).order_by(Telemetry.ts)).all()
        assert 9 <= len(stored) <= 11  # downsampled to one point every 2 s
        assert all(t.source == "track" and t.mission_id == mid for t in stored)
    ev = [e for e in events if e["type"] == "track"]
    assert len(ev) == 1 and len(ev[0]["data"]["points"]) == 40


def _ingestor(sf):
    from app.ingest import Ingestor

    events = []
    return Ingestor(sf, events.append, 2.0), events


def test_status_done_uses_the_drone_result_when_present(clean):
    """Rig mode lands right at the last waypoint: its final telemetry may still be queued when the retained
    status arrives, so the drone's own `result` wins over the progress heuristic (optional contract field)."""
    from datetime import datetime, timezone

    from app.models import Drone, Mission

    ing, _ = _ingestor(clean)
    mid = make_mission(clean)
    with clean() as s, s.begin():
        s.get(Mission, mid).started_at = datetime.now(timezone.utc)
        s.add(Drone(id="drone-01", state="flying", online=True, mission_id=mid, progress=0.96))
    ing.on_status("drone-01", {"state": "done", "mission_id": str(mid), "result": "done"})
    with clean() as s:
        assert s.get(Mission, mid).status == "done"


def test_status_done_without_result_falls_back_to_progress(clean):
    from datetime import datetime, timezone

    from app.models import Drone, Mission

    ing, _ = _ingestor(clean)
    mid = make_mission(clean)
    with clean() as s, s.begin():
        s.get(Mission, mid).started_at = datetime.now(timezone.utc)
        s.add(Drone(id="drone-01", state="flying", online=True, mission_id=mid, progress=0.5))
    ing.on_status("drone-01", {"state": "done", "mission_id": str(mid)})       # old drones: no result field
    with clean() as s:
        assert s.get(Mission, mid).status == "incomplete"


def test_rig_telemetry_fields_are_stored(clean):
    from app.models import Drone, Telemetry

    ing, events = _ingestor(clean)
    ing.on_telemetry("drone-01", {"ts": 1765000000.0, "lat": 35.5, "lon": 11.06, "alt": 1.5, "heading": None,
                                  "speed": 1.2, "battery": 40.0, "progress": 0.2, "mode": "AUTO", "battery_v": 11.4,
                                  "gps_fix": 3, "sats": 9, "hdop": 0.9, "mock": True,
                                  "instruction": "survey line 1: walk to its end - 12 m"})
    with clean() as s:
        d = s.get(Drone, "drone-01")
        assert (d.battery_v, d.gps_fix, d.sats, d.mock) == (11.4, 3, 9, True) and d.instruction.startswith("survey")
        assert d.heading is None and s.query(Telemetry).one().battery_v == 11.4
    ing.on_telemetry("drone-01", {"ts": 1765000001.0, "lat": 35.5, "lon": 11.06, "alt": 1.5, "heading": 90.0,
                                  "speed": 0, "battery": 40.0, "progress": 1.0, "mode": "LANDED"})
    with clean() as s:
        assert s.get(Drone, "drone-01").instruction is None      # no instruction any more -> cleared
    assert events[0]["type"] == "telemetry" and events[0]["data"]["battery_v"] == 11.4
