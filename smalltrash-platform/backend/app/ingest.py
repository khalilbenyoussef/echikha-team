"""Turns drone MQTT messages into PostGIS rows and WebSocket events.

* detections: INSERT ... ON CONFLICT (id) DO NOTHING. A replayed detection (offline outbox, QoS1
  redelivery) is ignored and only increments missions.duplicates_ignored.
* telemetry: every point updates the drone's last known state and goes to the browsers, but only one
  point every `store_every_s` seconds (or on a mode change) is stored.
* track: gzip+base64 batch of the telemetry the drone recorded while offline (stored with source='track').
* status / ack: drive the drone's online flag and the mission life-cycle.
"""
from __future__ import annotations

import base64
import gzip
import json
import logging
import threading
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session, sessionmaker

from .models import Detection, Drone, Mission, Telemetry
from .serializers import detection_dict

log = logging.getLogger(__name__)

TERMINAL = {"done", "incomplete", "aborted", "rejected", "missed", "cancelled"}
ACTIVE = {"sent", "ready", "flying", "paused", "returning"}
MODE_TO_STATUS = {"TAKEOFF": "flying", "AUTO": "flying", "HOLD": "paused", "RTL": "returning", "LAND": "returning"}


def to_dt(v: Any) -> datetime:
    if isinstance(v, (int, float)):
        return datetime.fromtimestamp(float(v), tz=timezone.utc)
    if isinstance(v, str):
        try:
            dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return datetime.now(timezone.utc)


def parse_uuid(v: Any) -> uuid.UUID | None:
    try:
        return uuid.UUID(str(v)) if v else None
    except (ValueError, TypeError):
        return None


def _f(v: Any) -> float | None:
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def point(lon: float, lat: float):
    return func.ST_SetSRID(func.ST_MakePoint(lon, lat), 4326)


def decode_track(payload: dict) -> list[dict]:
    """drones/{id}/track payload -> list of telemetry dicts (oldest first)."""
    raw = gzip.decompress(base64.b64decode(payload["data"]))
    points = json.loads(raw)
    return sorted(points, key=lambda p: p.get("ts", 0))


def insert_detection(session: Session, drone_id: str, d: dict) -> tuple[bool, dict]:
    """Idempotent insert. Returns (inserted, values); inserted=False means the id already existed."""
    drone = d.get("drone") or {}
    lat, lon = float(d["lat"]), float(d["lon"])
    values = {
        "id": uuid.UUID(str(d["id"])),
        "seq": int(d.get("seq") or 0),
        "drone_id": drone_id,
        "mission_id": parse_uuid(d.get("mission_id")),
        "ts": to_dt(d.get("ts")),
        "cls": str(d.get("class") or "Other")[:32],
        "confidence": float(d.get("confidence") or 0.0),
        "lat": lat,
        "lon": lon,
        "size_m": _f(d.get("size_m")),
        "drone_lat": _f(drone.get("lat")),
        "drone_lon": _f(drone.get("lon")),
        "drone_alt": _f(drone.get("alt")),
        "drone_heading": _f(drone.get("heading")),
        "image_key": d.get("image_key") or None,
        "late": bool(d.get("late", False)),
    }
    stmt = (pg_insert(Detection).values(**values, geom=point(lon, lat))
            .on_conflict_do_nothing(index_elements=["id"])
            .returning(Detection.id, Detection.received_at))
    row = session.execute(stmt).first()
    if row is None:
        if values["mission_id"] is not None:
            session.execute(update(Mission).where(Mission.id == values["mission_id"])
                            .values(duplicates_ignored=Mission.duplicates_ignored + 1))
        return False, values
    values["received_at"] = row.received_at
    return True, values


class Ingestor:
    def __init__(self, session_factory: sessionmaker, emit: Callable[[dict], None], store_every_s: float = 2.0):
        self.sf = session_factory
        self.emit = emit
        self.store_every_s = store_every_s
        self._last_store: dict[str, float] = {}
        self._last_mode: dict[str, str | None] = {}
        self._lock = threading.Lock()
        self.pending_cmds: dict[str, dict] = {}  # cmd_id -> {"cmd", "mission_id", "drone_id"}
        self.publish_cmd: Callable[[str, dict], None] | None = None   # wired to mqtt_service.send_cmd
        self.on_finished: Callable[[uuid.UUID], Any] | None = None    # wired to calibration.record

    def send_cmd(self, drone_id: str, payload: dict, mission_id: str | None) -> dict:
        """Publish a command on drones/{id}/cmd and remember it so its ack can drive the mission status."""
        cmd_id = str(uuid.uuid4())
        payload = {**payload, "mission_id": mission_id, "cmd_id": cmd_id}
        self.pending_cmds[cmd_id] = {"cmd": payload["cmd"], "mission_id": mission_id, "drone_id": drone_id}
        try:
            assert self.publish_cmd is not None, "MQTT not wired"
            self.publish_cmd(drone_id, payload)
        except Exception:
            self.pending_cmds.pop(cmd_id, None)
            raise
        return {"cmd_id": cmd_id, "sent": payload}

    # ------------------------------------------------------------------ dispatch
    def handle(self, drone_id: str, kind: str, raw: bytes) -> None:
        if not raw:
            return  # cleared retained message
        try:
            data = json.loads(raw)
        except ValueError:
            log.warning("non-JSON payload on drones/%s/%s", drone_id, kind)
            return
        handler = getattr(self, f"on_{kind}", None)
        if handler is None:
            return
        with self._lock:  # one message at a time (paho delivers sequentially anyway)
            handler(drone_id, data)

    def _drone(self, s: Session, drone_id: str) -> Drone:
        drone = s.get(Drone, drone_id)
        if drone is None:
            drone = Drone(id=drone_id, state="offline", online=False)
            s.add(drone)
            s.flush()
        return drone

    def _mission_event(self, m: Mission) -> None:
        self.emit({"type": "mission", "data": {
            "id": str(m.id), "status": m.status, "drone_id": m.drone_id,
            "started_at": m.started_at, "finished_at": m.finished_at,
            "duplicates_ignored": m.duplicates_ignored}})

    # ------------------------------------------------------------------ telemetry
    def on_telemetry(self, drone_id: str, t: dict) -> None:
        ts = to_dt(t.get("ts"))
        mode = t.get("mode")
        changed_mission: Mission | None = None
        with self.sf() as s, s.begin():
            drone = self._drone(s, drone_id)
            for k in ("lat", "lon", "alt", "heading", "speed", "battery", "progress"):
                if t.get(k) is not None:
                    setattr(drone, k, float(t[k]))
            # optional fields describe the current flight controller: absent = not reported (no stale values)
            for k in ("battery_v", "hdop"):
                setattr(drone, k, _f(t.get(k)))
            for k in ("gps_fix", "sats"):
                v = t.get(k)
                setattr(drone, k, int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None)
            drone.mock = bool(t["mock"]) if "mock" in t else None
            instruction = t.get("instruction")
            drone.instruction = str(instruction)[:300] if instruction else None
            drone.mode = mode
            if drone.last_seen is None or ts >= drone.last_seen:
                drone.last_seen = ts
            if not drone.online:  # telemetry flowing again before the status message
                drone.online = True
                drone.state = "flying" if mode in MODE_TO_STATUS else "online"
            mission_id = drone.mission_id

            epoch = ts.timestamp()
            if epoch - self._last_store.get(drone_id, 0.0) >= self.store_every_s or mode != self._last_mode.get(drone_id):
                self._last_store[drone_id] = epoch
                self._last_mode[drone_id] = mode
                s.add(self._telemetry_row(drone_id, mission_id, t, ts, "live"))

            if mission_id is not None and mode in MODE_TO_STATUS:
                m = s.get(Mission, mission_id)
                new_status = MODE_TO_STATUS[mode]
                if m is not None and m.status in ACTIVE and m.status != new_status:
                    m.status = new_status
                    if new_status == "flying" and m.started_at is None:
                        m.started_at = ts
                    changed_mission = m
        self.emit({"type": "telemetry", "drone_id": drone_id,
                   "data": {**t, "mission_id": str(mission_id) if mission_id else None}})
        if changed_mission is not None:
            self._mission_event(changed_mission)

    @staticmethod
    def _telemetry_row(drone_id: str, mission_id: uuid.UUID | None, t: dict, ts: datetime, source: str) -> Telemetry:
        lat, lon = float(t["lat"]), float(t["lon"])
        return Telemetry(drone_id=drone_id, mission_id=mission_id, ts=ts, geom=f"SRID=4326;POINT({lon} {lat})",
                         lat=lat, lon=lon, alt=_f(t.get("alt")), heading=_f(t.get("heading")),
                         speed=_f(t.get("speed")), battery=_f(t.get("battery")),
                         progress=_f(t.get("progress")), mode=t.get("mode"), battery_v=_f(t.get("battery_v")),
                         source=source)

    def on_track(self, drone_id: str, payload: dict) -> None:
        try:
            points = decode_track(payload)
        except Exception as exc:  # noqa: BLE001
            log.warning("bad track batch from %s: %s", drone_id, exc)
            return
        if not points:
            return
        with self.sf() as s, s.begin():
            drone = self._drone(s, drone_id)
            mission_id = parse_uuid(payload.get("mission_id")) or drone.mission_id
            last = 0.0
            for p in points:
                ts = to_dt(p.get("ts"))
                if ts.timestamp() - last >= self.store_every_s:
                    last = ts.timestamp()
                    s.add(self._telemetry_row(drone_id, mission_id, p, ts, "track"))
        log.info("track batch from %s: %d points recorded offline", drone_id, len(points))
        self.emit({"type": "track", "drone_id": drone_id, "data": {
            "mission_id": str(mission_id) if mission_id else None,
            "points": [[p.get("ts"), p["lat"], p["lon"], p.get("alt"), p.get("mode")] for p in points]}})

    # ------------------------------------------------------------------ detections
    def on_detections(self, drone_id: str, d: dict) -> None:
        try:
            with self.sf() as s, s.begin():
                inserted, values = insert_detection(s, drone_id, d)
        except (KeyError, ValueError, TypeError) as exc:
            log.warning("invalid detection from %s: %s", drone_id, exc)
            return
        if inserted:
            self.emit({"type": "detection", "drone_id": drone_id, "data": detection_dict(values)})
        else:
            log.info("duplicate detection %s (seq %s) from %s ignored", values["id"], values["seq"], drone_id)
            self.emit({"type": "duplicate", "drone_id": drone_id, "data": {
                "id": str(values["id"]), "seq": values["seq"],
                "mission_id": str(values["mission_id"]) if values["mission_id"] else None}})

    # ------------------------------------------------------------------ status / ack
    def on_status(self, drone_id: str, st: dict) -> None:
        state = str(st.get("state") or "offline")
        mid = parse_uuid(st.get("mission_id"))
        changed: Mission | None = None
        now = datetime.now(timezone.utc)
        with self.sf() as s, s.begin():
            drone = self._drone(s, drone_id)
            drone.state = state
            drone.online = state != "offline"
            drone.last_status_at = now
            if mid is not None:
                drone.mission_id = mid
            m = s.get(Mission, drone.mission_id) if drone.mission_id else None
            if m is not None and m.status not in TERMINAL:
                if state == "flying" and m.status in ("sent", "ready"):
                    m.status = "flying"
                    m.started_at = m.started_at or now
                    changed = m
                elif state == "done" and m.started_at is not None:
                    # the drone states its own result when it can (optional field); otherwise judge by progress
                    result = st.get("result")
                    if result in ("done", "incomplete", "aborted"):
                        m.status = result
                    else:
                        m.status = "done" if (drone.progress or 0.0) >= 0.99 else "incomplete"
                    m.finished_at = now
                    changed = m
            elif m is not None and m.status == "aborted" and state == "done" and m.finished_at is None:
                m.finished_at = now
                changed = m
            payload = {"state": state, "online": drone.online,
                       "mission_id": str(drone.mission_id) if drone.mission_id else None,
                       "last_seen": drone.last_seen}
        self.emit({"type": "status", "drone_id": drone_id, "data": payload})
        if changed is not None:
            self._mission_event(changed)
            if changed.status == "done" and self.on_finished is not None:
                try:
                    self.on_finished(changed.id)
                except Exception:  # noqa: BLE001  (calibration must never break the ingest)
                    log.exception("calibration of mission %s failed", changed.id)

    def on_ack(self, drone_id: str, a: dict) -> None:
        ref = str(a.get("ref") or "")
        ok = bool(a.get("ok"))
        cmd = self.pending_cmds.pop(ref, None)
        changed: Mission | None = None
        autostart: str | None = None
        with self.sf() as s, s.begin():
            if cmd is not None:
                mid = parse_uuid(cmd.get("mission_id"))
                m = s.get(Mission, mid) if mid else None
                if ok and m is not None and m.status not in TERMINAL:
                    if cmd["cmd"] == "abort":
                        m.status = "aborted"
                        changed = m
                    elif cmd["cmd"] == "return_home":
                        m.status = "returning"
                        changed = m
            else:
                mid = parse_uuid(ref)
                m = s.get(Mission, mid) if mid else None
                if m is not None and m.status == "sent":
                    m.status = "ready" if ok else "rejected"
                    changed = m
                    if ok and m.autostart:          # a scheduled mission starts as soon as the drone has it
                        autostart = str(m.id)
        self.emit({"type": "ack", "drone_id": drone_id, "data": {
            **a, "cmd": cmd["cmd"] if cmd else ("mission" if changed is not None or parse_uuid(ref) else None)}})
        if changed is not None:
            self._mission_event(changed)
        if autostart:
            try:
                self.send_cmd(drone_id, {"cmd": "start"}, autostart)
                log.info("scheduled mission %s acked by %s: start sent", autostart, drone_id)
            except Exception as exc:  # noqa: BLE001
                log.warning("could not start scheduled mission %s: %s", autostart, exc)
