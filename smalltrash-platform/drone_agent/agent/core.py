"""DroneAgent: the on-board process (simulator today, Jetson Nano tomorrow).

Threads:
  main        10 Hz control loop: commands, flight update, failsafe, capture trigger, telemetry, status
  mqtt-link   paho network loop + reconnection (link.py)
  sender      outbox -> MQTT (sender.py)
  detector    frames -> YOLO -> GPS -> image crop -> outbox

The control loop never waits on the network: missions are stored locally and every message goes to the
SQLite outbox first, so the flight continues identically with or without a link.
"""
from __future__ import annotations

import json
import logging
import math
import os
import queue
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Optional

from .camera import DatasetCamera, Frame, OpenCVCamera
from .config import Config
from .detector import build_detector, crop_jpeg
from .failsafe import Failsafe
from .flight import make_flight
from .flight.base import AUTO, HOLD, LANDED, RTL, TAKEOFF, VehicleState  # noqa: F401
from .geo import Geofence, distance_m, gsd_m_per_px, pixel_to_gps
from .link import MqttLink
from .mission import FINISHED, Mission, MissionError, MissionStore
from .outbox import Outbox
from .sender import Sender
from .uploader import ImageUploader

log = logging.getLogger("agent")


@dataclass
class CaptureJob:
    frame: Frame
    mission_id: str
    ts: float
    lat: float
    lon: float
    alt: float
    heading: Optional[float]   # None: unknown -> detections are geotagged at the rig position
    offline: bool


class DroneAgent:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        os.makedirs(cfg.data_dir, exist_ok=True)
        self.images_dir = os.path.join(cfg.data_dir, "images")
        os.makedirs(self.images_dir, exist_ok=True)
        db_path = os.path.join(cfg.data_dir, "agent.db")
        self.outbox = Outbox(db_path)
        self.store = MissionStore(db_path)

        self.flight = make_flight(cfg)
        self.camera = (OpenCVCamera(cfg.camera_source, cfg.camera_width, cfg.camera_height) if cfg.camera == "opencv"
                       else DatasetCamera(cfg.dataset_dir, cfg.frame_width_px, cfg.frame_height_px))
        # camera geometry for GSD / box -> GPS: CAMERA_HFOV_DEG (webcams) or sensor width + focal length
        if cfg.camera_hfov_deg > 0:
            self._sensor_w, self._focal = 2.0 * math.tan(math.radians(cfg.camera_hfov_deg) / 2.0), 1.0
        else:
            self._sensor_w, self._focal = cfg.sensor_width_mm, cfg.focal_mm
        self.detector = build_detector(cfg.detector, cfg.model_path, cfg.onnx_path, cfg.conf_threshold)
        self.failsafe = Failsafe(cfg.battery_rtl_pct)

        self.inbox: "queue.Queue[tuple]" = queue.Queue()
        self.captures: "queue.Queue[CaptureJob]" = queue.Queue(maxsize=16)
        self.link = MqttLink(cfg, on_message=lambda t, p: self.inbox.put((t, p)),
                             on_connected=self._on_connected,
                             on_puback=lambda mid: self.sender.on_puback(mid),
                             on_disconnected=lambda: self.sender.on_disconnected())
        self.uploader = ImageUploader(cfg, self.link)
        self.sender = Sender(self.outbox, self.link, self.uploader, cfg.topic("track"),
                             mission_id_fn=lambda: self.mission.mission_id if self.mission else None,
                             duplicate_on_reconnect=cfg.sim_duplicate_on_reconnect if cfg.simulated else 0)

        self.mission: Optional[Mission] = None
        self.mission_status: Optional[str] = None     # loaded | flying | done | aborted | incomplete
        self._end_reason: Optional[str] = None        # set by return_home / abort / failsafe
        self._last_capture_odo: Optional[float] = None
        self._last_capture_ts = 0.0
        self._last_status: Optional[tuple] = None
        self._stop = threading.Event()

    # ================================================================== lifecycle
    def run(self) -> None:
        log.info("agent %s starting (simulated=%s, flight=%s, detector=%s)", self.cfg.drone_id, self.cfg.simulated,
                 self.cfg.flight, getattr(self.detector, "name", "?"))
        self.flight.start()
        self._restore()
        self.link.start()
        self.sender.start()
        threading.Thread(target=self._detection_worker, name="detector", daemon=True).start()

        period = 0.1
        next_tel = next_snap = next_prune = 0.0
        last = time.time()
        while not self._stop.is_set():
            now = time.time()
            dt, last = now - last, now
            self._drain_inbox()
            self.flight.update(dt * self.cfg.sim_speedup)
            st = self.flight.state()
            self._apply_failsafe(st)
            self._maybe_capture(st)
            self._check_mission_end(st)
            if now >= next_tel:
                next_tel = now + 1.0 / self.cfg.telemetry_hz
                self._telemetry(st)
            self._publish_status(st)
            if now >= next_snap:
                next_snap = now + 1.0
                snap = self.flight.snapshot()
                if snap is not None and self.mission:
                    self.store.put("flight", {"mission_id": self.mission.mission_id, **snap})
            if now >= next_prune:
                next_prune = now + 60.0
                self.outbox.prune()
            time.sleep(max(0.0, period - (time.time() - now)))

    def stop(self) -> None:
        self._stop.set()
        self.sender.stop()
        self.link.stop()
        self.flight.stop()

    def _restore(self) -> None:
        cur = self.store.current()
        if not cur:
            return
        m, status = cur
        self._load_mission(m, status)
        snap = self.store.get("flight")
        if status == "flying" and snap and snap.get("mission_id") == m.mission_id:
            snap.pop("mission_id", None)
            self.flight.restore(snap)
            log.info("resumed mission %s from the on-board store (mode %s)", m.mission_id, snap.get("mode"))
        else:
            log.info("mission %s restored from the on-board store (%s)", m.mission_id, status)

    # ================================================================== link callbacks
    def _on_connected(self, first: bool) -> None:
        self._last_status = None   # republish the retained status
        self.sender.on_connected(first)

    def _ack(self, ref: str, ok: bool, msg: str) -> None:
        (log.info if ok else log.warning)("ack %s ok=%s %s", ref, ok, msg)
        self.link.publish(self.cfg.topic("ack"), {"ref": ref, "ok": ok, "msg": msg}, qos=1)

    def _publish_status(self, st: VehicleState) -> None:
        if st.in_air:
            state = "flying"
        elif self.mission_status in FINISHED:
            state = "done"
        else:
            state = "online"
        mid = self.mission.mission_id if self.mission else None
        payload = {"state": state, "mission_id": mid}
        if state == "done":
            payload["result"] = self.mission_status     # optional: done | incomplete | aborted (docs/mqtt.md)
        key = (state, mid, payload.get("result"))
        if key == self._last_status or not self.link.connected:
            return
        if self.link.publish(self.cfg.topic("status"), payload, qos=1, retain=True):
            self._last_status = key
            log.info("status -> %s (mission %s)", state, mid)

    # ================================================================== inbound
    def _drain_inbox(self) -> None:
        while True:
            try:
                topic, payload = self.inbox.get_nowait()
            except queue.Empty:
                return
            try:
                if topic.endswith("/mission"):
                    self._handle_mission(payload)
                elif topic.endswith("/cmd"):
                    self._handle_cmd(json.loads(payload))
            except Exception:  # noqa: BLE001
                log.exception("failed to handle %s", topic)

    def _load_mission(self, m: Mission, status: str) -> None:
        self.mission, self.mission_status, self._end_reason = m, status, None
        if m.drone_model:
            self.flight.set_drone_model(m.drone_model)
        self.flight.upload_mission(m.waypoints, m.altitude_m, m.speed_ms)
        first = m.waypoints[0]
        st = self.flight.state()
        if self.cfg.simulated and not st.in_air and distance_m(st.lat, st.lon, first["lat"], first["lon"]) > 2000:
            self.flight.set_home(first["lat"], first["lon"])   # simulator convenience: "drive" to the site
        self.failsafe.reset(Geofence(m.polygon_ring(), self.cfg.geofence_buffer_m))
        self.link.set_last_will(m.mission_id)

    def _handle_mission(self, raw: bytes) -> None:
        if not raw:
            return  # retained mission cleared by the backend
        d: Dict[str, Any] = {}
        try:
            d = json.loads(raw)
            m = Mission.from_payload(d)
        except (ValueError, MissionError) as exc:
            self._ack(str(d.get("mission_id", "?")), False, "rejected: {}".format(exc))
            return
        if self.mission and m.mission_id == self.mission.mission_id:
            return  # retained copy redelivered after a reconnect
        if self.store.status(m.mission_id) in FINISHED:
            return  # flown earlier (retained message still on the broker)
        st = self.flight.state()
        if st.in_air:
            self._ack(m.mission_id, False, "busy: flying mission {}".format(self.mission.mission_id if self.mission else "?"))
            return
        self.store.save(m, "loaded")
        self._load_mission(m, "loaded")
        self._ack(m.mission_id, True, "mission stored on board: {} waypoints, {:.0f} m alt, {:.1f} m/s".format(
            len(m.waypoints), m.altitude_m, m.speed_ms))

    def _handle_cmd(self, d: Dict[str, Any]) -> None:
        cmd = d.get("cmd")
        ref = str(d.get("cmd_id") or cmd)
        mid = d.get("mission_id")
        st = self.flight.state()
        ok, msg = True, ""
        if cmd == "start":
            if not self.mission:
                ok, msg = False, "no mission on board"
            elif mid and mid != self.mission.mission_id:
                ok, msg = False, "mission mismatch (on board: {})".format(self.mission.mission_id)
            elif self.mission_status in FINISHED:
                ok, msg = False, "mission already {}".format(self.mission_status)
            elif st.mode == HOLD:
                self.flight.resume()
                msg = "resumed"
            elif st.in_air:
                ok, msg = False, "already flying"
            else:
                self.camera.reseed(uuid.UUID(self.mission.mission_id).int % (2 ** 32) if _is_uuid(self.mission.mission_id) else 0)
                self._last_capture_odo = None
                self.failsafe.reset(Geofence(self.mission.polygon_ring(), self.cfg.geofence_buffer_m))
                self.flight.start_mission()
                self.mission_status = "flying"
                self.store.set_status(self.mission.mission_id, "flying")
                msg = "taking off to {:.0f} m".format(self.mission.altitude_m)
        elif cmd == "pause":
            if st.mode in (TAKEOFF, AUTO, RTL):
                self.flight.pause()
                msg = "holding position"
            else:
                ok, msg = False, "nothing to pause (mode {})".format(st.mode)
        elif cmd == "resume":
            if st.mode == HOLD:
                self.flight.resume()
                msg = "mission resumed"
            else:
                ok, msg = False, "not paused (mode {})".format(st.mode)
        elif cmd == "return_home":
            if st.in_air:
                self.flight.return_home()
                self._end_reason = self._end_reason or "incomplete"
                msg = "returning to launch"
            else:
                ok, msg = False, "already on the ground"
        elif cmd == "abort":
            if st.in_air:
                self.flight.land()
                self._end_reason = "aborted"
                msg = "mission aborted: landing in place"
            elif self.mission and self.mission_status == "loaded":
                self._finish("aborted")
                msg = "mission cancelled"
            else:
                ok, msg = False, "nothing to abort"
        elif cmd == "sim_network_loss":
            if not (self.cfg.simulated or self.cfg.demo_kill_switch):
                ok, msg = False, "refused: not a simulator (SIMULATED=false, DEMO_KILL_SWITCH=false)"
            else:
                seconds = max(1.0, min(600.0, float(d.get("seconds", 30))))
                msg = "dropping the data link for {:.0f} s".format(seconds)
                threading.Timer(0.5, self.link.kill, args=(seconds,)).start()  # let the ack leave first
        else:
            ok, msg = False, "unknown command {}".format(cmd)
        self._ack(ref, ok, msg)

    # ================================================================== flight supervision
    def _apply_failsafe(self, st: VehicleState) -> None:
        decision = self.failsafe.evaluate(st, self.link.connected)
        if decision:
            action, reason = decision
            log.warning("FAILSAFE %s: %s", action, reason)
            self.flight.notify("failsafe", reason)
            self.flight.return_home()
            self._end_reason = self._end_reason or "incomplete"

    def _check_mission_end(self, st: VehicleState) -> None:
        if self.mission_status != "flying" or st.mode != LANDED:
            return
        if self._end_reason == "aborted":
            self._finish("aborted")
        elif st.mission_complete:
            self._finish("done")
        else:
            self._finish("incomplete")

    def _finish(self, status: str) -> None:
        self.mission_status = status
        if self.mission:
            self.store.set_status(self.mission.mission_id, status)
            log.info("mission %s finished: %s (outbox: %s)", self.mission.mission_id, status,
                     self.outbox.stats(self.mission.mission_id)["detection"])

    # ================================================================== perception
    def _maybe_capture(self, st: VehicleState) -> None:
        if self.mission_status != "flying" or st.mode != AUTO or st.wp_index < 1 or not self.mission:
            return
        if st.gps_fix is not None and st.gps_fix < 2:
            return  # no position to geotag with (rig indoors without MOCK)
        if self._last_capture_odo is None:
            self._last_capture_odo = st.odometer_m - self.cfg.capture_every_m
        now = time.time()
        by_distance = st.odometer_m - self._last_capture_odo >= self.cfg.capture_every_m
        by_time = self.cfg.capture_every_s > 0 and now - self._last_capture_ts >= self.cfg.capture_every_s
        if not (by_distance or by_time):
            return
        self._last_capture_odo = st.odometer_m
        self._last_capture_ts = now
        frame = self.camera.capture()
        if frame is None:
            return
        job = CaptureJob(frame, self.mission.mission_id, time.time(), st.lat, st.lon, st.alt, st.heading,
                         offline=not self.link.connected)
        try:
            self.captures.put_nowait(job)
        except queue.Full:
            log.warning("detector busy: frame dropped")

    def _detection_worker(self) -> None:
        cfg = self.cfg
        while not self._stop.is_set():
            job = self.captures.get()
            try:
                boxes = self.detector.detect(job.frame)
            except Exception:  # noqa: BLE001
                log.exception("detector crashed on a frame")
                continue
            f = job.frame
            gsd = gsd_m_per_px(job.alt, self._sensor_w, self._focal, f.frame_w)
            for b in boxes:
                cx = f.offset_px[0] + (b.x1 + b.x2) / 2.0
                cy = f.offset_px[1] + (b.y1 + b.y2) / 2.0
                if job.heading is None:   # orientation unknown: geotag at the camera position
                    lat, lon = job.lat, job.lon
                else:
                    lat, lon = pixel_to_gps(job.lat, job.lon, job.alt, job.heading, cx, cy, f.frame_w, f.frame_h,
                                            self._sensor_w, self._focal)
                det_id = str(uuid.uuid4())
                key = "{}/{}/{}.jpg".format(cfg.drone_id, job.mission_id, det_id)
                path = os.path.join(self.images_dir, det_id + ".jpg")
                with open(path, "wb") as fh:
                    fh.write(crop_jpeg(f, b))
                payload = {
                    "id": det_id, "mission_id": job.mission_id, "ts": round(job.ts, 3),
                    "class": b.cls, "confidence": round(b.conf, 3),
                    "lat": round(lat, 7), "lon": round(lon, 7),
                    "size_m": round(max(b.x2 - b.x1, b.y2 - b.y1) * gsd, 2),
                    "drone": {"lat": round(job.lat, 7), "lon": round(job.lon, 7), "alt": round(job.alt, 1),
                              "heading": None if job.heading is None else round(job.heading, 1)},
                    "image_key": key,
                }
                saved = self.outbox.add_detection(cfg.topic("detections"), payload, offline=job.offline,
                                                  mission_id=job.mission_id, image_path=path, image_key=key)
                log.info("detection #%d %s %.2f at %.6f,%.6f%s", saved["seq"], b.cls, b.conf, lat, lon,
                         " (offline, queued)" if job.offline else "")
            if boxes:
                self.sender.wake()
                self.flight.notify("detection")

    # ================================================================== telemetry
    def _telemetry(self, st: VehicleState) -> None:
        t = {"ts": round(time.time(), 2), "lat": round(st.lat, 7), "lon": round(st.lon, 7),
             "alt": round(st.alt, 1), "heading": _r(st.heading, 1), "speed": round(st.speed, 2),
             "battery": _r(st.battery, 1), "progress": round(st.progress, 4), "mode": st.mode}
        # optional fields (contract extension, see docs/mqtt.md): only when the flight controller knows them
        for key, val, nd in (("battery_v", st.battery_v, 2), ("gps_fix", st.gps_fix, None), ("sats", st.sats, None),
                             ("hdop", st.hdop, 1), ("mock", st.mock, None), ("instruction", st.instruction, None)):
            if val is not None:
                t[key] = _r(val, nd) if nd is not None else val
        self.outbox.add_telemetry(self.cfg.topic("telemetry"), t, offline=not self.link.connected,
                                  mission_id=self.mission.mission_id if self.mission else None)
        self.sender.wake()


def _r(v: Optional[float], nd: int) -> Optional[float]:
    """round(), with None for unknown / NaN values (JSON has no NaN)."""
    if v is None or not math.isfinite(v):
        return None
    return round(v, nd)


def _is_uuid(v: str) -> bool:
    try:
        uuid.UUID(v)
        return True
    except ValueError:
        return False
