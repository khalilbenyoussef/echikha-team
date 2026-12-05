"""RigFlight: the jury prototype (ESP32 + NEO-7M + battery divider, carried by an operator).

Same FlightController interface as SimFlight / MavsdkFlight, so the agent, outbox, failsafe and MQTT contract are
unchanged. Position, speed, heading and battery voltage come from the ESP32 serial stream; the "flight" is
operator-guided: the rig is carried along the planned survey lines.

- progress  = projection of the GPS position onto the current path segment (monotonic, never past the next waypoint)
- waypoint  reached within ARRIVE_RADIUS_M, or when the operator walks past the end of the segment close to it
- done      when the last waypoint is reached
- pause / resume / return_home / abort change the mode; `instruction` tells the operator what to do (shown in the UI)
- RIG_MOCK_FOLLOW=true uploads the planned path to the ESP32 MOCK walker (indoor demo without GPS fix)
"""
from __future__ import annotations

import logging
import math
import time
from typing import Dict, List, Optional, Sequence

from ..battery import soc_from_voltage
from ..esp32 import Esp32Link, GpsFix, GpsReceiver
from ..geo import bearing_deg, distance_m, enu
from .base import AUTO, HOLD, LAND, LANDED, RTL, FlightController, VehicleState

log = logging.getLogger("agent.rig")

COMPASS_POINTS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
MIN_STEP_M = 0.3        # GPS jitter below this is not counted in the odometer
MAX_STEP_M = 50.0       # bigger jumps between two fixes are glitches
MOCK_MAX_WP = 64


def compass_point(bearing: float) -> str:
    return COMPASS_POINTS[int((bearing % 360) / 45.0 + 0.5) % 8]


class RigFlight(FlightController):
    def __init__(self, port: str, baud: int = 115200, arrive_radius_m: float = 4.0, camera_height_m: float = 1.5,
                 cells: int = 3, soc_curve: Optional[Sequence[Sequence[float]]] = None, mock_follow: bool = False,
                 walk_speed_ms: float = 1.4, home_lat: float = 0.0, home_lon: float = 0.0,
                 link: Optional[Esp32Link] = None, clock=time.monotonic):
        self.rx = GpsReceiver()
        self.link = link if link is not None else Esp32Link(port, baud, on_message=self._on_message)
        if link is not None:
            link.on_message = self._on_message
        self.arrive_radius_m = arrive_radius_m
        self.camera_height_m = camera_height_m
        self.cells, self.soc_curve = cells, soc_curve
        self.mock_follow, self.walk_speed_ms = mock_follow, walk_speed_ms
        self.clock = clock

        self.lat, self.lon = home_lat, home_lon          # until the first fix
        self.home: Optional[tuple] = None
        self.mode = LANDED
        self.waypoints: List[Dict[str, float]] = []
        self._cum: List[float] = [0.0]
        self._total = 1.0
        self.wp = 0
        self.mission_complete = False
        self.aborted = False
        self.progress_m = 0.0
        self.odometer = 0.0
        self._last_pos: Optional[tuple] = None
        self._resume_mode = AUTO
        self.rtl_reason: Optional[str] = None
        self.battery_v: Optional[float] = None
        self.battery_pct = float("nan")
        self.instruction: Optional[str] = None
        self._fix = GpsFix()

    # ------------------------------------------------------------------ plumbing
    def _on_message(self, d) -> None:
        self.rx.feed(d, self.clock())

    def start(self) -> None:
        self.link.start()

    def stop(self) -> None:
        self.link.stop()

    def set_drone_model(self, model: Dict) -> None:
        self.cells = int(model.get("cells") or self.cells)
        self.soc_curve = model.get("soc_curve") or self.soc_curve

    def notify(self, event: str, detail: str = "") -> None:
        if event == "detection":
            self.link.send("BEEP 150")
            self.link.send("LED blink")
        elif event == "failsafe":
            self.rtl_reason = detail

    def _mock(self, *lines: str) -> None:
        if self.mock_follow:
            for line in lines:
                self.link.send(line)

    def _mock_walk(self, points: Sequence[Sequence[float]]) -> None:
        pts = list(points)[:MOCK_MAX_WP]
        if len(points) > MOCK_MAX_WP:
            log.warning("mock walk truncated to %d waypoints", MOCK_MAX_WP)
        self._mock("MOCK CLEAR", *["MOCK WP {:.7f} {:.7f}".format(la, lo) for la, lo in pts],
                   "MOCK GO {:.2f}".format(self.walk_speed_ms))

    # ------------------------------------------------------------------ commands
    def upload_mission(self, waypoints, altitude_m, speed_ms):
        self.waypoints = [dict(w) for w in waypoints]
        self._cum = [0.0]
        for a, b in zip(self.waypoints, self.waypoints[1:]):
            self._cum.append(self._cum[-1] + distance_m(a["lat"], a["lon"], b["lat"], b["lon"]))
        self._total = self._cum[-1] or 1.0
        self.wp, self.progress_m, self.mission_complete, self.aborted = 0, 0.0, False, False

    def start_mission(self):
        if self.mode == LANDED and self.waypoints:
            self.wp, self.progress_m, self.odometer = 0, 0.0, 0.0
            self.mission_complete, self.aborted, self.rtl_reason = False, False, None
            here = (self.lat, self.lon) if self._fix.has_fix else None
            first = (self.waypoints[0]["lat"], self.waypoints[0]["lon"])
            self.home = here or first
            self._last_pos = here
            self.mode = AUTO
            path = ([here] if here else []) + [(w["lat"], w["lon"]) for w in self.waypoints]
            self._mock_walk(path)
            log.info("rig mission started: %d waypoints, %.0f m to walk", len(self.waypoints), self._total)
        elif self.mode == HOLD:
            self.resume()

    def pause(self):
        if self.mode in (AUTO, RTL):
            self._resume_mode = self.mode
            self.mode = HOLD
            self._mock("MOCK PAUSE")

    def resume(self):
        if self.mode == HOLD:
            self.mode = self._resume_mode
            self._mock("MOCK RESUME")

    def return_home(self):
        if self.mode in (AUTO, HOLD):
            self.mode = RTL
            if self.home:
                self._mock_walk([(self.lat, self.lon), self.home])

    def land(self):
        if self.mode != LANDED:
            self.mode = LANDED
            self.aborted = True
            self._mock("MOCK PAUSE")

    # ------------------------------------------------------------------ guidance
    def update(self, dt: float) -> None:
        fix = self.rx.snapshot(self.clock())
        self._fix = fix
        if fix.vbat is not None:
            self.battery_v = fix.vbat
            self.battery_pct = soc_from_voltage(fix.vbat, self.cells, self.soc_curve)
        if fix.has_fix:
            pos = (fix.lat, fix.lon)
            if self.mode in (AUTO, RTL):
                if self._last_pos is None:
                    self._last_pos = pos
                else:
                    step = distance_m(self._last_pos[0], self._last_pos[1], pos[0], pos[1])
                    if step >= MIN_STEP_M:
                        if step <= MAX_STEP_M:
                            self.odometer += step
                        self._last_pos = pos
            self.lat, self.lon = pos
            if self.mode == AUTO:
                self._advance(pos)
            elif self.mode == RTL and (self.home is None or
                                       distance_m(pos[0], pos[1], self.home[0], self.home[1]) <= self.arrive_radius_m):
                self.mode = LANDED
                log.info("rig back at the start point")
        self.instruction = self._instruction_text(fix)

    def _segment(self, i: int, pos) -> tuple:
        """(along, lateral, length) of pos on segment waypoint[i] -> waypoint[i+1], metres."""
        a, b = self.waypoints[i], self.waypoints[i + 1]
        bx, by = enu(a["lat"], a["lon"], b["lat"], b["lon"])
        px, py = enu(a["lat"], a["lon"], pos[0], pos[1])
        length = math.hypot(bx, by)
        if length < 1e-6:
            return 0.0, math.hypot(px, py), 0.0
        along = (px * bx + py * by) / length
        lateral = abs(px * by - py * bx) / length
        return along, lateral, length

    def _advance(self, pos) -> None:
        n = len(self.waypoints)
        while self.wp < n:
            t = self.waypoints[self.wp]
            reached = distance_m(pos[0], pos[1], t["lat"], t["lon"]) <= self.arrive_radius_m
            if not reached and self.wp >= 1:
                along, lateral, length = self._segment(self.wp - 1, pos)
                reached = along >= length and lateral <= 2 * self.arrive_radius_m   # walked past the end
            if not reached:
                break
            self.wp += 1
            log.info("waypoint %d/%d reached", self.wp, n)
        if self.wp >= n:
            self.progress_m = self._total
            self.mission_complete = True
            self.mode = LANDED
            log.info("rig survey complete")
            return
        if self.wp >= 1:
            along, _, length = self._segment(self.wp - 1, pos)
            here = self._cum[self.wp - 1] + max(0.0, min(length, along))
            self.progress_m = max(self.progress_m, min(here, self._cum[self.wp]))

    def _instruction_text(self, fix: GpsFix) -> Optional[str]:
        if self.mode == LANDED:
            if self.mission_complete:
                return "Survey complete - mission done"
            if self.aborted:
                return "Mission aborted - stop here"
            return None
        prefix = "" if fix.has_fix else "No GPS fix - "
        if self.mode == HOLD:
            return prefix + "Paused - stay where you are"

        def leg(lat: float, lon: float) -> str:
            d = distance_m(self.lat, self.lon, lat, lon)
            b = bearing_deg(self.lat, self.lon, lat, lon)
            return "{:.0f} m, bearing {:.0f}° ({})".format(d, b, compass_point(b))

        if self.mode == RTL:
            reason = (self.rtl_reason + ": ") if self.rtl_reason else ""
            return "{}{}return to start - {}".format(prefix, reason, leg(*self.home) if self.home else "here")
        if self.wp >= len(self.waypoints):
            return None
        t = self.waypoints[self.wp]
        if self.wp == 0:
            what = "walk to the start of line 1"
        elif self.wp % 2 == 1:
            what = "survey line {}: walk to its end".format(self.wp // 2 + 1)
        else:
            what = "cross to the start of line {}".format(self.wp // 2 + 1)
        return "{}{} - {}".format(prefix, what, leg(t["lat"], t["lon"]))

    # ------------------------------------------------------------------ state
    def state(self) -> VehicleState:
        f = self._fix
        in_air = self.mode in (AUTO, HOLD, RTL)
        return VehicleState(
            self.lat, self.lon, self.camera_height_m if f.lat is not None else 0.0,
            f.heading, f.speed or 0.0, self.battery_pct, self.mode, in_air,
            min(1.0, self.progress_m / self._total) if self.waypoints else 0.0,
            self.wp, self.odometer, self.mission_complete,
            battery_v=self.battery_v, gps_fix=f.fix, sats=f.sats, hdop=f.hdop, mock=f.mock,
            instruction=self.instruction)

    def snapshot(self) -> Optional[dict]:
        return {"mode": self.mode, "wp": self.wp, "progress_m": self.progress_m, "odometer": self.odometer,
                "home": list(self.home) if self.home else None, "mission_complete": self.mission_complete,
                "lat": self.lat, "lon": self.lon}

    def restore(self, snap: dict) -> None:
        mode = snap.get("mode", LANDED)
        self.mode = HOLD if mode in (AUTO, RTL) else (LANDED if mode == LAND else mode)   # resume paused
        self._resume_mode = mode if mode in (AUTO, RTL) else AUTO
        self.wp = int(snap.get("wp", 0))
        self.progress_m = float(snap.get("progress_m", 0.0))
        self.odometer = float(snap.get("odometer", 0.0))
        self.home = tuple(snap["home"]) if snap.get("home") else None
        self.mission_complete = bool(snap.get("mission_complete", False))
        self.lat, self.lon = snap.get("lat", self.lat), snap.get("lon", self.lon)
