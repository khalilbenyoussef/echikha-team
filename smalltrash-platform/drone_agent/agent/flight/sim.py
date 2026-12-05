"""Kinematic multirotor simulator: take-off, waypoint following with acceleration and yaw-rate limits,
hold, return-to-launch, landing and battery drain.

Without a drone model the pack drains linearly (ENDURANCE_S, like the backend planner's rough estimate). With the
mission's `drone_model` block it draws the model's power: take-off / landing energy over the climb / descent, the
cruise-power table at the current ground speed (hover power when slow or holding), on the usable part of the
pack, and reports the pack voltage through the model's SoC curve, so the simulated battery behaves like the real
model and the backend's calibration (predicted vs measured Wh) works on simulated flights too."""
from __future__ import annotations

import math
from typing import Dict, List, Optional

from ..battery import voltage_from_soc
from ..geo import bearing_deg, distance_m, offset
from .base import AUTO, HOLD, LAND, LANDED, RTL, TAKEOFF, FlightController, VehicleState

ENDURANCE_S = 1500.0   # identical to backend/app/planner.py
CLIMB_RATE = 3.0       # m/s
DESCENT_RATE = 2.0     # m/s
ACCEL = 2.5            # m/s^2
YAW_RATE = 90.0        # deg/s
ARRIVE_M = 0.5


def interp(points, x: float) -> float:
    pts = sorted((float(a), float(b)) for a, b in points)
    if x <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return pts[-1][1]


class SimFlight(FlightController):
    def __init__(self, home_lat: float, home_lon: float, battery_start: float = 100.0):
        self.home = (home_lat, home_lon)
        self.lat, self.lon = home_lat, home_lon
        self.alt = 0.0
        self.heading = 0.0
        self.speed = 0.0
        self.battery_start = battery_start
        self.battery = battery_start
        self.mode = LANDED
        self.waypoints: List[Dict[str, float]] = []
        self.mission_alt = 30.0
        self.cruise = 8.0
        self.wp = 0
        self.odometer = 0.0
        self.mission_complete = False
        self._resume_mode = AUTO
        self._cum: List[float] = [0.0]
        self._total = 0.0
        self.model: Optional[Dict] = None
        self._usable_wh = 0.0

    def set_drone_model(self, model: Dict) -> None:
        try:
            usable = float(model["capacity_mah"]) / 1000.0 * float(model["nominal_v"]) *                 float(model.get("usable_pct") or 100.0) / 100.0
            hover = float(model["hover_power_w"])
            interp(model.get("cruise_power") or [[0, hover]], 1.0)
        except (KeyError, TypeError, ValueError, IndexError):
            return          # incomplete model: keep the linear drain
        if usable > 0:
            self.model, self._usable_wh = dict(model), usable

    def power_w(self) -> float:
        """Electrical power drawn now by the modelled airframe."""
        m = self.model or {}
        hover = float(m.get("hover_power_w") or 0.0)
        if self.mode == TAKEOFF and float(m.get("takeoff_climb_wh") or 0) > 0:
            return float(m["takeoff_climb_wh"]) * 3600.0 / max(self.mission_alt / CLIMB_RATE, 1.0)
        if self.mode == LAND and float(m.get("landing_wh") or 0) > 0:
            return float(m["landing_wh"]) * 3600.0 / max(self.mission_alt / DESCENT_RATE, 1.0)
        if self.mode in (AUTO, RTL):
            return interp(m.get("cruise_power") or [[0, hover]], self.speed)
        return hover

    # ------------------------------------------------------------------ commands
    def upload_mission(self, waypoints, altitude_m, speed_ms):
        self.waypoints = [dict(w) for w in waypoints]
        self.mission_alt, self.cruise = float(altitude_m), float(speed_ms)
        self.wp, self.mission_complete = 0, False
        self._cum = [0.0]
        for a, b in zip(self.waypoints, self.waypoints[1:]):
            self._cum.append(self._cum[-1] + distance_m(a["lat"], a["lon"], b["lat"], b["lon"]))
        self._total = self._cum[-1] or 1.0

    def set_home(self, lat, lon):
        if self.mode == LANDED:
            self.home = (lat, lon)
            self.lat, self.lon = lat, lon

    def start_mission(self):
        if self.mode == LANDED and self.waypoints:
            self.wp, self.odometer, self.mission_complete = 0, 0.0, False
            self.home = (self.lat, self.lon)
            self.battery = self.battery_start   # the crew fits a charged pack before every take-off
            self.mode = TAKEOFF
        elif self.mode == HOLD:
            self.resume()

    def pause(self):
        if self.mode in (TAKEOFF, AUTO, RTL):
            self._resume_mode = self.mode
            self.mode = HOLD

    def resume(self):
        if self.mode == HOLD:
            self.mode = self._resume_mode

    def return_home(self):
        if self.mode in (TAKEOFF, AUTO, HOLD):
            self.mode = RTL

    def land(self):
        if self.mode != LANDED:
            self.mode = LAND

    # ------------------------------------------------------------------ physics
    def _fly_to(self, lat: float, lon: float, dt: float, cruise: float) -> bool:
        d = distance_m(self.lat, self.lon, lat, lon)
        if d < ARRIVE_M:
            self.lat, self.lon = lat, lon
            return True
        brg = bearing_deg(self.lat, self.lon, lat, lon)
        diff = (brg - self.heading + 540.0) % 360.0 - 180.0
        self.heading = (self.heading + max(-YAW_RATE * dt, min(YAW_RATE * dt, diff))) % 360.0
        # brake before the waypoint (line ends of the lawnmower), accelerate otherwise
        v_target = max(1.0, min(cruise, math.sqrt(2.0 * ACCEL * d)))
        if abs(diff) > 45.0:  # turn mostly on the spot
            v_target = min(v_target, 1.5)
        dv = max(-2 * ACCEL * dt, min(ACCEL * dt, v_target - self.speed))
        self.speed = max(0.0, self.speed + dv)
        step = min(self.speed * dt, d)
        rad = math.radians(brg)
        self.lat, self.lon = offset(self.lat, self.lon, step * math.cos(rad), step * math.sin(rad))
        self.odometer += step
        if d - step < ARRIVE_M:
            self.lat, self.lon = lat, lon
            return True
        return False

    def update(self, dt: float) -> None:
        if dt <= 0:
            return
        if self.mode == TAKEOFF:
            self.speed = 0.0
            self.alt = min(self.mission_alt, self.alt + CLIMB_RATE * dt)
            if self.alt >= self.mission_alt - 0.05:
                self.mode = AUTO
        elif self.mode == AUTO:
            if self.wp >= len(self.waypoints):
                self.mission_complete = True
                self.mode = RTL
            else:
                w = self.waypoints[self.wp]
                if self._fly_to(w["lat"], w["lon"], dt, self.cruise):
                    self.wp += 1
                    if self.wp >= len(self.waypoints):
                        self.mission_complete = True
                        self.mode = RTL
        elif self.mode == HOLD:
            self.speed = max(0.0, self.speed - 3 * ACCEL * dt)
        elif self.mode == RTL:
            if self.alt < self.mission_alt:
                self.alt = min(self.mission_alt, self.alt + CLIMB_RATE * dt)
            if self._fly_to(self.home[0], self.home[1], dt, self.cruise):
                self.mode = LAND
        elif self.mode == LAND:
            self.speed = max(0.0, self.speed - 2 * ACCEL * dt)
            self.alt = max(0.0, self.alt - DESCENT_RATE * dt)
            if self.alt <= 0.0:
                self.mode, self.speed = LANDED, 0.0
        if self.mode != LANDED:
            if self.model:
                self.battery = max(0.0, self.battery - self.power_w() * dt / 3600.0 / self._usable_wh * 100.0)
            else:
                self.battery = max(0.0, self.battery - 100.0 / ENDURANCE_S * dt)

    # ------------------------------------------------------------------ state
    def _progress(self) -> float:
        if self.mission_complete:
            return 1.0
        if self.wp == 0 or not self.waypoints:
            return 0.0
        if self.wp >= len(self.waypoints):
            return 1.0
        w = self.waypoints[self.wp]
        done = self._cum[self.wp] - distance_m(self.lat, self.lon, w["lat"], w["lon"])
        return max(0.0, min(1.0, done / self._total))

    def state(self) -> VehicleState:
        volts = (round(voltage_from_soc(self.battery, int(self.model.get("cells") or 4), self.model.get("soc_curve")), 2)
                 if self.model else None)
        return VehicleState(self.lat, self.lon, self.alt, self.heading, self.speed, self.battery, self.mode,
                            self.mode != LANDED, self._progress(), self.wp, self.odometer, self.mission_complete,
                            battery_v=volts)

    def snapshot(self) -> dict:
        return {k: getattr(self, k) for k in ("lat", "lon", "alt", "heading", "speed", "battery", "mode", "wp",
                                              "odometer", "mission_complete", "home", "_resume_mode")}

    def restore(self, snap: dict) -> None:
        for k, v in snap.items():
            if hasattr(self, k):
                setattr(self, k, tuple(v) if k == "home" else v)
