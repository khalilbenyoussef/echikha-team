"""MAVSDK-Python flight controller for ArduPilot (STUB - untested on hardware, see drone_agent/README.md).

Same interface as SimFlight, so the agent, outbox, failsafe and MQTT contract stay unchanged.
MAVSDK is asyncio-based; we run its event loop in a background thread and cache telemetry.

    FLIGHT=mavsdk MAVSDK_ADDRESS=serial:///dev/ttyTHS1:921600 python -m agent
    (SITL: MAVSDK_ADDRESS=udp://:14540)
"""
from __future__ import annotations

import asyncio
import logging
import threading
from typing import Dict, List

from .base import AUTO, HOLD, LAND, LANDED, RTL, TAKEOFF, FlightController, VehicleState

log = logging.getLogger("agent.mavsdk")


class MavsdkFlight(FlightController):
    def __init__(self, address: str):
        from mavsdk import System  # pip install mavsdk (bundles mavsdk_server for aarch64)

        self.address = address
        self.drone = System()
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self.loop.run_forever, name="mavsdk", daemon=True)
        self._st = VehicleState(0.0, 0.0, 0.0, 0.0, 0.0, 100.0, LANDED, False, 0.0, 0, 0.0, False)
        self._total_items = 0
        self._altitude = 30.0
        self._speed = 8.0

    def _run(self, coro, timeout: float = 30.0):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    # ------------------------------------------------------------------ connection + telemetry
    def start(self) -> None:
        self._thread.start()
        self._run(self._connect(), timeout=120)

    async def _connect(self):
        await self.drone.connect(system_address=self.address)
        async for s in self.drone.core.connection_state():
            if s.is_connected:
                log.info("autopilot connected on %s", self.address)
                break
        async for h in self.drone.telemetry.health():
            if h.is_global_position_ok and h.is_home_position_ok:
                break
        for coro in (self._watch_position(), self._watch_heading(), self._watch_battery(),
                     self._watch_mode(), self._watch_progress(), self._watch_velocity(), self._watch_in_air()):
            asyncio.ensure_future(coro)

    async def _watch_position(self):
        async for p in self.drone.telemetry.position():
            self._st.lat, self._st.lon, self._st.alt = p.latitude_deg, p.longitude_deg, p.relative_altitude_m

    async def _watch_heading(self):
        async for h in self.drone.telemetry.heading():
            self._st.heading = h.heading_deg

    async def _watch_velocity(self):
        async for v in self.drone.telemetry.velocity_ned():
            self._st.speed = (v.north_m_s ** 2 + v.east_m_s ** 2) ** 0.5

    async def _watch_battery(self):
        async for b in self.drone.telemetry.battery():
            self._st.battery = b.remaining_percent * (100.0 if b.remaining_percent <= 1.0 else 1.0)

    async def _watch_in_air(self):
        async for a in self.drone.telemetry.in_air():
            self._st.in_air = a

    async def _watch_mode(self):
        from mavsdk.telemetry import FlightMode

        mapping = {FlightMode.TAKEOFF: TAKEOFF, FlightMode.MISSION: AUTO, FlightMode.HOLD: HOLD,
                   FlightMode.RETURN_TO_LAUNCH: RTL, FlightMode.LAND: LAND}
        async for m in self.drone.telemetry.flight_mode():
            self._st.mode = mapping.get(m, LANDED if not self._st.in_air else str(m.name))

    async def _watch_progress(self):
        async for p in self.drone.mission.mission_progress():
            self._st.wp_index = p.current
            self._st.progress = p.current / p.total if p.total else 0.0
            self._st.mission_complete = p.total > 0 and p.current >= p.total

    def state(self) -> VehicleState:
        return self._st

    # ------------------------------------------------------------------ commands
    def upload_mission(self, waypoints: List[Dict[str, float]], altitude_m: float, speed_ms: float) -> None:
        from mavsdk.mission import MissionItem, MissionPlan

        items = [MissionItem(w["lat"], w["lon"], altitude_m, speed_ms, True, float("nan"), float("nan"),
                             MissionItem.CameraAction.NONE, float("nan"), float("nan"), float("nan"),
                             float("nan"), float("nan"), MissionItem.VehicleAction.NONE)
                 for w in waypoints]
        self._total_items, self._altitude, self._speed = len(items), altitude_m, speed_ms
        self._run(self.drone.mission.set_return_to_launch_after_mission(True))
        self._run(self.drone.mission.upload_mission(MissionPlan(items)))

    def start_mission(self) -> None:
        async def go():
            await self.drone.action.arm()
            await self.drone.mission.start_mission()
        self._run(go())

    def pause(self) -> None:
        self._run(self.drone.mission.pause_mission())

    def resume(self) -> None:
        self._run(self.drone.mission.start_mission())

    def return_home(self) -> None:
        self._run(self.drone.action.return_to_launch())

    def land(self) -> None:
        self._run(self.drone.action.land())

    def stop(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
