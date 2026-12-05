"""Flight-controller interface. The agent only talks to this: SimFlight (simulator), RigFlight (ESP32 + Jetson
prototype carried by an operator) and MavsdkFlight (ArduPilot on the real drone)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional

# Modes reported in telemetry (ArduPilot-like names)
LANDED, TAKEOFF, AUTO, HOLD, RTL, LAND = "LANDED", "TAKEOFF", "AUTO", "HOLD", "RTL", "LAND"
AIR_MODES = (TAKEOFF, AUTO, HOLD, RTL, LAND)


@dataclass
class VehicleState:
    lat: float
    lon: float
    alt: float            # metres above take-off point
    heading: Optional[float]   # degrees clockwise from North; None = unknown (rig without compass, standing still)
    speed: float          # ground speed m/s
    battery: float        # %
    mode: str
    in_air: bool
    progress: float       # 0..1 along the survey path
    wp_index: int         # next waypoint (0 = transit to the first one)
    odometer_m: float     # distance flown since take-off
    mission_complete: bool
    # optional extras (sent in telemetry only when set)
    battery_v: Optional[float] = None    # pack voltage
    gps_fix: Optional[int] = None        # 0 none, 2 = 2D, 3 = 3D
    sats: Optional[int] = None
    hdop: Optional[float] = None
    mock: Optional[bool] = None          # position comes from the ESP32 MOCK walker
    instruction: Optional[str] = None    # operator guidance (rig mode)


class FlightController(ABC):
    def start(self) -> None:
        """Connect to the autopilot (no-op for the simulator)."""

    def stop(self) -> None:
        pass

    def update(self, dt: float) -> None:
        """Advance the simulation by dt seconds (real autopilots fly by themselves: no-op)."""

    @abstractmethod
    def state(self) -> VehicleState: ...

    @abstractmethod
    def upload_mission(self, waypoints: List[Dict[str, float]], altitude_m: float, speed_ms: float) -> None: ...

    @abstractmethod
    def start_mission(self) -> None:
        """Arm, take off to the mission altitude and fly the waypoints."""

    @abstractmethod
    def pause(self) -> None: ...

    @abstractmethod
    def resume(self) -> None: ...

    @abstractmethod
    def return_home(self) -> None: ...

    @abstractmethod
    def land(self) -> None: ...

    def notify(self, event: str, detail: str = "") -> None:
        """Agent events: "detection" (rig: beep + LED), "failsafe" (reason of the coming return_home)."""

    def set_drone_model(self, model: Dict) -> None:
        """Battery/consumption model sent with the mission (cells, soc_curve, powers...)."""

    def set_home(self, lat: float, lon: float) -> None:
        """Only meaningful for the simulator (a real drone's home is where it armed)."""

    def snapshot(self) -> Optional[dict]:
        return None

    def restore(self, snap: dict) -> None:
        pass
