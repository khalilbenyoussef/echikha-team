"""On-board failsafe rules (evaluated every control cycle, independent of the data link).

1. Data link lost      -> CONTINUE the mission (data is buffered in the outbox), never RTL for that alone.
2. Battery < 20 %      -> return home.
3. Geofence breach     -> return home. Fence = mission polygon + 50 m buffer, armed once the drone has
                          entered it (the transit from a home point outside the fence is allowed).
"""
from __future__ import annotations

import logging
from typing import Optional, Tuple

from .flight.base import VehicleState
from .geo import Geofence

log = logging.getLogger("agent.failsafe")

MISSION_MODES = ("TAKEOFF", "AUTO", "HOLD")


class Failsafe:
    def __init__(self, battery_rtl_pct: float = 20.0):
        self.battery_rtl_pct = battery_rtl_pct
        self.geofence: Optional[Geofence] = None
        self.fence_armed = False
        self._link_lost_logged = False

    def reset(self, geofence: Optional[Geofence]) -> None:
        self.geofence = geofence
        self.fence_armed = False

    def evaluate(self, st: VehicleState, link_connected: bool) -> Optional[Tuple[str, str]]:
        """Returns (action, reason) or None. Only fires while flying the mission (not during RTL/LAND)."""
        if not link_connected and st.in_air:
            if not self._link_lost_logged:
                log.warning("failsafe: data link lost -> continuing mission autonomously")
                self._link_lost_logged = True
        elif link_connected:
            self._link_lost_logged = False

        if not st.in_air or st.mode not in MISSION_MODES:
            return None
        if st.battery < self.battery_rtl_pct:
            return "RTL", "battery {:.0f}% < {:.0f}%".format(st.battery, self.battery_rtl_pct)
        if self.geofence is not None:
            outside = self.geofence.distance_outside(st.lat, st.lon)
            if outside <= self.geofence.buffer_m:
                if outside == 0.0:
                    self.fence_armed = True
            elif self.fence_armed:
                return "RTL", "geofence breach ({:.0f} m outside the zone)".format(outside)
        return None
