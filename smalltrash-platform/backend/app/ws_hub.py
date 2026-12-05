"""Fan-out of live events to browsers over WebSocket, filtered per user.

MQTT callbacks run in paho's network thread; `emit()` is thread-safe: it works out who may receive the event
(a short-lived ownership cache, so the hot telemetry path rarely touches the database) and schedules the
broadcast on the asyncio loop that owns the WebSocket connections.

Who receives what (admins receive everything):
  * telemetry, status, ack, track            -> the drone's owner
  * detection, duplicate, mission            -> the mission's owner (the drone's owner if there is no mission)
  * notification                             -> the user it is addressed to (`user_id`)
  * broker                                   -> every signed-in user
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import uuid
from typing import Any

from fastapi import WebSocket

log = logging.getLogger(__name__)

DRONE_EVENTS = {"telemetry", "status", "ack", "track"}
MISSION_EVENTS = {"detection", "duplicate", "mission"}
PUBLIC_EVENTS = {"broker"}


def _default(o: Any) -> Any:
    if hasattr(o, "isoformat"):
        return o.isoformat()
    return str(o)


def _uuid(v: Any) -> uuid.UUID | None:
    try:
        return v if isinstance(v, uuid.UUID) else uuid.UUID(str(v)) if v else None
    except ValueError:
        return None


class Audience:
    """drone id / mission id -> owner user id, cached for `ttl_s` (invalidate() on every ownership change)."""

    def __init__(self, session_factory, ttl_s: float = 5.0):
        self.sf = session_factory
        self.ttl_s = ttl_s
        self._drones: dict[str, tuple[float, uuid.UUID | None]] = {}
        self._missions: dict[uuid.UUID, tuple[float, uuid.UUID | None]] = {}
        self._lock = threading.Lock()

    def invalidate(self) -> None:
        with self._lock:
            self._drones.clear()
            self._missions.clear()

    def _cached(self, cache: dict, key, load):
        now = time.monotonic()
        with self._lock:
            hit = cache.get(key)
            if hit and now - hit[0] < self.ttl_s:
                return hit[1]
        value = load(key)
        with self._lock:
            cache[key] = (now, value)
        return value

    def drone_owner(self, drone_id: str) -> uuid.UUID | None:
        from .models import Drone

        def load(k):
            with self.sf() as s:
                d = s.get(Drone, k)
                return d.owner_id if d else None
        return self._cached(self._drones, drone_id, load)

    def mission_owner(self, mission_id: uuid.UUID) -> uuid.UUID | None:
        from .models import Mission

        def load(k):
            with self.sf() as s:
                m = s.get(Mission, k)
                return m.owner_id if m else None
        return self._cached(self._missions, mission_id, load)

    def users_for(self, message: dict) -> set[uuid.UUID]:
        kind = message.get("type")
        data = message.get("data") or {}
        users: set[uuid.UUID] = set()
        uid = _uuid(message.get("user_id"))
        if uid:
            users.add(uid)
        drone_id = message.get("drone_id") or (data.get("drone_id") if isinstance(data, dict) else None)
        if kind in MISSION_EVENTS:
            mid = _uuid(data.get("id") if kind == "mission" else data.get("mission_id"))
            owner = self.mission_owner(mid) if mid else None
            if owner:
                users.add(owner)
                return users
        if drone_id and (kind in DRONE_EVENTS or kind in MISSION_EVENTS):
            owner = self.drone_owner(str(drone_id))
            if owner:
                users.add(owner)
        return users


class Hub:
    def __init__(self) -> None:
        self.clients: dict[WebSocket, Any] = {}   # socket -> access.Principal
        self.loop: asyncio.AbstractEventLoop | None = None
        self.audience: Audience | None = None

    def add(self, ws: WebSocket, principal) -> None:
        self.clients[ws] = principal

    def disconnect(self, ws: WebSocket) -> None:
        self.clients.pop(ws, None)

    @staticmethod
    def allowed(principal, kind: str | None, users: set[uuid.UUID] | None) -> bool:
        if principal.is_admin or kind in PUBLIC_EVENTS:
            return True
        return bool(users) and principal.id in users

    async def broadcast(self, message: dict, users: set[uuid.UUID] | None = None) -> None:
        data = json.dumps(message, default=_default)
        kind = message.get("type")
        for ws, principal in list(self.clients.items()):
            if not self.allowed(principal, kind, users):
                continue
            try:
                await asyncio.wait_for(ws.send_text(data), timeout=2)
            except Exception:  # noqa: BLE001
                self.clients.pop(ws, None)

    async def _close_user(self, user_id: uuid.UUID) -> None:
        for ws, principal in list(self.clients.items()):
            if principal.id == user_id:
                self.clients.pop(ws, None)
                try:
                    await ws.close(code=4401)
                except Exception:  # noqa: BLE001
                    pass

    def kick(self, user_id: uuid.UUID) -> None:
        """Close the live sockets of a user (deactivated, password changed)."""
        loop = self.loop
        if loop is not None and not loop.is_closed():
            asyncio.run_coroutine_threadsafe(self._close_user(user_id), loop)

    def emit(self, message: dict) -> None:
        loop = self.loop
        if loop is None or loop.is_closed():
            return
        users: set[uuid.UUID] | None = None
        if message.get("type") not in PUBLIC_EVENTS and self.audience is not None:
            try:
                users = self.audience.users_for(message)
            except Exception:  # noqa: BLE001 - never break ingestion; admins still get it
                log.exception("audience lookup failed")
                users = set()
        asyncio.run_coroutine_threadsafe(self.broadcast(message, users), loop)


hub = Hub()
