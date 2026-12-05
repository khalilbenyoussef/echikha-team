"""Mission payload validation + local persistence (the flight never depends on the link)."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

FINISHED = ("done", "aborted", "incomplete", "rejected")


class MissionError(ValueError):
    pass


@dataclass
class Mission:
    mission_id: str
    polygon: Dict[str, Any]
    waypoints: List[Dict[str, float]]
    altitude_m: float
    speed_ms: float
    overlap: float
    drone_model: Optional[Dict[str, Any]] = None   # optional: battery/consumption model (backend drone model)

    @classmethod
    def from_payload(cls, d: Dict[str, Any]) -> "Mission":
        try:
            m = cls(str(d["mission_id"]), d["polygon"], list(d["waypoints"]), float(d["altitude_m"]),
                    float(d["speed_ms"]), float(d.get("overlap", 0.0)),
                    d.get("drone_model") if isinstance(d.get("drone_model"), dict) else None)
        except (KeyError, TypeError, ValueError) as exc:
            raise MissionError("malformed mission: {}".format(exc))
        if len(m.waypoints) < 2:
            raise MissionError("mission needs at least 2 waypoints")
        for w in m.waypoints:
            if not (-90 <= float(w["lat"]) <= 90 and -180 <= float(w["lon"]) <= 180):
                raise MissionError("waypoint out of range")
        if not 2.0 <= m.altitude_m <= 120.0:
            raise MissionError("altitude must be 2..120 m (EU open category limit)")
        if not 0.5 <= m.speed_ms <= 20.0:
            raise MissionError("speed must be 0.5..20 m/s")
        if len(m.polygon_ring()) < 4:
            raise MissionError("polygon must have >= 3 vertices")
        return m

    def polygon_ring(self) -> List[List[float]]:
        return [list(p) for p in self.polygon.get("coordinates", [[]])[0]]

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))


class MissionStore:
    SCHEMA = """
    CREATE TABLE IF NOT EXISTS missions(mission_id TEXT PRIMARY KEY, payload TEXT NOT NULL,
                                        status TEXT NOT NULL, updated_ts REAL NOT NULL);
    CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT NOT NULL);
    """

    def __init__(self, path: str):
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=30)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(self.SCHEMA)

    def save(self, m: Mission, status: str) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO missions VALUES (?, ?, ?, ?)",
                             (m.mission_id, m.to_json(), status, time.time()))

    def set_status(self, mission_id: str, status: str) -> None:
        with self._lock:
            self._db.execute("UPDATE missions SET status = ?, updated_ts = ? WHERE mission_id = ?",
                             (status, time.time(), mission_id))

    def status(self, mission_id: str) -> Optional[str]:
        with self._lock:
            row = self._db.execute("SELECT status FROM missions WHERE mission_id = ?", (mission_id,)).fetchone()
        return row[0] if row else None

    def current(self) -> Optional[Tuple[Mission, str]]:
        """Most recent mission that is not finished (to resume after an agent restart)."""
        with self._lock:
            row = self._db.execute("SELECT payload, status FROM missions ORDER BY updated_ts DESC LIMIT 1").fetchone()
        if not row or row[1] in FINISHED:
            return None
        return Mission(**json.loads(row[0])), row[1]

    def put(self, key: str, value: Dict[str, Any]) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO kv VALUES (?, ?)", (key, json.dumps(value)))

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._db.execute("SELECT value FROM kv WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None
