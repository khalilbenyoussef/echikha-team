"""Offline outbox: every detection and telemetry point is written here BEFORE any network I/O.

Table `outbox` (one row per message):
    seq        INTEGER PK AUTOINCREMENT  publishing order
    id         TEXT UNIQUE               message id (detection uuid / telemetry uuid)
    kind       'detection' | 'telemetry'
    topic, payload (JSON), qos
    offline    1 if created while the link was down (detections get late=true, telemetry goes into a track batch)
    image_path / image_key / image_done   image to upload (presigned URL) before the detection is published
    sent       0 until the broker acknowledged it (PUBACK for QoS1)

The sender (sender.py) reads unsent rows in `seq` order. Rows are never deleted until sent, so a
crash, a reboot or a 4G outage loses nothing. The detection `seq` in the payload is a separate
gap-free per-drone counter, so the cloud can verify completeness.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, Iterable, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS outbox(
    seq        INTEGER PRIMARY KEY AUTOINCREMENT,
    id         TEXT UNIQUE NOT NULL,
    kind       TEXT NOT NULL,
    topic      TEXT NOT NULL,
    payload    TEXT NOT NULL,
    qos        INTEGER NOT NULL DEFAULT 1,
    created_ts REAL NOT NULL,
    offline    INTEGER NOT NULL DEFAULT 0,
    mission_id TEXT,
    image_path TEXT,
    image_key  TEXT,
    image_done INTEGER NOT NULL DEFAULT 1,
    attempts   INTEGER NOT NULL DEFAULT 0,
    sent       INTEGER NOT NULL DEFAULT 0,
    sent_ts    REAL
);
CREATE INDEX IF NOT EXISTS ix_outbox_pending ON outbox(sent, kind, seq);
CREATE TABLE IF NOT EXISTS counters(name TEXT PRIMARY KEY, value INTEGER NOT NULL);
"""


class Row(dict):
    """sqlite row as a dict with attribute access."""

    __getattr__ = dict.get


class Outbox:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=30)
        self._db.row_factory = lambda cur, r: Row(zip([c[0] for c in cur.description], r))
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")   # durable across process crashes; fast on SD cards
        self._db.executescript(SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # ------------------------------------------------------------------ writes
    def _next_counter(self, name: str) -> int:
        self._db.execute("INSERT OR IGNORE INTO counters(name, value) VALUES (?, 0)", (name,))
        self._db.execute("UPDATE counters SET value = value + 1 WHERE name = ?", (name,))
        return int(self._db.execute("SELECT value FROM counters WHERE name = ?", (name,)).fetchone()["value"])

    def add_detection(self, topic: str, payload: Dict[str, Any], offline: bool, mission_id: Optional[str],
                      image_path: Optional[str] = None, image_key: Optional[str] = None) -> Dict[str, Any]:
        """Assigns id + gap-free detection seq + late flag atomically, stores the row, returns the payload."""
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                payload = dict(payload)
                payload.setdefault("id", str(uuid.uuid4()))
                payload["seq"] = self._next_counter("detection_seq")
                payload["late"] = bool(offline)
                self._db.execute(
                    "INSERT INTO outbox(id, kind, topic, payload, qos, created_ts, offline, mission_id,"
                    " image_path, image_key, image_done) VALUES (?, 'detection', ?, ?, 1, ?, ?, ?, ?, ?, ?)",
                    (payload["id"], topic, json.dumps(payload, separators=(",", ":")), time.time(), int(offline),
                     mission_id, image_path, image_key, 0 if image_path else 1))
                self._db.execute("COMMIT")
            except Exception:
                self._db.execute("ROLLBACK")
                raise
        return payload

    def add_telemetry(self, topic: str, payload: Dict[str, Any], offline: bool, mission_id: Optional[str]) -> str:
        msg_id = str(uuid.uuid4())
        with self._lock:
            self._db.execute(
                "INSERT INTO outbox(id, kind, topic, payload, qos, created_ts, offline, mission_id)"
                " VALUES (?, 'telemetry', ?, ?, 0, ?, ?, ?)",
                (msg_id, topic, json.dumps(payload, separators=(",", ":")), time.time(), int(offline), mission_id))
        return msg_id

    def mark_sent(self, seqs: Iterable[int]) -> None:
        seqs = list(seqs)
        if not seqs:
            return
        with self._lock:
            self._db.executemany("UPDATE outbox SET sent = 1, sent_ts = ? WHERE seq = ?",
                                 [(time.time(), s) for s in seqs])

    def mark_image(self, seq: int, done: bool, drop_key: bool = False) -> None:
        with self._lock:
            if done:
                if drop_key:  # upload abandoned: publish the detection without an image
                    row = self._db.execute("SELECT payload FROM outbox WHERE seq = ?", (seq,)).fetchone()
                    payload = json.loads(row["payload"])
                    payload["image_key"] = None
                    self._db.execute("UPDATE outbox SET image_done = 1, payload = ? WHERE seq = ?",
                                     (json.dumps(payload, separators=(",", ":")), seq))
                else:
                    self._db.execute("UPDATE outbox SET image_done = 1 WHERE seq = ?", (seq,))
            else:
                self._db.execute("UPDATE outbox SET attempts = attempts + 1 WHERE seq = ?", (seq,))

    # ------------------------------------------------------------------ reads
    def pending_detections(self, limit: int = 50, after_seq: int = 0) -> List[Row]:
        with self._lock:
            return self._db.execute(
                "SELECT * FROM outbox WHERE sent = 0 AND kind = 'detection' AND seq > ? ORDER BY seq LIMIT ?",
                (after_seq, limit)).fetchall()

    def pending_telemetry(self, limit: int = 5000) -> List[Row]:
        with self._lock:
            return self._db.execute(
                "SELECT * FROM outbox WHERE sent = 0 AND kind = 'telemetry' ORDER BY seq LIMIT ?",
                (limit,)).fetchall()

    def last_sent_detections(self, n: int) -> List[Row]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM outbox WHERE sent = 1 AND kind = 'detection' ORDER BY seq DESC LIMIT ?",
                (n,)).fetchall()
        return list(reversed(rows))

    def stats(self, mission_id: Optional[str] = None) -> Dict[str, Any]:
        cond, args = ("WHERE mission_id = ?", (mission_id,)) if mission_id else ("", ())
        with self._lock:
            rows = self._db.execute(
                "SELECT kind, COUNT(*) AS n, SUM(sent) AS sent, SUM(offline) AS offline FROM outbox {} GROUP BY kind"
                .format(cond), args).fetchall()
        out = {"detection": {"n": 0, "sent": 0, "offline": 0}, "telemetry": {"n": 0, "sent": 0, "offline": 0}}
        for r in rows:
            out[r["kind"]] = {"n": r["n"], "sent": r["sent"] or 0, "offline": r["offline"] or 0}
        return out

    def detection_seqs(self, mission_id: str) -> List[int]:
        with self._lock:
            rows = self._db.execute("SELECT payload FROM outbox WHERE kind = 'detection' AND mission_id = ?",
                                    (mission_id,)).fetchall()
        return sorted(json.loads(r["payload"])["seq"] for r in rows)

    def prune(self, keep_s: float = 600.0) -> int:
        """Delete SENT telemetry older than keep_s (detections are kept as the on-board audit log)."""
        with self._lock:
            cur = self._db.execute("DELETE FROM outbox WHERE sent = 1 AND kind = 'telemetry' AND created_ts < ?",
                                   (time.time() - keep_s,))
            return cur.rowcount
