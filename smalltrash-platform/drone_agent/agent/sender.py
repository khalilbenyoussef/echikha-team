"""Outbox sender thread: publishes unsent outbox rows when the link is up.

Order of work in each cycle:
  1. TRACK   - telemetry recorded while offline (or that went stale) -> ONE gzip+base64 batch on
               drones/{id}/track (QoS1), marked sent only after its PUBACK.
  2. LIVE    - fresh telemetry -> drones/{id}/telemetry (QoS0, "fire and forget": sent=1 once written).
  3. DETECT  - detections in seq order, max MAX_INFLIGHT unacknowledged. The image is uploaded first
               (presigned URL); a row is marked sent only when its PUBACK arrives (on_publish mid).
A link drop clears the in-flight map: unacknowledged rows stay sent=0 and are published again after
reconnection, in order. That may create duplicates, and the backend's idempotent insert absorbs them.
"""
from __future__ import annotations

import base64
import gzip
import json
import logging
import threading
import time
from typing import Dict, List, Optional

from .outbox import Outbox

log = logging.getLogger("agent.sender")

MAX_INFLIGHT = 10
STALE_TELEMETRY_S = 5.0     # unsent "live" telemetry older than this goes into the track batch instead
MAX_IMAGE_ATTEMPTS = 5
TRACK_BATCH = 3000


class Sender:
    def __init__(self, outbox: Outbox, link, uploader, topic_track: str, mission_id_fn=lambda: None,
                 duplicate_on_reconnect: int = 0):
        self.outbox = outbox
        self.link = link
        self.uploader = uploader
        self.topic_track = topic_track
        self.mission_id_fn = mission_id_fn
        self.duplicate_on_reconnect = duplicate_on_reconnect
        self._inflight: Dict[int, List[int]] = {}   # mqtt mid -> outbox seqs
        self._inflight_seqs: set = set()
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._replay_pending = False
        self._image_retry_at: Dict[int, float] = {}
        self._thread: Optional[threading.Thread] = None
        self.stats = {"track_batches": 0, "track_points": 0, "detections_sent": 0, "replayed": 0}

    # ------------------------------------------------------------------ hooks from the link
    def on_puback(self, mid: int) -> None:
        with self._lock:
            seqs = self._inflight.pop(mid, None)
            if seqs:
                self._inflight_seqs.difference_update(seqs)
        if seqs:
            self.outbox.mark_sent(seqs)
            self._wake.set()

    def on_disconnected(self) -> None:
        with self._lock:
            n = len(self._inflight_seqs)
            self._inflight.clear()
            self._inflight_seqs.clear()
        if n:
            log.info("%d outbox rows were in flight without PUBACK: they will be re-sent", n)

    def on_connected(self, first: bool) -> None:
        if not first and self.duplicate_on_reconnect > 0:
            self._replay_pending = True
        self._wake.set()

    def wake(self) -> None:
        self._wake.set()

    # ------------------------------------------------------------------ thread
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="outbox-sender", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=5)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(timeout=0.5)
            self._wake.clear()
            try:
                self.flush_once()
            except Exception:  # noqa: BLE001 - keep sending whatever happens
                log.exception("sender cycle failed")
                time.sleep(1)

    # ------------------------------------------------------------------ one cycle (also used by tests)
    def flush_once(self) -> None:
        if not self.link.connected:
            return
        self._flush_telemetry()
        if self._replay_pending:
            self._replay_pending = False
            self._replay_last_detections()
        self._flush_detections()

    def _publish_tracked(self, topic: str, payload, seqs: List[int]) -> bool:
        mid = self.link.publish(topic, payload, qos=1)
        if mid is None:
            return False
        with self._lock:
            self._inflight[mid] = seqs
            self._inflight_seqs.update(seqs)
        return True

    def _flush_telemetry(self) -> None:
        rows = self.outbox.pending_telemetry(limit=TRACK_BATCH)
        if not rows:
            return
        now = time.time()
        with self._lock:
            busy = set(self._inflight_seqs)
        track = [r for r in rows if (r.offline or now - r.created_ts > STALE_TELEMETRY_S) and r.seq not in busy]
        live = [r for r in rows if not r.offline and now - r.created_ts <= STALE_TELEMETRY_S]
        if track:
            points = [json.loads(r.payload) for r in track]
            data = base64.b64encode(gzip.compress(json.dumps(points, separators=(",", ":")).encode())).decode()
            payload = {"mission_id": track[-1].mission_id or self.mission_id_fn(), "count": len(points),
                       "encoding": "gzip+base64", "from_ts": points[0].get("ts"), "to_ts": points[-1].get("ts"),
                       "data": data}
            if self._publish_tracked(self.topic_track, payload, [r.seq for r in track]):
                self.stats["track_batches"] += 1
                self.stats["track_points"] += len(points)
                log.info("track batch published: %d telemetry points recorded offline (%d bytes compressed)",
                         len(points), len(data))
        sent = []
        for r in live:
            if self.link.publish(r.topic, r.payload, qos=0) is None:
                break
            sent.append(r.seq)
        self.outbox.mark_sent(sent)

    def _flush_detections(self) -> None:
        while self.link.connected:
            with self._lock:
                if len(self._inflight_seqs) >= MAX_INFLIGHT:
                    return
                after = max(self._inflight_seqs) if self._inflight_seqs else 0
            rows = self.outbox.pending_detections(limit=MAX_INFLIGHT, after_seq=after)
            if not rows:
                return
            for r in rows:
                with self._lock:
                    if len(self._inflight_seqs) >= MAX_INFLIGHT:
                        return
                if not r.image_done and not self._upload_image(r):
                    return  # keep the order: wait for this image (retried later)
                payload = r.payload if r.image_done else self._reload_payload(r.seq)
                if not self._publish_tracked(r.topic, payload, [r.seq]):
                    return
                self.stats["detections_sent"] += 1

    def _reload_payload(self, seq: int) -> str:
        with self.outbox._lock:  # noqa: SLF001 - tiny read
            return self.outbox._db.execute("SELECT payload FROM outbox WHERE seq = ?", (seq,)).fetchone()["payload"]

    def _upload_image(self, r) -> bool:
        if time.time() < self._image_retry_at.get(r.seq, 0.0):
            return False
        try:
            self.uploader.upload(r.image_path, r.image_key)
            self.outbox.mark_image(r.seq, done=True)
            self._image_retry_at.pop(r.seq, None)
            return True
        except FileNotFoundError:
            log.warning("image %s missing, detection %s published without image", r.image_path, r.id)
            self.outbox.mark_image(r.seq, done=True, drop_key=True)
            return True
        except Exception as exc:  # noqa: BLE001
            self.outbox.mark_image(r.seq, done=False)
            attempts = (r.attempts or 0) + 1
            if attempts >= MAX_IMAGE_ATTEMPTS:
                log.warning("image upload for %s failed %d times (%s): publishing without image",
                            r.id, attempts, exc)
                self.outbox.mark_image(r.seq, done=True, drop_key=True)
                return True
            self._image_retry_at[r.seq] = time.time() + 2.0 * attempts
            log.info("image upload for %s failed (%s), retry #%d", r.id, exc, attempts)
            return False

    def _replay_last_detections(self) -> None:
        """SIMULATED=true demo aid: re-send already-acknowledged detections (at-least-once redelivery)."""
        rows = self.outbox.last_sent_detections(self.duplicate_on_reconnect)
        for r in rows:
            if self.link.publish(r.topic, r.payload, qos=1) is None:
                return
            self.stats["replayed"] += 1
        if rows:
            log.info("re-sent %d already-delivered detections: the backend must ignore them", len(rows))
