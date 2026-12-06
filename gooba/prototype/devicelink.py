"""Shared by sim_device.py (laptop) and jetson_bridge.py (Python 3.8 in the Jetson docker image).

Posting to the platform (background thread, never blocks the camera loop), a simulated GPS + IMU on a lawnmower
track, JPEG thumbnails and a detections-per-second limit. Standard library only, plus OpenCV for thumbnails.
"""
import base64
import collections
import json
import math
import random
import threading
import time
import urllib.error
import urllib.request

try:
    import queue
except ImportError:                                           # pragma: no cover
    import Queue as queue

CLASSES = ["animal_etc", "animal_fish", "animal_shells", "animal_sponge", "animal_urchin", "bag_plastic", "bottle_glass",
           "bottle_plastic", "can_metal", "net_plastic", "rope_fiber", "tire_rubber"]
DEMO_LAT, DEMO_LON = 37.27, 9.88                              # demo site near Bizerte
M_PER_DEG = 111320.0


class Platform:
    """POST /api/device/<kind> with the device key. send() queues and returns at once; a full queue drops the oldest."""

    def __init__(self, server, key, timeout=4.0):
        self.base, self.key, self.timeout = server.rstrip("/"), key, timeout
        self.q = queue.Queue(maxsize=40)
        self.sent, self.failed, self.last_error, self._warned = 0, 0, "", 0.0
        threading.Thread(target=self._run, daemon=True).start()

    def send(self, kind, payload):
        while True:
            try:
                self.q.put_nowait((kind, payload))
                return
            except queue.Full:
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass

    def post(self, kind, payload):
        data = json.dumps(payload, separators=(",", ":")).encode()
        req = urllib.request.Request(self.base + "/api/device/" + kind, data,
                                     {"Content-Type": "application/json", "X-App": "1", "X-Device-Key": self.key})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                r.read()
            self.sent += 1
            return True
        except urllib.error.HTTPError as e:
            self._warn("{} -> HTTP {}: {}".format(kind, e.code, e.read(300).decode("utf-8", "replace")))
        except (OSError, ValueError) as e:                     # URLError, timeouts, refused connections
            self._warn("{} -> {}: {}".format(kind, type(e).__name__, e))
        self.failed += 1
        return False

    def _run(self):
        while True:
            kind, payload = self.q.get()
            self.post(kind, payload)

    def _warn(self, message):
        self.last_error = message
        if time.time() - self._warned > 5:                      # at most one warning every 5 s
            self._warned = time.time()
            print("platform:", message, flush=True)


class SimNav:
    """Simulated GPS + IMU: a lawnmower track (width x height metres, lanes `spacing` apart) centred on (lat, lon),
    driven back and forth at `speed` m/s. GPS error is a slow random walk of about 2 m; roll and pitch are small waves
    plus noise; yaw follows the track heading. Always fix=True: this is the simulator, marked source='sim'."""

    def __init__(self, lat=DEMO_LAT, lon=DEMO_LON, width=40.0, height=30.0, spacing=5.0, speed=1.0, seed=None):
        self.lat0, self.lon0, self.speed = lat, lon, speed
        self.rng = random.Random(seed)
        pts = []
        for i in range(int(height // spacing) + 1):
            y = -height / 2 + i * spacing
            pts += [(-width / 2, y), (width / 2, y)] if i % 2 == 0 else [(width / 2, y), (-width / 2, y)]
        self.points = pts + pts[-2::-1]                          # there and back: a closed loop
        self.lengths = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(self.points, self.points[1:])]
        self.total = sum(self.lengths)
        self.t0 = time.time()
        self.nx = self.ny = 0.0
        self.sats = 8

    def sample(self, now=None):
        now = time.time() if now is None else now
        s = ((now - self.t0) * self.speed) % self.total
        for (a, b), length in zip(zip(self.points, self.points[1:]), self.lengths):
            if s <= length and length > 0:
                break
            s -= length
        f = min(1.0, max(0.0, s / length)) if length else 0.0
        x, y = a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f
        heading = math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])) % 360   # 0 = north, clockwise
        g = self.rng.gauss
        self.nx, self.ny = 0.85 * self.nx + g(0, 0.75), 0.85 * self.ny + g(0, 0.75)   # about 1.4 m per axis
        if self.rng.random() < 0.08:
            self.sats = self.rng.randint(7, 9)
        lat = self.lat0 + (y + self.ny) / M_PER_DEG
        lon = self.lon0 + (x + self.nx) / (M_PER_DEG * math.cos(math.radians(self.lat0)))
        return {"lat": round(lat, 7), "lon": round(lon, 7), "fix": True, "sats": self.sats,
                "hdop": round(self.rng.uniform(0.8, 1.3), 2), "speed_ms": round(max(0.0, self.speed + g(0, 0.05)), 2),
                "heading_deg": round((heading + g(0, 2)) % 360, 1),
                "roll_deg": round(2.5 * math.sin(0.9 * now) + g(0, 0.4), 1),
                "pitch_deg": round(1.5 * math.sin(0.6 * now + 1) + g(0, 0.3), 1),
                "yaw_deg": round((heading + g(0, 1.5)) % 360, 1), "temp_c": round(24.5 + g(0, 0.1), 1)}


class RateLimit:
    """At most `per_second` events in any one-second window."""

    def __init__(self, per_second):
        self.cap, self.times = per_second, collections.deque()

    def allow(self):
        now = time.time()
        while self.times and now - self.times[0] >= 1.0:
            self.times.popleft()
        if len(self.times) < self.cap:
            self.times.append(now)
            return True
        return False


def thumbnail(image, box=None, label="", width=320, max_bytes=60000):
    """Base64 JPEG, `width` px wide, with the box drawn; None if it cannot be made small enough."""
    import cv2
    h, w = image.shape[:2]
    r = width / float(w)
    small = cv2.resize(image, (width, max(1, int(h * r + 0.5))), interpolation=cv2.INTER_AREA)
    if box is not None:
        x1, y1, x2, y2 = [int(v * r) for v in box]
        cv2.rectangle(small, (x1, y1), (x2, y2), (0, 190, 255), 2)
        if label:
            cv2.putText(small, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    for quality in (75, 60, 45, 30):
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok and len(buf) <= max_bytes:
            return base64.b64encode(buf.tobytes()).decode("ascii")
    return None


def detection_payload(device_id, nav, cls_name, conf, x1, y1, x2, y2, image=None):
    """The detection JSON: position and heading from the latest telemetry, bbox [x, y, w, h] in frame pixels."""
    out = {"device_id": device_id, "t": round(time.time(), 3), "lat": nav["lat"], "lon": nav["lon"], "fix": bool(nav.get("fix")),
           "heading_deg": nav.get("heading_deg"), "cls": cls_name, "conf": round(float(conf), 3),
           "bbox": [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)]}
    if image is not None:
        b64 = thumbnail(image, (x1, y1, x2, y2), "{} {:.2f}".format(cls_name, conf))
        if b64:
            out["image_jpeg_b64"] = b64
    return out
