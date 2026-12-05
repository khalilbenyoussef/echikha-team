"""Fake ESP32 GPS bridge: speaks the firmware's serial protocol over TCP, for running FLIGHT=rig without hardware.

    python -m agent.tools.fake_esp32 --port 7777                     # indoor: no fix until MOCK ON / MOCK GO
    python -m agent.tools.fake_esp32 --fix --lat 35.50795 --lon 11.05905   # outdoor: a standing, noisy 3D fix
    SERIAL_PORT=socket://127.0.0.1:7777 FLIGHT=rig RIG_MOCK_FOLLOW=true python -m agent

Same lines as firmware/esp32_gps_bridge (boot, hb 1 Hz, gps 5 Hz, ack) and the same commands
(BEEP, LED, MOCK ON/OFF/CLEAR/WP/GO/PAUSE/RESUME, CAL, DIV, INFO, HELP). `--garbage` injects broken lines to
exercise the agent's parser. One client at a time (like a serial port).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import random
import socket
import threading
import time
from typing import List, Optional, Tuple

log = logging.getLogger("fake_esp32")
M_PER_DEG = 111320.0


class MockWalker:
    """Python twin of firmware MockGps: loop walk or one-shot waypoint walk with correlated noise."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.active = self.loop = self.finished = self.paused = False
        self.pts: List[Tuple[float, float]] = []      # local metres (east, north) from origin
        self.lat0 = self.lon0 = 0.0
        self.waypoints: List[Tuple[float, float]] = []
        self.s = self.length = 0.0
        self.speed_set = 1.2
        self.ne = self.nn = 0.0
        self.lat = self.lon = 0.0
        self.speed = self.course = 0.0
        self.vbat = 12.45

    def _begin(self, lat0, lon0, speed, loop, vbat):
        self.lat0, self.lon0, self.speed_set, self.loop = lat0, lon0, speed, loop
        self.length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(self.pts, self.pts[1:]))
        self.s, self.ne, self.nn = 0.0, 0.0, 0.0
        self.finished = self.paused = False
        self.vbat = vbat if vbat and vbat > 5 else 12.45
        self.lat, self.lon = lat0, lon0
        self.active = True

    def start_loop(self, lat, lon, vbat):
        self.pts = [(0, 0), (30, 0), (30, 12), (0, 12), (0, 0)]
        self._begin(lat, lon, 1.2, True, vbat)

    def go(self, speed, vbat) -> bool:
        if not self.waypoints:
            return False
        lat0, lon0 = self.waypoints[0]
        k = M_PER_DEG * math.cos(math.radians(lat0))
        self.pts = [((lo - lon0) * k, (la - lat0) * M_PER_DEG) for la, lo in self.waypoints]
        self._begin(lat0, lon0, max(0.2, min(10.0, speed)), False, vbat)
        return True

    def _point(self, s) -> Tuple[float, float, float]:
        acc, crs = 0.0, self.course
        e, n = self.pts[0] if self.pts else (0.0, 0.0)
        for a, b in zip(self.pts, self.pts[1:]):
            seg = math.hypot(b[0] - a[0], b[1] - a[1])
            if seg < 0.01:
                continue
            crs = math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])) % 360
            if acc + seg >= s:
                f = (s - acc) / seg
                return a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), crs
            acc += seg
            e, n = b
        return e, n, crs

    def update(self, dt: float) -> None:
        walking = not self.finished and not self.paused and self.length > 0
        if walking:
            self.s += self.speed_set * dt
            if self.s >= self.length:
                if self.loop:
                    self.s %= self.length
                else:
                    self.s, self.finished, walking = self.length, True, False
        e, n, crs = self._point(self.s)
        g = self.rng.gauss
        self.ne = 0.9 * self.ne + 0.25 * g(0, 1)
        self.nn = 0.9 * self.nn + 0.25 * g(0, 1)
        self.lat = self.lat0 + (n + self.nn) / M_PER_DEG
        self.lon = self.lon0 + (e + self.ne) / (M_PER_DEG * math.cos(math.radians(self.lat0)))
        if walking:
            self.speed = max(0.0, self.speed_set + 0.08 * g(0, 1))
            self.course = (crs + 3 * g(0, 1)) % 360
        else:
            self.speed = abs(0.04 * g(0, 1))
        self.vbat = max(9.0, self.vbat - 0.0018 * dt)


class FakeEsp32:
    def __init__(self, host: str = "127.0.0.1", port: int = 7777, fix: bool = False, lat: float = 35.50795,
                 lon: float = 11.05905, vbat: Optional[float] = 12.3, garbage: bool = False, rate_hz: float = 5.0,
                 seed: int = 1):
        self.host, self.port = host, port
        self.fix, self.lat, self.lon, self.vbat = fix, lat, lon, vbat
        self.garbage, self.period = garbage, 1.0 / rate_hz
        self.rng = random.Random(seed)
        self.mock = MockWalker(self.rng)
        self.commands: List[str] = []      # every command received (tests assert on BEEP / LED / MOCK)
        self._srv: Optional[socket.socket] = None
        self._conn: Optional[socket.socket] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ server
    def start(self) -> "FakeEsp32":
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind((self.host, self.port))
        self.port = self._srv.getsockname()[1]
        self._srv.listen(1)
        self._srv.settimeout(0.2)
        threading.Thread(target=self._accept_loop, name="fake-esp32", daemon=True).start()
        log.info("fake ESP32 bridge on socket://%s:%d (fix=%s)", self.host, self.port, self.fix)
        return self

    def stop(self) -> None:
        self._stop.set()
        self.drop_client()
        if self._srv:
            self._srv.close()

    def drop_client(self) -> None:
        """Simulate unplugging the USB cable."""
        with self._lock:
            conn, self._conn = self._conn, None
        if conn:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            conn.close()

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except (socket.timeout, OSError):
                continue
            conn.settimeout(0.05)
            with self._lock:
                self._conn = conn
            self._serve(conn)

    def _send(self, conn: socket.socket, obj) -> bool:
        line = obj if isinstance(obj, str) else json.dumps(obj, separators=(",", ":"))
        try:
            conn.sendall((line + "\n").encode())
            return True
        except OSError:
            return False

    def _serve(self, conn: socket.socket) -> None:
        t0 = time.monotonic()
        ms = lambda: int((time.monotonic() - t0) * 1000)  # noqa: E731
        self._send(conn, {"type": "boot", "fw": "fake-1.0.0", "gps_baud": 38400, "rate_5hz": True, "compass": None,
                          "vbat": self.vbat})
        buf, next_hb, next_gps, last = b"", 0.0, 0.0, time.monotonic()
        while not self._stop.is_set():
            with self._lock:
                if self._conn is not conn:
                    return
            try:
                chunk = conn.recv(1024)
                if chunk == b"":
                    break
                buf += chunk
            except socket.timeout:
                pass
            except OSError:
                break
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                reply = self.handle(line.decode(errors="replace").strip())
                if reply and not self._send(conn, reply):
                    break
            now = time.monotonic()
            if now >= next_gps:
                next_gps = now + self.period
                dt, last = now - last, now
                line = self._gps_line(dt, ms())
                if line and not self._send(conn, line):
                    break
                if self.garbage and self.rng.random() < 0.1:
                    self._send(conn, self.rng.choice(["\x00\xff garbage", '{"type":"gps","lat":', "ets Jun  8 2016 rst:0x1",
                                                      '{"no_type":1}', "{not json}"]))
            if now >= next_hb:
                next_hb = now + 1.0
                fix = 3 if (self.fix or self.mock.active) else 0
                self._send(conn, {"type": "hb", "ms": ms(), "fw": "fake-1.0.0", "fix": fix, "sats": 9 if fix else 2,
                                  "vbat": self.mock.vbat if self.mock.active else self.vbat, "vbat_raw_mv": 2460,
                                  "gps_baud": 38400, "rate_hz": 5, "compass": None, "mock": self.mock.active})
        try:
            conn.close()
        except OSError:
            pass

    def _gps_line(self, dt: float, ms: int):
        g = self.rng.gauss
        if self.mock.active:
            self.mock.update(dt)
            m = self.mock
            heading = round(m.course, 1) if m.speed > 0.5 else None
            return {"type": "gps", "ms": ms, "fix": 3, "sats": 9, "hdop": 0.9, "lat": round(m.lat, 7),
                    "lon": round(m.lon, 7), "alt": 12.0, "speed": round(m.speed, 2), "course": round(m.course, 1),
                    "heading": heading, "hdg_src": "cog" if heading is not None else None,
                    "vbat": round(m.vbat, 2), "vbat_raw_mv": 2460, "mock": True, "walk_done": m.finished}
        if self.fix:
            return {"type": "gps", "ms": ms, "fix": 3, "sats": 8, "hdop": 1.1,
                    "lat": round(self.lat + g(0, 0.4) / M_PER_DEG, 7), "lon": round(self.lon + g(0, 0.4) / M_PER_DEG, 7),
                    "alt": 12.4, "speed": round(abs(g(0, 0.05)), 2), "course": 0.0, "heading": None, "hdg_src": None,
                    "vbat": self.vbat, "vbat_raw_mv": 2460}
        return None   # no fix: the real firmware only sends heartbeats

    # ------------------------------------------------------------------ commands (same grammar as the firmware)
    def handle(self, line: str):
        if not line:
            return None
        self.commands.append(line)
        t = line.upper().split()
        cmd = t[0]

        def ack(ok, msg):
            return {"type": "ack", "cmd": cmd, "ok": ok, "msg": msg}

        try:
            if cmd == "BEEP":
                return ack(True, "beep {} ms".format(int(t[1]) if len(t) > 1 else 150))
            if cmd == "LED":
                return ack(len(t) > 1 and t[1] in ("AUTO", "ON", "OFF", "SLOW", "FAST", "BLINK"), t[1] if len(t) > 1 else "")
            if cmd == "MOCK" and len(t) > 1:
                sub = t[1]
                vbat = self.vbat or 12.45
                if sub == "ON" and len(t) >= 4:
                    self.mock.start_loop(float(t[2]), float(t[3]), vbat)
                    return ack(True, "mock walk started (30 x 12 m loop)")
                if sub == "OFF":
                    self.mock.active = False
                    return ack(True, "mock off: real GPS")
                if sub == "CLEAR":
                    self.mock.waypoints = []
                    return ack(True, "waypoints cleared")
                if sub == "WP" and len(t) >= 4:
                    ok = len(self.mock.waypoints) < 64
                    if ok:
                        self.mock.waypoints.append((float(t[2]), float(t[3])))
                    return ack(ok, "waypoint {} stored".format(len(self.mock.waypoints)))
                if sub == "GO":
                    speed = float(t[2]) if len(t) > 2 else 1.4
                    ok = self.mock.go(speed, vbat)
                    return ack(ok, "walking {} waypoints at {:.1f} m/s".format(len(self.mock.waypoints), speed))
                if sub in ("PAUSE", "RESUME"):
                    self.mock.paused = sub == "PAUSE"
                    return ack(self.mock.active, "mock walk " + sub.lower())
            if cmd in ("CAL", "DIV", "DECL", "HDGOFS", "MAGCAL", "GPS"):
                return ack(True, "ok (fake)")
            if cmd == "INFO":
                return {"type": "info", "fw": "fake-1.0.0", "ratio": 5.0, "cal": 1.0, "mock_wp": len(self.mock.waypoints)}
            if cmd == "HELP":
                return ack(True, "INFO BEEP LED MOCK CAL DIV DECL HDGOFS MAGCAL GPS")
        except (ValueError, IndexError):
            return ack(False, "bad arguments")
        return ack(False, "unknown command (HELP)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7777)
    ap.add_argument("--fix", action="store_true", help="outdoor: report a standing 3D fix at --lat/--lon")
    ap.add_argument("--lat", type=float, default=35.50795)
    ap.add_argument("--lon", type=float, default=11.05905)
    ap.add_argument("--vbat", type=float, default=12.3, help="pack voltage (3S full = 12.6 V)")
    ap.add_argument("--garbage", action="store_true", help="inject broken lines")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    fake = FakeEsp32(args.host, args.port, fix=args.fix, lat=args.lat, lon=args.lon, vbat=args.vbat,
                     garbage=args.garbage).start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        fake.stop()


if __name__ == "__main__":
    main()
