"""Link to the ESP32 GPS bridge (firmware/esp32_gps_bridge): JSON lines over USB serial.

- `parse_line` accepts one line of the bridge protocol and rejects anything else (boot noise, partial lines).
- `GpsReceiver` keeps the latest fix; lines without a fix only update the fix status, never the position.
- `Esp32Link` owns the serial port (pyserial: a device such as /dev/ttyUSB0, or a URL such as socket://host:7777
  for the fake bridge), reconnects when the cable is unplugged, and sends commands (BEEP, LED, MOCK ...).
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Optional

log = logging.getLogger("agent.esp32")

KNOWN_TYPES = ("gps", "hb", "ack", "boot", "info")
FIX_TIMEOUT_S = 2.5        # no position line for this long -> fix considered lost
MAX_LINE = 4096


def _num(v: Any) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v) if math.isfinite(v) else None


def parse_line(raw: Any) -> Optional[Dict[str, Any]]:
    """One protocol line -> dict, or None for garbage."""
    if isinstance(raw, (bytes, bytearray)):
        try:
            raw = bytes(raw).decode("utf-8")
        except UnicodeDecodeError:
            return None
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not (s.startswith("{") and s.endswith("}")):
        return None
    try:
        d = json.loads(s)
    except ValueError:
        return None
    if not isinstance(d, dict) or d.get("type") not in KNOWN_TYPES:
        return None
    return d


@dataclass
class GpsFix:
    fix: int = 0                    # 0 none, 2 = 2D, 3 = 3D
    sats: int = 0
    hdop: Optional[float] = None
    lat: Optional[float] = None
    lon: Optional[float] = None
    alt: Optional[float] = None
    speed: Optional[float] = None
    course: Optional[float] = None
    heading: Optional[float] = None
    vbat: Optional[float] = None
    mock: bool = False
    walk_done: bool = False
    compass: Optional[str] = None
    pos_ts: float = 0.0             # monotonic time of the last position
    rx_ts: float = 0.0              # monotonic time of the last valid line
    has_fix: bool = False           # derived in snapshot()


class GpsReceiver:
    def __init__(self) -> None:
        self._s = GpsFix()
        self._lock = threading.Lock()
        self.lines = 0

    def feed(self, d: Dict[str, Any], now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else now
        t = d.get("type")
        with self._lock:
            s = self._s
            s.rx_ts = now
            self.lines += 1
            if t in ("gps", "hb"):
                fix = d.get("fix")
                s.fix = int(fix) if isinstance(fix, (int, float)) and not isinstance(fix, bool) else 0
                sats = d.get("sats")
                if isinstance(sats, (int, float)) and not isinstance(sats, bool):
                    s.sats = int(sats)
                vbat = _num(d.get("vbat"))
                if vbat is not None or "vbat" in d:
                    s.vbat = vbat
                s.mock = bool(d.get("mock", False))
            if t == "hb":
                s.compass = d.get("compass")
            elif t == "gps":
                lat, lon = _num(d.get("lat")), _num(d.get("lon"))
                if s.fix >= 2 and lat is not None and lon is not None and abs(lat) <= 90 and abs(lon) <= 180 \
                        and not (lat == 0.0 and lon == 0.0):
                    s.lat, s.lon = lat, lon
                    s.alt = _num(d.get("alt"))
                    s.speed = _num(d.get("speed"))
                    s.course = _num(d.get("course"))
                    s.heading = _num(d.get("heading"))
                    s.hdop = _num(d.get("hdop"))
                    s.walk_done = bool(d.get("walk_done", False))
                    s.pos_ts = now
            elif t == "boot":
                log.info("ESP32 bridge booted: %s", {k: v for k, v in d.items() if k != "type"})
            elif t == "ack":
                (log.debug if d.get("ok") else log.warning)("ESP32 %s: %s", d.get("cmd"), d.get("msg"))

    def snapshot(self, now: Optional[float] = None) -> GpsFix:
        now = time.monotonic() if now is None else now
        with self._lock:
            s = replace(self._s)
        s.has_fix = s.fix >= 2 and s.lat is not None and now - s.pos_ts <= FIX_TIMEOUT_S
        if not s.has_fix and now - s.pos_ts > FIX_TIMEOUT_S:
            s.speed = 0.0
            s.heading = None
        if now - s.rx_ts > FIX_TIMEOUT_S * 2:   # bridge silent (unplugged): report no fix at all
            s.fix, s.sats, s.has_fix = 0, 0, False
        return s


class Esp32Link:
    def __init__(self, port: str, baud: int = 115200, on_message: Optional[Callable[[Dict[str, Any]], None]] = None,
                 serial_factory: Optional[Callable[[], Any]] = None, reconnect_s: float = 2.0):
        self.port, self.baud = port, baud
        self.on_message = on_message or (lambda d: None)
        self._factory = serial_factory
        self.reconnect_s = reconnect_s
        self._ser = None
        self._wlock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.connected = False
        self.lines_ok = 0
        self.lines_bad = 0
        self.connects = 0

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="esp32", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._close()
        if self._thread:
            self._thread.join(timeout=3)

    def send(self, line: str) -> bool:
        with self._wlock:
            ser = self._ser
            if ser is None:
                return False
            try:
                ser.write((line.strip() + "\n").encode("ascii"))
                return True
            except Exception as exc:  # noqa: BLE001 - unplugged while writing
                log.debug("ESP32 write failed: %s", exc)
                return False

    # ------------------------------------------------------------------ internals
    def _open(self):
        if self._factory is not None:
            return self._factory()
        import serial  # pyserial

        if "://" in self.port:
            return serial.serial_for_url(self.port, baudrate=self.baud, timeout=0.5)
        s = serial.Serial()
        s.port, s.baudrate, s.timeout = self.port, self.baud, 0.5
        s.dtr = False   # do not hold the ESP32 in reset / bootloader
        s.rts = False
        s.open()
        return s

    def _close(self) -> None:
        with self._wlock:
            ser, self._ser = self._ser, None
        if ser is not None:
            try:
                ser.close()
            except Exception:  # noqa: BLE001
                pass

    def _handle_bytes(self, buf: bytes) -> bytes:
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            d = parse_line(line)
            if d is not None:
                self.lines_ok += 1
                try:
                    self.on_message(d)
                except Exception:  # noqa: BLE001
                    log.exception("ESP32 message handler failed")
            elif line.strip():
                self.lines_bad += 1
        if len(buf) > MAX_LINE:   # garbage without newline (wrong baud rate)
            self.lines_bad += 1
            buf = b""
        return buf

    def _run(self) -> None:
        warned = False
        while not self._stop.is_set():
            try:
                ser = self._open()
            except Exception as exc:  # noqa: BLE001
                if not warned:
                    log.warning("ESP32 bridge not available on %s (%s): retrying every %.0f s",
                                self.port, exc, self.reconnect_s)
                    warned = True
                self._stop.wait(self.reconnect_s)
                continue
            warned = False
            with self._wlock:
                self._ser = ser
            self.connected = True
            self.connects += 1
            log.info("ESP32 bridge connected on %s", self.port)
            buf = b""
            try:
                while not self._stop.is_set():
                    chunk = ser.read(max(1, getattr(ser, "in_waiting", 0) or 1))
                    if chunk:
                        buf = self._handle_bytes(buf + chunk)
            except Exception as exc:  # noqa: BLE001 - SerialException / OSError when unplugged
                if not self._stop.is_set():
                    log.warning("ESP32 bridge lost on %s (%s): reconnecting", self.port, exc)
            finally:
                self.connected = False
                self._close()
            self._stop.wait(self.reconnect_s)
