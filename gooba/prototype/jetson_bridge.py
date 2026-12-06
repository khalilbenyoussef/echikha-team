"""Jetson Nano bridge (Python 3.8, docker image ultralytics/ultralytics:latest-jetson-jetpack4). Start it with run_bridge.sh.

  ESP32-S3 --USB serial, JSON lines--> this bridge (webcam + YOLO26n TensorRT engine) --HTTP--> platform map

  python3 jetson_bridge.py --server http://<laptop>:8090 --model /work/models/yolo26n_seed0_best.engine
      --serial /dev/ttyACM0      ESP32 telemetry (default); reconnects when the cable is pulled
      --no-serial                simulated GPS/IMU (marked SIM on the map) with the real webcam
      --no-camera --frames DIR   frames from a folder instead of the webcam

Telemetry is posted once a second; each detection with conf >= 0.4 (at most 2 per second) is posted with a 320 px JPEG.
Without a GPS fix the bridge keeps posting fix=false at --fallback-lat/--fallback-lon (the map shows NO FIX). It never
reports fix=true unless the ESP32 does.
"""
import argparse
import glob
import json
import math
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cv2  # noqa: E402

from devicelink import CLASSES, DEMO_LAT, DEMO_LON, Platform, RateLimit, SimNav, detection_payload  # noqa: E402

NUMBERS = ("sats", "hdop", "speed_ms", "heading_deg", "roll_deg", "pitch_deg", "yaw_deg", "temp_c")
SERIAL_STALE_S = 3.0


def num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def parse_line(line):
    """One ESP32 JSON line -> dict, or None for noise (boot messages, partial lines)."""
    try:
        d = json.loads(line.decode("utf-8", "replace").strip())
    except ValueError:
        return None
    return d if isinstance(d, dict) else None


def compose_telemetry(raw, fallback, source):
    """Telemetry from the latest ESP32 line (or None). fix only when the ESP32 says so and gives a position."""
    raw = raw or {}
    lat, lon = num(raw.get("lat")), num(raw.get("lon"))
    fix = raw.get("fix") is True and lat is not None and lon is not None and abs(lat) <= 90 and abs(lon) <= 180 \
        and not (lat == 0 and lon == 0)
    out = {k: num(raw.get(k)) for k in NUMBERS}
    out.update(lat=lat if fix else fallback[0], lon=lon if fix else fallback[1], fix=fix, source=source)
    return out


class SerialReader(threading.Thread):
    """Keeps the latest JSON line from the ESP32. pyserial if installed, else a raw termios reader (Linux)."""

    def __init__(self, port, baud):
        threading.Thread.__init__(self, daemon=True)
        self.port, self.baud = port, baud
        self.latest, self.at, self.lines, self.connected, self._warned = None, 0.0, 0, False, 0.0

    def fresh(self):
        return self.latest if self.at and time.time() - self.at < SERIAL_STALE_S else None

    def run(self):
        while True:
            try:
                for line in self._lines():
                    d = parse_line(line)
                    if d is not None:
                        self.latest, self.at, self.lines = d, time.time(), self.lines + 1
            except Exception as e:                              # unplugged, permission, busy: retry
                if time.time() - self._warned > 5:
                    self._warned = time.time()
                    print("serial {}: {}: {} (retrying every second)".format(self.port, type(e).__name__, e), flush=True)
            self.connected = False
            time.sleep(1.0)

    def _lines(self):
        buf = b""
        for chunk in self._chunks():
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                yield line
            buf = buf[-4096:]                                    # no newline for a long time: keep the tail only

    def _chunks(self):
        try:
            import serial
        except ImportError:
            serial = None
        if serial is not None:
            with serial.Serial(self.port, self.baud, timeout=0.5) as s:
                self._up()
                while True:
                    yield s.read(max(1, s.in_waiting))
        else:
            import select
            import termios
            import tty
            fd = os.open(self.port, os.O_RDONLY | os.O_NOCTTY)
            try:
                tty.setraw(fd)
                attrs = termios.tcgetattr(fd)
                attrs[4] = attrs[5] = getattr(termios, "B{}".format(self.baud))
                termios.tcsetattr(fd, termios.TCSANOW, attrs)
                self._up()
                while True:
                    if select.select([fd], [], [], 0.5)[0]:
                        data = os.read(fd, 1024)
                        if not data:
                            raise OSError("device closed")
                        yield data
            finally:
                os.close(fd)

    def _up(self):
        self.connected = True
        print("serial {}: connected".format(self.port), flush=True)


class Camera:
    """USB webcam through OpenCV/V4L2 at 640x480; reopens it if frames stop."""

    def __init__(self, index, width, height):
        self.index, self.width, self.height, self.cap, self.fails = index, width, height, None, 0
        self.open()

    def open(self):
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(self.index, cv2.CAP_V4L2) if hasattr(cv2, "CAP_V4L2") else cv2.VideoCapture(self.index)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        print("camera {}: {}".format(self.index, "open" if self.cap.isOpened() else "NOT open"), flush=True)

    def read(self):
        ok, frame = self.cap.read()
        if ok and frame is not None:
            self.fails = 0
            return frame
        self.fails += 1
        if self.fails % 20 == 0:
            print("camera {}: no frames, reopening".format(self.index), flush=True)
            time.sleep(1.0)
            self.open()
        return None


class Folder:
    def __init__(self, folder, fps):
        self.files = sorted(glob.glob(os.path.join(folder, "**", "*.jpg"), recursive=True) +
                            glob.glob(os.path.join(folder, "**", "*.png"), recursive=True))
        if not self.files:
            raise SystemExit("no .jpg/.png frames in " + folder)
        self.i, self.period, self.next = 0, 1.0 / fps, time.time()
        print("frames: {} images from {} at {} FPS".format(len(self.files), folder, fps), flush=True)

    def read(self):
        time.sleep(max(0.0, self.next - time.time()))
        self.next = max(self.next + self.period, time.time() - self.period)
        frame = cv2.imread(self.files[self.i % len(self.files)])
        self.i += 1
        return frame


class Detector:
    """The TensorRT engine (or .onnx / .pt) through Ultralytics, as on the board benchmark."""

    def __init__(self, path, imgsz, conf):
        if not os.path.exists(path):
            raise SystemExit("model not found: {} (build the engine with underwater/jetson/build_engines.sh)".format(path))
        from ultralytics import YOLO
        self.model, self.imgsz, self.conf = YOLO(path, task="detect"), imgsz, conf
        names = getattr(self.model, "names", None) or {}
        self.names = [names.get(i, CLASSES[i] if i < len(CLASSES) else str(i)) for i in range(max(len(names), len(CLASSES)))] \
            if isinstance(names, dict) else list(names)

    def __call__(self, frame):
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        return [[int(c), float(s)] + [float(v) for v in b]
                for b, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True, help="http://<laptop LAN IP>:8090")
    ap.add_argument("--key", default=os.environ.get("DEVICE_KEY", ""), help="default: the DEVICE_KEY environment variable")
    ap.add_argument("--model", default="/work/models/yolo26n_seed0_best.engine")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--max-det-per-s", type=int, default=2)
    ap.add_argument("--device-id", default="nano-01")
    ap.add_argument("--serial", default="/dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--no-serial", action="store_true", help="simulated GPS/IMU (source sim) with the real camera")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--no-camera", action="store_true", help="frames from --frames instead of the webcam")
    ap.add_argument("--frames", default="/work/data/test/images")
    ap.add_argument("--frames-fps", type=float, default=10.0)
    ap.add_argument("--fallback-lat", type=float, default=DEMO_LAT)
    ap.add_argument("--fallback-lon", type=float, default=DEMO_LON)
    ap.add_argument("--seconds", type=float, default=0, help="stop after this long (0 = run until Ctrl+C)")
    a = ap.parse_args()
    if not a.key:
        raise SystemExit("no device key: export DEVICE_KEY (the same value as on the laptop server) or pass --key")

    platform = Platform(a.server, a.key)
    fallback = (a.fallback_lat, a.fallback_lon)
    sim = SimNav(a.fallback_lat, a.fallback_lon) if a.no_serial else None
    reader = None
    if not a.no_serial:
        reader = SerialReader(a.serial, a.baud)
        reader.start()
    camera_kind = "frames" if a.no_camera else "webcam"

    def telemetry(fps):
        if sim is not None:
            out = dict(sim.sample(), source="sim")
        else:
            out = compose_telemetry(reader.fresh(), fallback, "hw")
        out.update(device_id=a.device_id, t=round(time.time(), 3), fps=round(fps, 1), camera=camera_kind)
        return out

    first = telemetry(0.0)                                       # check the link once, synchronously, with a clear message
    print("platform {}: {}".format(a.server, "OK" if platform.post("telemetry", first) else "NOT reachable yet (" + platform.last_error + ")"),
          flush=True)
    print("loading", a.model, flush=True)
    detector = Detector(a.model, a.imgsz, a.conf)
    source = Folder(a.frames, a.frames_fps) if a.no_camera else Camera(a.camera, 640, 480)
    limit = RateLimit(a.max_det_per_s)
    fps, frames, posted = 0.0, 0, 0
    started = last_tel = last_print = time.time()
    last_frame = time.perf_counter()
    try:
        while not a.seconds or time.time() - started < a.seconds:
            frame = source.read()
            if frame is None:
                continue
            found = detector(frame)
            now_p = time.perf_counter()
            dt, last_frame = now_p - last_frame, now_p
            fps = (1.0 / dt if not fps else 0.9 * fps + 0.1 / dt) if dt > 0 else fps
            frames += 1
            state = telemetry(fps)
            if time.time() - last_tel >= 1.0:
                last_tel = time.time()
                platform.send("telemetry", state)
            for c, conf, x1, y1, x2, y2 in sorted(found, key=lambda d: -d[1]):
                if conf < a.conf or not limit.allow():
                    break
                name = detector.names[c] if c < len(detector.names) else str(c)
                platform.send("detection", detection_payload(a.device_id, state, name, conf, x1, y1, x2, y2, frame))
                posted += 1
            if time.time() - last_print > 5:
                last_print = time.time()
                ser = "sim" if reader is None else "{} lines, {}".format(
                    reader.lines, "fix" if state["fix"] else "NO FIX" if reader.fresh() else "no data")
                print("{:5.1f} FPS  frames {}  detections posted {}  serial: {}  sent {} failed {}".format(
                    fps, frames, posted, ser, platform.sent, platform.failed), flush=True)
    except KeyboardInterrupt:
        print("stopped", flush=True)


if __name__ == "__main__":
    main()
