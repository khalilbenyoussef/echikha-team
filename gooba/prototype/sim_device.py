"""Simulated prototype for the laptop: no hardware. Stands in for the ESP32 (GPS + IMU) and the camera.

  set DEVICE_KEY first (the same value as the server), then:
  python sim_device.py --server http://127.0.0.1:8080
  python sim_device.py --frames <folder of .jpg> --model none      (detections from the YOLO label files)

Telemetry: lawnmower track 40 x 30 m over the demo site near Bizerte, GPS noise about 2 m, fix true, 7-9 satellites,
small roll/pitch, yaw = track heading, source "sim". Frames are replayed from a folder (default: the Seaclear-unseen-40
test set, unzipped to a temporary folder). With a model, the detections are real model outputs on those frames.
"""
import argparse
import glob
import os
import shutil
import sys
import tempfile
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "underwater", "board"))   # the board decoder (board_bench.Ort)

import cv2  # noqa: E402

from devicelink import CLASSES, DEMO_LAT, DEMO_LON, Platform, RateLimit, SimNav, detection_payload  # noqa: E402

DEFAULT_ZIP = os.path.join(REPO, "underwater", "benchmark", "extra_test", "Seaclear-unseen-40.zip")
DEFAULT_MODEL = os.path.join(REPO, "underwater", "models", "yolo26n_seed0.onnx")


def label_boxes(image_path, width, height):
    """YOLO labels next to the frame (same folder, or images/ -> labels/); boxes or polygons -> [cls, 1.0, x1, y1, x2, y2]."""
    stem = os.path.splitext(os.path.basename(image_path))[0]
    folder = os.path.dirname(image_path)
    for path in (os.path.join(folder, stem + ".txt"), os.path.join(os.path.dirname(folder), "labels", stem + ".txt")):
        if os.path.exists(path):
            break
    else:
        return []
    out = []
    with open(path) as f:
        for line in f:
            v = line.split()
            if len(v) == 5:
                c, cx, cy, w, h = int(v[0]), *map(float, v[1:])
                out.append([c, 1.0, (cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height])
            elif len(v) > 5:
                xs, ys = [float(x) * width for x in v[1::2]], [float(y) * height for y in v[2::2]]
                out.append([int(v[0]), 1.0, min(xs), min(ys), max(xs), max(ys)])
    return out


def load_detector(path):
    if path.lower() == "none":
        return None
    if not os.path.exists(path):
        raise SystemExit("model not found: " + path)
    if path.lower().endswith(".onnx"):
        from board_bench import Ort
        return Ort(path, False)                                  # onnxruntime, CPU on the laptop
    from board_bench import Ultra
    return Ultra(path, 640)                                      # .pt or other formats through Ultralytics


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--key", default=os.environ.get("DEVICE_KEY", ""), help="default: the DEVICE_KEY environment variable")
    ap.add_argument("--frames", default="", help="folder of .jpg (default: Seaclear-unseen-40, unzipped to a temp folder)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=".onnx (onnxruntime CPU), .pt (Ultralytics) or none (label files)")
    ap.add_argument("--rate", type=float, default=1.0, help="frames and telemetry posts per second")
    ap.add_argument("--conf", type=float, default=0.4, help="minimum confidence posted")
    ap.add_argument("--max-det-per-s", type=int, default=2)
    ap.add_argument("--device-id", default="sim-01")
    ap.add_argument("--lat", type=float, default=DEMO_LAT)
    ap.add_argument("--lon", type=float, default=DEMO_LON)
    ap.add_argument("--speed", type=float, default=1.0, help="m/s along the lawnmower track")
    ap.add_argument("--seconds", type=float, default=0, help="stop after this long (0 = run until Ctrl+C)")
    a = ap.parse_args()
    if not a.key:
        raise SystemExit("no device key: set DEVICE_KEY (the same value the server was started with) or pass --key")

    tmp = None
    try:
        folder = a.frames
        if not folder:
            tmp = tempfile.mkdtemp(prefix="sim_frames_")
            with zipfile.ZipFile(DEFAULT_ZIP) as z:
                z.extractall(tmp)
            folder = tmp
        frames = sorted(glob.glob(os.path.join(folder, "**", "*.jpg"), recursive=True))
        if not frames:
            raise SystemExit("no .jpg frames in " + folder)
        detector = load_detector(a.model)
        print("{} frames from {}; detections from {}".format(
            len(frames), a.frames or DEFAULT_ZIP, "label files (conf 1.0)" if detector is None else a.model), flush=True)

        platform, nav, limit = Platform(a.server, a.key), SimNav(a.lat, a.lon, speed=a.speed), RateLimit(a.max_det_per_s)
        period, fps, i, posted, last_print = 1.0 / a.rate, 0.0, 0, 0, 0.0
        started = next_tick = time.time()
        while not a.seconds or time.time() - started < a.seconds:
            image = cv2.imread(frames[i % len(frames)])
            i += 1
            if image is None:
                continue
            t0 = time.perf_counter()
            found = label_boxes(frames[(i - 1) % len(frames)], image.shape[1], image.shape[0]) if detector is None \
                else detector(image, a.conf, 0.7)[0]
            dt = time.perf_counter() - t0
            if detector is not None and dt > 0:
                fps = 1.0 / dt if not fps else 0.8 * fps + 0.2 / dt
            state = nav.sample()
            platform.send("telemetry", dict(state, device_id=a.device_id, t=round(time.time(), 3), source="sim", camera="frames",
                                            fps=round(fps, 1) if detector is not None else None))
            for c, conf, x1, y1, x2, y2 in sorted(found, key=lambda d: -d[1]):
                if conf < a.conf or not limit.allow():
                    break
                platform.send("detection", detection_payload(a.device_id, state, CLASSES[c], conf, x1, y1, x2, y2, image))
                posted += 1
            if time.time() - last_print > 5:
                last_print = time.time()
                print("frame {}  {:.6f},{:.6f}  heading {:5.1f}  detections posted {}  sent {} failed {}{}".format(
                    i, state["lat"], state["lon"], state["heading_deg"], posted, platform.sent, platform.failed,
                    "  ({:.1f} model FPS)".format(fps) if detector is not None else ""), flush=True)
            next_tick += period
            time.sleep(max(0.0, next_tick - time.time()))
        deadline = time.time() + 5                                # let the queue drain before exiting
        while not platform.q.empty() and time.time() < deadline:
            time.sleep(0.1)
        time.sleep(0.5)
        print("done: sent {}, failed {}".format(platform.sent, platform.failed), flush=True)
    except KeyboardInterrupt:
        print("stopped", flush=True)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
