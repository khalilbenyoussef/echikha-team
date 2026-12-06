"""Benchmark and stress test on Jetson Nano B01 (Python 3.6) or Raspberry Pi 5. Needs numpy, OpenCV and one engine.

  python3 board_bench.py --model model.onnx                      speed, RAM, temperature
  python3 board_bench.py --model model.onnx --fp16               Jetson: TensorRT in FP16
  python3 board_bench.py --model model_ncnn_model                Pi 5: NCNN through Ultralytics
  python3 board_bench.py --model model.onnx --minutes 10         adds the stress test
  python3 board_bench.py --model model.onnx --predict images     writes predictions.json (score it on the PC)
  python3 board_bench.py --watts 6.8 --result result_x.json      adds energy from the USB wattmeter reading
Every number in the report is measured in that run, except the wattmeter reading that you type in.
"""
import argparse
import glob
import json
import os
import platform
import re
import subprocess
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def read(path):
    try:
        with open(path) as f:
            return f.read().strip().replace("\x00", "")
    except (OSError, IOError, UnicodeDecodeError):
        return None


def command(*args):
    try:
        p = subprocess.run(list(args), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10)
        return p.stdout.decode("utf-8", "replace").strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def temperature():
    values = []
    for zone in glob.glob("/sys/class/thermal/thermal_zone*"):
        name, value = read(zone + "/type"), read(zone + "/temp")
        # PMIC-Die on the Jetson always reads 100 C and is not a real temperature
        if value and value.isdigit() and "PMIC" not in (name or "") and 0 < int(value) < 150000:
            values.append(int(value) / 1000.0)
    return max(values) if values else None


def clocks():
    out = {}
    cpu = read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    gpu = read("/sys/devices/gpu.0/devfreq/57000000.gpu/cur_freq")
    if cpu:
        out["cpu_mhz"] = int(cpu) // 1000
    if gpu:
        out["gpu_mhz"] = int(gpu) // 1000000
    flags = command("vcgencmd", "get_throttled")          # Raspberry Pi only; 0x0 means never throttled
    if flags:
        out["throttled_flags"] = flags.split("=")[-1]
    return out


def ram_used_mb():
    text = read("/proc/meminfo")
    if not text:
        return None
    info = dict((l.split(":")[0], int(l.split()[1])) for l in text.splitlines() if len(l.split()) > 1)
    return (info["MemTotal"] - info["MemAvailable"]) // 1024


def peak_process_mb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    except ImportError:
        return None


def sensor_watts():
    """Jetson Nano: INA3221 board input. Raspberry Pi 5: sum of the PMIC rails (chip side only, NOT the whole board)."""
    for pattern in ("/sys/bus/i2c/drivers/ina3221x/*/iio:device*/in_power0_input",
                    "/sys/bus/i2c/drivers/ina3221x/*/iio_device/in_power0_input"):
        for path in glob.glob(pattern):
            value = read(path)
            if value and value.isdigit():
                return int(value) / 1000.0, "INA3221 on-board sensor, board input"
    text = command("vcgencmd", "pmic_read_adc")
    if text:
        amps, volts = {}, {}
        for name, kind, value in re.findall(r"(\w+)_(A|V) (?:current|volt)\(\d+\)=([0-9.]+)", text):
            (amps if kind == "A" else volts)[name] = float(value)
        total = sum(amps[n] * volts[n] for n in amps if n in volts)
        if total > 0:
            return total, "Pi 5 PMIC rails, chip side only (use the USB meter for the board)"
    return None, None


def size_mb(path):
    if os.path.isdir(path):
        return sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path)) / 1e6
    return os.path.getsize(path) / 1e6


def letterbox(image, size):
    h, w = image.shape[:2]
    r = min(size / float(h), size / float(w))
    nw, nh = int(w * r + 0.5), int(h * r + 0.5)
    top, left = int((size - nh) / 2 - 0.1 + 0.5), int((size - nw) / 2 - 0.1 + 0.5)
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, r, left, top


class Ort:
    def __init__(self, path, fp16):
        import onnxruntime as ort
        have = ort.get_available_providers()
        providers = [p for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider") if p in have]
        cache = os.path.join(HERE, "trt_cache", os.path.splitext(os.path.basename(path))[0] + ("_fp16" if fp16 else "_fp32"))
        trt = {"trt_engine_cache_enable": "1", "trt_engine_cache_path": cache}
        if fp16:
            trt["trt_fp16_enable"] = "1"
        if "TensorrtExecutionProvider" in providers and not os.path.isdir(cache):
            os.makedirs(cache)
            print("first TensorRT start for this model: building the engine can take several minutes", flush=True)
        options = [trt if p == "TensorrtExecutionProvider" else {} for p in providers]
        if fp16 and "TensorrtExecutionProvider" not in providers:
            raise SystemExit("--fp16 needs TensorRT. Available here: {}".format(have))
        try:
            self.session = ort.InferenceSession(path, providers=providers, provider_options=options)
        except TypeError:
            if fp16:
                raise SystemExit("this onnxruntime cannot pass the FP16 option to TensorRT")
            self.session = ort.InferenceSession(path, providers=providers)
        inp = self.session.get_inputs()[0]
        self.input, self.size = inp.name, int(inp.shape[2])
        self.half = "float16" in inp.type
        self.engine = "onnxruntime " + ort.__version__ + " / " + self.session.get_providers()[0] + (" FP16" if fp16 or self.half else " FP32")

    def __call__(self, image, conf, iou):
        canvas, r, left, top = letterbox(image, self.size)
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float16 if self.half else np.float32) / 255.0
        start = time.perf_counter()
        out = self.session.run(None, {self.input: blob})[0].astype(np.float32)
        infer = time.perf_counter() - start
        if out.shape[-1] == 6:                              # end-to-end head (YOLO26): x1 y1 x2 y2 conf class
            d = out[0][out[0][:, 4] > conf]
            boxes, scores, classes = d[:, :4], d[:, 4], d[:, 5].astype(int)
        else:                                               # (4 + classes, anchors): needs NMS
            o = out[0]
            scores = o[4:].max(0)
            keep = np.nonzero(scores > conf)[0]
            keep = keep[np.argsort(-scores[keep])][:3000]
            classes, scores = o[4:, keep].argmax(0), scores[keep]
            cx, cy, w, h = o[0:4, keep]
            boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
            if len(keep):
                shifted = boxes + classes[:, None] * 4096.0  # per-class suppression
                xywh = np.concatenate([shifted[:, :2], shifted[:, 2:] - shifted[:, :2]], 1)
                idx = np.array(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), conf, iou)).reshape(-1)[:300].astype(int)
                boxes, scores, classes = boxes[idx], scores[idx], classes[idx]
        h0, w0 = image.shape[:2]
        found = []
        for b, s, c in zip(boxes, scores, classes):
            x1, x2 = [min(max((float(v) - left) / r, 0.0), float(w0)) for v in (b[0], b[2])]
            y1, y2 = [min(max((float(v) - top) / r, 0.0), float(h0)) for v in (b[1], b[3])]
            found.append([int(c), float(s), x1, y1, x2, y2])
        return found, infer


class Ultra:
    """Raspberry Pi 5: NCNN (or any format Ultralytics loads)."""

    def __init__(self, path, size):
        import ultralytics
        from ultralytics import YOLO
        self.model, self.size = YOLO(path, task="detect"), size
        self.engine = "ultralytics " + ultralytics.__version__ + " / " + os.path.basename(path.rstrip("/\\"))

    def __call__(self, image, conf, iou):
        r = self.model.predict(image, imgsz=self.size, conf=conf, iou=iou, verbose=False)[0]
        found = [[int(c), float(s)] + [float(v) for v in b]
                 for b, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]
        return found, r.speed["inference"] / 1000.0


def stats(values):
    a = np.array(values) * 1000
    return {"mean_ms": round(float(a.mean()), 2), "p50_ms": round(float(np.percentile(a, 50)), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2)}


def speed(engine, frames, runs, warmup, conf, iou):
    total, infer = [], []
    power = []
    for i in range(warmup + runs):
        if i >= warmup and i % 10 == 0:
            watts = sensor_watts()[0]
            if watts:
                power.append(watts)
        start = time.perf_counter()
        _, t = engine(frames[i % len(frames)], conf, iou)
        if i >= warmup:
            total.append(time.perf_counter() - start)
            infer.append(t)
    return {"images": runs, "pipeline": stats(total), "inference": stats(infer),
            "fps": round(1000.0 / stats(total)["mean_ms"], 2),
            "sensor_watts": round(float(np.mean(power)), 2) if power else None, "sensor": sensor_watts()[1]}


def stress(engine, frames, minutes, conf, iou):
    begin, mark, times, windows, count = time.time(), time.time(), [], [], 0
    power, last_power = [], 0.0
    print("STRESS TEST: read the USB wattmeter after the first minute and note the value", flush=True)
    while time.time() - begin < minutes * 60:
        start = time.perf_counter()
        engine(frames[count % len(frames)], conf, iou)
        times.append(time.perf_counter() - start)
        count += 1
        if time.time() - last_power >= 2:
            last_power, watts = time.time(), sensor_watts()[0]
            if watts:
                power.append(watts)
        if time.time() - mark >= 30:
            w = {"at_s": int(time.time() - begin), "fps": round(1000.0 / stats(times)["mean_ms"], 2),
                 "p95_ms": stats(times)["p95_ms"], "temperature_c": temperature()}
            w.update(clocks())
            if power:
                w["sensor_watts"] = round(float(np.mean(power)), 2)
            power = []
            windows.append(w)
            print("  ", w, flush=True)
            times, mark = [], time.time()
    if times:
        w = {"at_s": int(time.time() - begin), "fps": round(1000.0 / stats(times)["mean_ms"], 2),
             "p95_ms": stats(times)["p95_ms"], "temperature_c": temperature()}
        w.update(clocks())
        if power:
            w["sensor_watts"] = round(float(np.mean(power)), 2)
        windows.append(w)
    return {"minutes": minutes, "images": count, "seconds": time.time() - begin,
            "fps": round(count / (time.time() - begin), 2), "windows": windows}


def markdown(r):
    s, e = r["speed"], r.get("energy")
    lines = ["# " + r["model"] + " on " + r["board"], "",
             "- Date {}; engine {}; input {} x {}".format(r["date"], r["engine"], r["input"], r["input"]),
             "- Power mode: {}".format((r.get("power_mode") or "not reported").replace("\n", " ")),
             "- Model size {:.1f} MB".format(r["model_mb"]),
             "- RAM: system used {} MB before loading, {} MB while running; process peak {} MB".format(
                 r["ram_before_mb"], r["ram_running_mb"], r["process_peak_mb"]),
             "- Temperature: {} C before, {} C after".format(r["temperature_before_c"], r["temperature_after_c"]), "",
             "| | mean ms | p50 ms | p95 ms |", "|---|---|---|---|",
             "| model only | {mean_ms} | {p50_ms} | {p95_ms} |".format(**s["inference"]),
             "| whole pipeline | {mean_ms} | {p50_ms} | {p95_ms} |".format(**s["pipeline"]), "",
             "**FPS (whole pipeline): {}** over {} images".format(s["fps"], s["images"])]
    if e:
        lines += ["", "Energy (USB wattmeter, typed in): {} W, {} J per image, {} FPS per W (at {} FPS, {})".format(
            e["watts"], e["joules_per_image"], e["fps_per_watt"], e["fps_used"], e["from"])]
    if s.get("sensor_watts"):
        lines += ["", "On-board sensor ({}): {} W during the speed run, {} J per image".format(
            s["sensor"], s["sensor_watts"], round(s["sensor_watts"] / s["fps"], 4))]
    if "stress" in r:
        lines += ["", "## Stress test, {} minutes, {} images".format(r["stress"]["minutes"], r["stress"]["images"]), "",
                  "| after s | FPS | p95 ms | temperature C | clocks / throttle flags |", "|---|---|---|---|---|"]
        for w in r["stress"]["windows"]:
            rest = ", ".join("{}={}".format(k, w[k]) for k in ("cpu_mhz", "gpu_mhz", "throttled_flags", "sensor_watts") if k in w)
            lines.append("| {} | {} | {} | {} | {} |".format(w["at_s"], w["fps"], w["p95_ms"], w["temperature_c"], rest or "not read"))
    return "\n".join(lines) + "\n"


def save(r, path):
    with open(path, "w") as f:
        json.dump(r, f, indent=1)
    with open(os.path.splitext(path)[0] + ".md", "w") as f:
        f.write(markdown(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--images", default=os.path.join(HERE, "images"))
    ap.add_argument("--engine", choices=("auto", "ort", "ultralytics"), default="auto")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--minutes", type=float, default=0)
    ap.add_argument("--predict", help="folder of images: write predictions.json and stop")
    ap.add_argument("--watts", type=float)
    ap.add_argument("--result")
    a = ap.parse_args()
    if a.watts is not None:
        with open(a.result) as f:
            r = json.load(f)
        fps = r["stress"]["fps"] if "stress" in r else r["speed"]["fps"]
        r["energy"] = {"fps_used": fps, "from": "stress test" if "stress" in r else "short speed run", "watts": a.watts, "joules_per_image": round(a.watts / fps, 4), "fps_per_watt": round(fps / a.watts, 3)}
        save(r, a.result)
        print(markdown(r))
        return
    if not a.model:
        ap.error("--model is needed")
    ram_before, temp_before = ram_used_mb(), temperature()
    kind = a.engine if a.engine != "auto" else ("ort" if a.model.endswith(".onnx") else "ultralytics")
    engine = Ort(a.model, a.fp16) if kind == "ort" else Ultra(a.model, a.size)
    print("engine:", engine.engine, flush=True)
    if "CPUExecutionProvider" in engine.engine and os.path.exists("/etc/nv_tegra_release"):
        print("WARNING: on a Jetson but running on the CPU. Install the GPU build of onnxruntime.", flush=True)
    paths = sorted(glob.glob(os.path.join(a.predict or a.images, "*.jpg")))
    if not paths:
        raise SystemExit("no .jpg images in " + (a.predict or a.images))
    tag = os.path.splitext(os.path.basename(a.model.rstrip("/\\")))[0] + ("_fp16" if a.fp16 else "")
    if a.predict:
        preds = {}
        for i, p in enumerate(paths):
            preds[os.path.splitext(os.path.basename(p))[0]] = engine(cv2.imread(p), 0.001, a.iou)[0]
            if i % 50 == 0:
                print(i, "/", len(paths), flush=True)
        out = os.path.join(HERE, "predictions_" + tag + ".json")
        with open(out, "w") as f:
            json.dump({"engine": engine.engine, "predictions": preds}, f)
        print("written", out)
        return
    frames = [cv2.imread(p) for p in paths[:50]]
    result = {"model": tag, "board": read("/proc/device-tree/model") or platform.platform(), "engine": engine.engine,
              "date": time.strftime("%Y-%m-%d %H:%M"), "input": engine.size, "python": platform.python_version(),
              "power_mode": command("nvpmodel", "-q"), "model_mb": size_mb(a.model),
              "ram_before_mb": ram_before, "temperature_before_c": temp_before}
    result["speed"] = speed(engine, frames, a.runs, a.warmup, a.conf, a.iou)
    if a.minutes:
        result["stress"] = stress(engine, frames, a.minutes, a.conf, a.iou)
    result.update({"ram_running_mb": ram_used_mb(), "process_peak_mb": peak_process_mb(),
                   "temperature_after_c": temperature()})
    out = os.path.join(HERE, "result_{}_{}.json".format(tag, time.strftime("%H%M%S")))
    save(result, out)
    print(markdown(result))
    print("written", out)


if __name__ == "__main__":
    main()
