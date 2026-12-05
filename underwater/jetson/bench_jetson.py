#!/usr/bin/env python3
"""Jetson Nano B01 benchmark of TensorRT engines (JetPack 4.6 / TensorRT 8.2, run inside
ultralytics/ultralytics:latest-jetson-jetpack4). Python 3.8 compatible.

For each engine: 640x640, batch 1, test images preloaded in RAM, 30 warm-up + 300 timed runs:
  (a) TensorRT inference only   (Ultralytics' CUDA-synchronised 'inference' timer)
  (b) end-to-end                (wall clock of [uw colour correction] + predict(): letterbox pre-process +
                                 inference + NMS + results)
plus RAM (process RSS + system), GPU/CPU temperature and clocks before/after (throttling check),
board power POM_5V_IN (tegrastats or INA3221 sysfs) as a cross-check of the USB wattmeter reading you type in
(-> J/image and FPS/W), model size, params and GFLOPs. Writes <out>/bench_jetson_<engine stem>.json.

    python3 bench_jetson.py --engines models/*.engine --images data/test/images --out out
    python3 bench_jetson.py --engines models/yolo11n_seed0_best.engine --images data/test/images --watts 6.8
    python3 bench_jetson.py --engines models/yolo26n_A1_seed0_best.engine --images data/test/images --preproc uw

--preproc auto (default): "uw" for engines trained on corrected images (name contains _A1 or _A3, see the ablation
ids in benchmark/src/common/results.py), "none" otherwise. With "uw", common/underwater.py correct() runs on every
raw test image INSIDE the timed end-to-end loop (needs underwater.py next to this script or in
../benchmark/src/common/).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

TARGET_FPS, TARGET_P95_MS = 30.0, 40.0  # jury: full points at 640x640
UW_RUN = re.compile(r"_A[13](?:_|$)")      # ablation runs trained on uw-corrected images


def load_underwater():
    """Import underwater.py by file path: putting benchmark/src/common on sys.path would let its profile.py
    shadow the standard-library profile module (imported by torch)."""
    import importlib.util
    here = Path(__file__).resolve().parent
    for d in (here, here.parent / "benchmark" / "src" / "common"):
        f = d / "underwater.py"
        if f.is_file():
            spec = importlib.util.spec_from_file_location("underwater_preproc", str(f))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise SystemExit("--preproc uw: underwater.py not found. Copy underwater/benchmark/src/common/underwater.py "
                     "next to bench_jetson.py")


def resolve_preproc(arg, engine):
    if arg != "auto":
        return arg
    return "uw" if UW_RUN.search(Path(engine).stem) else "none"


# ------------------------------------------------------------------------------------------- board probes
def _read(path, cast=int):
    try:
        return cast(Path(path).read_text().strip())
    except Exception:  # noqa: BLE001
        return None


def thermal_zones():
    out = {}
    for z in sorted(glob.glob("/sys/devices/virtual/thermal/thermal_zone*")):
        name, t = _read(z + "/type", str), _read(z + "/temp")
        if name and t is not None:
            out[name] = round(t / 1000.0, 1)
    return out


def gpu_devfreq():
    for d in glob.glob("/sys/class/devfreq/*.gpu") + glob.glob("/sys/devices/gpu.0/devfreq/*"):
        cur, mx = _read(d + "/cur_freq"), _read(d + "/max_freq")
        if cur:
            return {"cur_mhz": round(cur / 1e6), "max_mhz": round(mx / 1e6) if mx else None}
    return {}


def cpu_freqs():
    cur = [_read(p) for p in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"))]
    mx = [_read(p) for p in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/cpuinfo_max_freq"))]
    cur, mx = [c for c in cur if c], [m for m in mx if m]
    return {"cur_mhz": [round(c / 1000) for c in cur], "max_mhz": round(max(mx) / 1000) if mx else None}


def ina_power_mw():
    """INA3221 rails of the Nano: channel 0 = POM_5V_IN (whole board), 1 = GPU, 2 = CPU (mW)."""
    out = {}
    for dev in glob.glob("/sys/bus/i2c/drivers/ina3221x/*/iio:device*"):
        for ch in range(3):
            name, p = _read(f"{dev}/rail_name_{ch}", str), _read(f"{dev}/in_power{ch}_input")
            if p is not None:
                out[name or f"rail{ch}"] = p
    return out


def board_info():
    info = {"machine": platform.machine(), "python": platform.python_version()}
    rel = _read("/etc/nv_tegra_release", str)
    if rel:
        info["l4t"] = rel.splitlines()[0]
    model = _read("/proc/device-tree/model", str)
    if model:
        info["board"] = model.replace("\x00", "")
    try:
        import tensorrt as trt
        info["tensorrt"] = trt.__version__
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch
        info["torch"], info["cuda"] = torch.__version__, torch.version.cuda
    except Exception:  # noqa: BLE001
        pass
    try:
        import ultralytics
        info["ultralytics"] = ultralytics.__version__
    except Exception:  # noqa: BLE001
        pass
    if shutil.which("nvpmodel"):
        try:
            info["nvpmodel"] = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:  # noqa: BLE001
            pass
    return info


def snapshot():
    return {"temps_c": thermal_zones(), "gpu": gpu_devfreq(), "cpu": cpu_freqs(), "power_mw": ina_power_mw()}


# ------------------------------------------------------------------------------------------- tegrastats
TEGRA_RAM = re.compile(r"RAM (\d+)/(\d+)MB")
TEGRA_GR3D = re.compile(r"GR3D_FREQ (\d+)%(?:@(\d+))?")
TEGRA_TEMP = re.compile(r"(\w+)@(-?[\d.]+)C")
TEGRA_POW = re.compile(r"((?:POM|VDD)_\w+) (\d+)/(\d+)")


def parse_tegrastats(line):
    d = {}
    m = TEGRA_RAM.search(line)
    if m:
        d["ram_used_mb"], d["ram_total_mb"] = int(m.group(1)), int(m.group(2))
    m = TEGRA_GR3D.search(line)
    if m:
        d["gpu_load_pct"] = int(m.group(1))
        if m.group(2):
            d["gpu_mhz"] = int(m.group(2))
    temps = {k: float(v) for k, v in TEGRA_TEMP.findall(line)}
    if temps:
        d["temps_c"] = temps
    pw = {k: int(cur) for k, cur, _ in TEGRA_POW.findall(line)}
    if pw:
        d["power_mw"] = pw
    return d


class Monitor(threading.Thread):
    """Samples every `interval` s from (1) a tegrastats log written on the host (run_all.sh), (2) a tegrastats
    process, or (3) sysfs (always works inside the container). Phases are delimited with mark()."""

    def __init__(self, interval=0.5, tegrastats_log=None):
        super().__init__(daemon=True)
        self.interval, self.samples, self._stop_evt = interval, [], threading.Event()
        self.source, self._proc, self._log = "sysfs", None, None
        if tegrastats_log and Path(tegrastats_log).is_file():
            self._log = open(tegrastats_log, "r", errors="replace")
            self._log.seek(0, os.SEEK_END)
            self.source = "tegrastats-log"
        elif shutil.which("tegrastats"):
            try:
                self._proc = subprocess.Popen(["tegrastats", "--interval", str(int(interval * 1000))],
                                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
                self.source = "tegrastats"
            except Exception:  # noqa: BLE001
                self._proc = None
        try:
            import psutil
            self._ps = psutil.Process(os.getpid())
        except Exception:  # noqa: BLE001
            self._ps = None

    def _sysfs_sample(self):
        s = {"temps_c": thermal_zones(), "power_mw": ina_power_mw()}
        g = gpu_devfreq()
        if g:
            s["gpu_mhz"] = g["cur_mhz"]
        load = _read("/sys/devices/gpu.0/load")
        if load is not None:
            s["gpu_load_pct"] = load / 10.0
        try:
            import psutil
            vm = psutil.virtual_memory()
            s["ram_used_mb"], s["ram_total_mb"] = round((vm.total - vm.available) / 2**20), round(vm.total / 2**20)
        except Exception:  # noqa: BLE001
            pass
        return s

    def run(self):
        while not self._stop_evt.is_set():
            s = None
            if self._proc is not None:
                line = self._proc.stdout.readline()
                s = parse_tegrastats(line) if line else None
                if s is None:
                    self._proc, self.source = None, "sysfs"
            elif self._log is not None:
                line = self._log.readline()
                if line:
                    s = parse_tegrastats(line)
                else:
                    time.sleep(self.interval / 2)
                    continue
            if s is None:
                s = self._sysfs_sample()
                time.sleep(self.interval)
            if "gpu_mhz" not in s:  # tegrastats without @freq: add the devfreq clock
                g = gpu_devfreq()
                if g:
                    s["gpu_mhz"] = g["cur_mhz"]
            if self._ps is not None:
                s["rss_mb"] = round(self._ps.memory_info().rss / 2**20, 1)
            s["t"] = time.time()
            self.samples.append(s)

    def mark(self):
        return time.time()

    def window(self, t0, t1):
        w = [s for s in self.samples if t0 <= s["t"] <= t1] or self.samples[-3:]
        out = {"n_samples": len(w), "source": self.source}

        def agg(vals):
            vals = [v for v in vals if v is not None]
            return (round(statistics.mean(vals), 2), round(max(vals), 2), round(min(vals), 2)) if vals else (None,) * 3

        out["ram_used_mb_max"] = agg([s.get("ram_used_mb") for s in w])[1]
        out["ram_total_mb"] = next((s["ram_total_mb"] for s in w if s.get("ram_total_mb")), None)
        out["rss_mb_max"] = agg([s.get("rss_mb") for s in w])[1]
        out["gpu_load_pct_mean"] = agg([s.get("gpu_load_pct") for s in w])[0]
        out["gpu_mhz_mean"], out["gpu_mhz_max"], out["gpu_mhz_min"] = agg([s.get("gpu_mhz") for s in w])
        rails = {}
        for s in w:
            for k, v in s.get("power_mw", {}).items():
                rails.setdefault(k, []).append(v)
        out["power_w"] = {k: {"mean": round(statistics.mean(v) / 1000, 3), "max": round(max(v) / 1000, 3)}
                          for k, v in rails.items()}
        temps = {}
        for s in w:
            for k, v in s.get("temps_c", {}).items():
                temps.setdefault(k, []).append(v)
        out["temps_c_max"] = {k: max(v) for k, v in temps.items()}
        return out

    def stop(self):
        self._stop_evt.set()
        if self._proc is not None:
            self._proc.terminate()


def board_power_w(win):
    """POM_5V_IN (whole board input) mean W in a monitor window, if the rail exists."""
    for k, v in win.get("power_w", {}).items():
        if "5V_IN" in k.upper() or k.upper() in ("VDD_IN", "RAIL0"):
            return v["mean"]
    return None


# ------------------------------------------------------------------------------------------- model info
def model_stats(engine):
    """Size of engine / pt / onnx, params and GFLOPs from the matching .pt (engines carry no graph stats)."""
    e = Path(engine)
    stem = re.sub(r"_fp32$", "", e.stem)
    out = {"size_mb": {"engine": round(e.stat().st_size / 2**20, 2)}}
    for ext in (".pt", ".onnx"):
        p = e.with_name(stem + ext)
        if p.is_file():
            out["size_mb"][ext[1:]] = round(p.stat().st_size / 2**20, 2)
    pt = e.with_name(stem + ".pt")
    if pt.is_file():
        try:
            from ultralytics import YOLO
            from ultralytics.utils.torch_utils import get_flops
            net = YOLO(str(pt)).model.fuse()
            out["params_m"] = round(sum(p.numel() for p in net.parameters()) / 1e6, 3)
            out["gflops"] = round(float(get_flops(net, 640)), 2)
        except Exception as ex:  # noqa: BLE001
            out["stats_error"] = f"{type(ex).__name__}: {ex}"
    return out


# ------------------------------------------------------------------------------------------- benchmark
def load_images(folder, n):
    import cv2
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in exts)[:n]
    if not files:
        raise SystemExit(f"no images in {folder}")
    return [cv2.imread(str(p)) for p in files], [p.name for p in files]


def pct(v, q):
    return round(float(np.percentile(np.asarray(v), q)), 3)


def stats_ms(v):
    m = float(np.mean(v))
    return {"p50_ms": pct(v, 50), "p95_ms": pct(v, 95), "mean_ms": round(m, 3), "fps": round(1000.0 / m, 2)}


def ask_watts(model, kw, images, args, prep=None):
    """Keep the model (and the uw correction, if any) running in a background thread while you read the USB
    wattmeter."""
    if args.watts is not None:
        return args.watts, "argument"
    if args.no_prompt or not sys.stdin.isatty():
        return None, None
    stop = threading.Event()

    def loop():
        i = 0
        while not stop.is_set():
            img = images[i % len(images)]
            model.predict(prep(img) if prep else img, **kw)
            i += 1

    th = threading.Thread(target=loop, daemon=True)
    th.start()
    time.sleep(2.0)
    try:
        txt = input("    model is running: USB wattmeter reading in W (Enter to skip): ").strip().replace(",", ".")
    finally:
        stop.set()
        th.join(timeout=5)
    try:
        return (float(txt), "usb-wattmeter") if txt else (None, None)
    except ValueError:
        return None, None


def bench(engine, images, args, mon):
    from ultralytics import YOLO
    e = Path(engine)
    precision = "fp32" if e.stem.endswith("_fp32") else "fp16"
    preproc = resolve_preproc(args.preproc, e)
    prep = load_underwater().correct if preproc == "uw" else None
    print(f"\n=== {e.name} ({precision}, preproc {preproc})")
    model = YOLO(str(e), task="detect")
    kw = dict(imgsz=args.imgsz, device=0, conf=args.conf, iou=0.7, max_det=300, verbose=False)
    before = snapshot()
    for i in range(args.warmup):
        img = images[i % len(images)]
        model.predict(prep(img) if prep else img, **kw)
    pre, inf, post, e2e, uw_ms = [], [], [], [], []
    t0 = mon.mark()
    for i in range(args.runs):
        img = images[i % len(images)]
        a = time.perf_counter()
        if prep:  # colour correction of the raw frame, inside the end-to-end time
            img = prep(img)
            uw_ms.append((time.perf_counter() - a) * 1000.0)
        r = model.predict(img, **kw)[0]
        e2e.append((time.perf_counter() - a) * 1000.0)
        pre.append(r.speed["preprocess"])
        inf.append(r.speed["inference"])
        post.append(r.speed["postprocess"])
    t1 = mon.mark()
    after = snapshot()
    win = mon.window(t0, t1)
    watts, wsrc = ask_watts(model, kw, images, args, prep)
    res = {
        "model": e.stem, "engine": e.name, "precision": precision, "imgsz": args.imgsz, "batch": 1,
        "preproc": preproc,
        "conf": args.conf, "iou": 0.7, "protocol": f"{args.warmup} warm-up + {args.runs} runs, {len(images)} test "
                                                  "images preloaded in RAM (JPEG decode excluded)",
        "inference_only": stats_ms(inf),
        "end_to_end": dict(stats_ms(e2e), preprocess_ms=round(float(np.mean(pre)), 3),
                           postprocess_ms=round(float(np.mean(post)), 3)),
        "uw_correction": dict(stats_ms(uw_ms), included_in_end_to_end=True) if uw_ms else None,
        "ram": {"process_rss_mb_max": win["rss_mb_max"], "system_used_mb_max": win["ram_used_mb_max"],
                "system_total_mb": win["ram_total_mb"]},
        "thermal": {"before_c": before["temps_c"], "after_c": after["temps_c"], "max_during_c": win["temps_c_max"]},
        "clocks": {"gpu_before": before["gpu"], "gpu_after": after["gpu"], "gpu_mhz_min_during": win["gpu_mhz_min"],
                   "gpu_mhz_max_during": win["gpu_mhz_max"], "cpu_before": before["cpu"], "cpu_after": after["cpu"],
                   "gpu_load_pct_mean": win["gpu_load_pct_mean"]},
        "power": {"rails_w": win["power_w"], "pom_5v_in_w_mean": board_power_w(win), "source": win["source"]},
        "power_w_usb": watts, "power_w_usb_source": wsrc,
        "monitor_samples": win["n_samples"],
    }
    gmax = before["gpu"].get("max_mhz") or win["gpu_mhz_max"]
    gmin = win["gpu_mhz_min"]
    cpu_max = before["cpu"].get("max_mhz")
    cpu_after = after["cpu"].get("cur_mhz") or []
    res["throttling"] = {
        "gpu_clock_drop": bool(gmax and gmin and gmin < 0.95 * gmax),
        "cpu_clock_drop": bool(cpu_max and cpu_after and min(cpu_after) < 0.95 * cpu_max),
        "note": "with nvpmodel -m 0 + jetson_clocks the clocks are locked at max; a drop means thermal/power throttling",
    }
    p_ref = watts or res["power"]["pom_5v_in_w_mean"]
    fps = res["end_to_end"]["fps"]
    if p_ref:
        res["j_per_image"] = round(p_ref / fps, 4)
        res["fps_per_w"] = round(fps / p_ref, 3)
        res["energy_power_source"] = "usb-wattmeter" if watts else "POM_5V_IN"
    res.update(model_stats(e))
    res["jury"] = {"target": f"FPS >= {TARGET_FPS:.0f} and p95 < {TARGET_P95_MS:.0f} ms (end-to-end)",
                   "meets_target": fps >= TARGET_FPS and res["end_to_end"]["p95_ms"] < TARGET_P95_MS}
    print(f"    inference only: {res['inference_only']['fps']:.1f} FPS, p50 {res['inference_only']['p50_ms']:.1f} ms, "
          f"p95 {res['inference_only']['p95_ms']:.1f} ms")
    if uw_ms:
        print(f"    uw correction : p50 {res['uw_correction']['p50_ms']:.1f} ms, p95 {res['uw_correction']['p95_ms']:.1f} ms "
              "(included in end-to-end)")
    print(f"    end-to-end    : {fps:.1f} FPS, p50 {res['end_to_end']['p50_ms']:.1f} ms, "
          f"p95 {res['end_to_end']['p95_ms']:.1f} ms -> jury target {'MET' if res['jury']['meets_target'] else 'not met'}")
    print(f"    power: USB {watts} W, POM_5V_IN {res['power']['pom_5v_in_w_mean']} W | "
          f"J/image {res.get('j_per_image')} | throttling {res['throttling']['gpu_clock_drop'] or res['throttling']['cpu_clock_drop']}")
    del model
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engines", nargs="+", required=True)
    ap.add_argument("--images", required=True, help="folder of test images")
    ap.add_argument("--n-images", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--runs", type=int, default=300)
    ap.add_argument("--conf", type=float, default=0.25, help="deployment threshold (NMS cost depends on it)")
    ap.add_argument("--watts", type=float, default=None, help="USB wattmeter reading (skips the prompt)")
    ap.add_argument("--no-prompt", action="store_true")
    ap.add_argument("--tegrastats-log", default=None, help="log written by 'tegrastats --logfile' on the host")
    ap.add_argument("--preproc", default="auto", choices=["auto", "none", "uw"],
                    help="uw: underwater colour correction timed inside end-to-end; auto: uw for *_A1/*_A3 engines")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    engines = [e for pat in a.engines for e in (sorted(glob.glob(pat)) or [pat])]
    images, _ = load_images(a.images, a.n_images)
    info = board_info()
    print("board:", json.dumps(info))
    mon = Monitor(tegrastats_log=a.tegrastats_log)
    mon.start()
    time.sleep(1.0)
    summary = []
    for eng in engines:
        try:
            r = bench(eng, images, a, mon)
        except Exception as ex:  # noqa: BLE001
            print(f"    FAILED {eng}: {type(ex).__name__}: {ex}")
            continue
        r["board"], r["created"] = info, time.strftime("%Y-%m-%d %H:%M:%S")
        p = out / f"bench_jetson_{r['model']}{'_uw' if r['preproc'] == 'uw' else ''}.json"
        p.write_text(json.dumps(r, indent=2))
        summary.append((r["model"], r["precision"], r["preproc"], r["end_to_end"]["fps"], r["end_to_end"]["p95_ms"],
                        r["jury"]["meets_target"]))
    mon.stop()
    print("\nmodel                          prec  pre    e2e FPS   p95 ms   target")
    for m, p, pp, f, l, ok in summary:
        print(f"{m:30s} {p:5s} {pp:5s} {f:8.1f} {l:8.1f}   {'yes' if ok else 'no'}")


if __name__ == "__main__":
    main()
