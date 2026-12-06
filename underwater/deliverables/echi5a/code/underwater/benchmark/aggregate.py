"""Aggregate every benchmark result (mine + teammates') into one comparison table and two charts.

    .venv/Scripts/python underwater/benchmark/aggregate.py                     # reads underwater/benchmark/results/
    .venv/Scripts/python underwater/benchmark/aggregate.py path/to/zips_or_jsons ... --include-smoke

Inputs (searched recursively, also inside *.zip, from either version of nb_ultralytics): <run>_seed<k>.json
(<run> = <model> for the benchmark config A0, <model>_A1 / _A2 / _A3 / _noext / _nocp for ablation runs; jsons
without the aug / subset fields count as aug "none", subset "all"), bench_jetson_<engine>[_uw].json from
jetson/bench_jetson.py, quant_eval_<model>.json from jetson/quant_eval_jetson.py.
Outputs (--out, default results/summary/): benchmark_table.md / .csv, map_vs_latency.png, map_vs_params.png
(benchmark config A0 only), map_vs_nano_latency.png + jetson_speed.md / .csv (when board files exist; every FP16
engine measured on the board, board-only engines included), embedded_pick.json,
ablation_table.md / .csv + ablation_per_class.csv (when a model has runs other than A0), final_vs_base.md / .json
(FINAL_CFG recommendation on VAL, and the Welch t-test FINAL vs base once both have >= 2 seeds).
Selection rule (from teammate's notebook 04): choose on VAL, the test split is only reported; UW-Enh (A1, A3) must
win by >= 1 point of val mAP50-95 because it costs CPU time on the Nano.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
from common.results import ABLATION_LABELS, ablation_id  # noqa: E402  (same mapping as the notebooks)

ABLATION_DROP_PTS = 1.0  # flag an ablation config whose mAP drops more than this (points) vs A0
ABLATION_ORDER = ["noext", "nocp", "A0", "A1", "A2", "A3"]
# ablation configs that will get no run in this protocol: a marked row in the ablation table instead of "Not run yet"
# (a real run of that config, if one ever appears, replaces the marker)
NOT_RUN = {("yolo26n", "A3"): "not run in the 50-epoch protocol; see notebook 04 augenh_s0: val 0.578 / test 0.589 "
                              "(25 epochs)"}
ENH_PENALTY_PTS = 1.0  # UW-Enh (A1, A3) must win by >= 1 pt of val mAP50-95 (CPU cost on the Nano; notebook 04's rule)

# ---- Official jury scale, embedded GPU category (Jetson Nano, 640x640, end-to-end). Max 6 + 4 = 10 points.
JURY = {
    "fps_levels": [(30.0, 1, 6), (15.0, 2, 4), (5.0, 3, 2), (0.0, 4, 1)],  # (min end-to-end FPS, level, points)
    "p95_points": [(40.0, False, 4), (100.0, True, 2), (None, None, 1)],   # (bound ms, bound included, points)
    "target_fps": 30.0, "target_p95_ms": 40.0, "max_points": 10,
}
# engines measured on the board without a benchmark run json (accuracy not comparable with the benchmark table)
BOARD_ONLY_SOURCES = {"yolo12n_c_default_s0": "teammate's YOLOv12n study, arm C (separate pipeline, results/teammate_yolo12n/)"}
FAMILY_ORDER = ["YOLO11", "YOLO26", "YOLOv12", "RF-DETR", "D-FINE"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]  # fixed order
MARKERS = ["o", "s", "D", "^", "v", "P", "X", "*"]
TEXT, GRID = "#333333", "#e6e6e6"


# ---------------------------------------------------------------------------------------------- loading
def _iter_json(paths):
    """(source, name, dict) for every json file in the given folders / files / zips."""
    for p in map(Path, paths):
        files = [p] if p.is_file() else sorted(p.rglob("*")) if p.is_dir() else []
        for f in files:
            if f.suffix == ".json":
                try:
                    yield str(f), f.name, json.loads(f.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    pass
            elif f.suffix == ".zip":
                with zipfile.ZipFile(f) as z:
                    for n in z.namelist():
                        if n.endswith(".json"):
                            try:
                                yield f"{f}!{n}", Path(n).name, json.loads(z.read(n))
                            except (json.JSONDecodeError, UnicodeDecodeError):
                                pass


def load(paths, include_smoke=False):
    runs, boards, quants = {}, {}, {}
    for src, name, d in _iter_json(paths):
        if not isinstance(d, dict):
            continue
        if name.startswith("bench_jetson_"):
            # speed depends on the architecture and the pre-processing, not on the training data:
            # key (model, preproc), so yolo26n_A1 and yolo26n_A3 engines share the (yolo26n, uw) measurement
            mname = d.get("model") or name[len("bench_jetson_"):-5]
            pp = d.get("preproc") or "none"
            key = (_model_key(mname), pp)
            # FP32 engine of the final model: quantization comparison only
            fp32 = d.get("precision") == "fp32"
            bucket = boards.setdefault("_fp32", {}) if fp32 else boards
            # repeated board runs (board/run1/ ...): the latest measurement counts, but in this shared bucket the base
            # engine wins over an ablation engine of the same architecture (yolo26n_A2 must not replace yolo26n's numbers)
            if _board_preferred(bucket.get(key), d, mname):
                bucket[key] = {**d, "_src": src}
            if not fp32:  # per engine: a run gets its own engine's measurement when there is one
                exact = boards.setdefault("_exact", {})
                k2 = (_weights_key(mname), pp)
                if _newer(exact.get(k2), d):
                    exact[k2] = {**d, "_src": src}
        elif name.startswith("quant_eval_"):
            # accuracy belongs to the weights, not the architecture: key 'yolo26n_seed0' (from yolo26n_seed0_best)
            k = re.sub(r"(_best)?(_fp16|_fp32)?$", "", Path(str(d.get("model") or name[len("quant_eval_"):-5])).stem)
            if _newer(quants.get(k), d):
                quants[k] = {**d, "_src": src}
        elif name.startswith("result_") and isinstance(d.get("stress"), dict):  # board_bench.py sustained run
            boards.setdefault("_stress", []).append({**d, "_src": src})
        elif re.match(r".+_seed\d+\.json$", name) and "model" in d and "test" in d:
            if d.get("smoke") and not include_smoke:
                continue
            d = {**d, "preproc": d.get("preproc") or "none", "aug": d.get("aug") or "none",
                 "subset": d.get("subset") or "all"}  # older notebook: no aug / subset fields
            d["ablation_id"] = ablation_id(d.get("dataset_version"), d["preproc"], d["aug"], d["subset"])
            k = (d["model"], d.get("dataset_version"), d["preproc"], d["aug"], d["subset"], d.get("seed"))
            if k not in runs or str(d.get("created")) > str(runs[k].get("created")):
                runs[k] = {**d, "_src": src}
    return list(runs.values()), boards, quants


def _newer(old, new):
    return old is None or str(new.get("created") or "") >= str(old.get("created") or "")


def _weights_key(s):
    """'yolo26n_A2_seed0_best' -> 'yolo26n_A2_seed0': the run + seed a board engine was built from."""
    return re.sub(r"(_best)?(_fp16|_fp32)?(_uw)?$", "", Path(str(s)).stem)


def _is_base_engine(s):
    return not re.search(r"_a[0-3](?=_|$)|_noext|_nocp", Path(str(s)).stem.lower())


def _board_preferred(old, new, new_name):
    if old is None:
        return True
    nb, ob = _is_base_engine(new_name), _is_base_engine(old.get("model") or "")
    return nb if nb != ob else _newer(old, new)


def _model_key(s):
    """'yolo11n_seed0_best_fp16' -> 'yolo11n', 'yolo26n_A1_seed0_best' -> 'yolo26n' (board files are named after
    the weights)."""
    s = Path(str(s)).stem.lower()
    return re.split(r"_a[0-3](?=_|$)|_noext|_nocp|_seed\d+|_best|_fp16|_fp32|_uw$|\.engine", s)[0]


# ---------------------------------------------------------------------------------------------- stats
def _vals(rows, getter):
    out = []
    for r in rows:
        try:
            v = getter(r)
        except (KeyError, TypeError):
            v = None
        if isinstance(v, (int, float)):
            out.append(float(v))
    return out


def _mean_std(v):
    if not v:
        return None, None
    return statistics.fmean(v), (statistics.stdev(v) if len(v) > 1 else None)


def fps_level(fps):
    """(level, points) of an end-to-end FPS on the official scale, (None, None) when not measured."""
    if fps is None:
        return None, None
    return next((lvl, pts) for thr, lvl, pts in JURY["fps_levels"] if fps >= thr)


def latency_points(p95):
    if p95 is None:
        return None
    for bound, inclusive, pts in JURY["p95_points"]:
        if bound is None or p95 < bound or (inclusive and p95 == bound):
            return pts


def jury_points(fps, p95):
    """Embedded-category points: FPS level points + p95 latency points (max JURY['max_points'])."""
    level, fps_pts = fps_level(fps)
    lat_pts = latency_points(p95)
    total = fps_pts + lat_pts if fps_pts is not None and lat_pts is not None else None
    return {"fps_level": level, "fps_points": fps_pts, "lat_points": lat_pts, "jury_points": total,
            "meets_target": bool(fps is not None and p95 is not None and fps >= JURY["target_fps"]
                                 and p95 < JURY["target_p95_ms"])}


def summarize(runs, boards, quants):
    groups = {}
    for r in runs:
        groups.setdefault((r["model"], r.get("dataset_version"), r["preproc"], r["aug"], r["subset"]), []).append(r)
    rows = []
    for (model, dv, pp, aug, subset), rs in groups.items():
        rs = sorted(rs, key=lambda r: r.get("seed", 0))
        row = {"model": model, "family": rs[0].get("family"), "dataset": dv, "preproc": pp, "aug": aug, "subset": subset,
               "cut": [r.get("seed") for r in rs if r.get("cut")],
               "coco_test_map": _mean_std(_vals(rs, lambda r: r["coco_submission"]["pycocotools"]["map"]))[0],
               "coco_test_flag": any((r.get("coco_submission") or {}).get("flag") for r in rs),
               "ablation_id": rs[0].get("ablation_id"), "run_name": rs[0].get("run_name") or model,
               "seeds": [r.get("seed") for r in rs],
               "smoke": any(r.get("smoke") for r in rs), "accelerator": rs[0].get("accelerator"),
               "errors": sorted({e["stage"] for r in rs for e in r.get("errors", [])})}
        for key, getter in {
            "map": lambda r: r["test"]["map"], "map50": lambda r: r["test"]["map50"],
            "recall": lambda r: r["test"]["recall"], "val_map": lambda r: r["val"]["map"],
            "unseen_map": lambda r: r["test_unseen"]["map"], "unseen_map50": lambda r: r["test_unseen"]["map50"],
            "params_m": lambda r: r["params_m"], "gflops": lambda r: r["gflops"],
            "gflops_fc": lambda r: r["gflops_flopcounter"],
            "size_mb": lambda r: r.get("onnx_size_mb") or r["size_mb"],
            "lat_p50": lambda r: r["latency_p50_ms"], "lat_p95": lambda r: r["latency_p95_ms"],
            "fps_gpu": lambda r: r["fps_gpu"], "train_min": lambda r: r["train_time_min"],
        }.items():
            row[key], row[key + "_std"] = _mean_std(_vals(rs, getter))
        row["_seed_vals"] = {k: {r.get("seed"): v for r in rs for v in _vals([r], g)} for k, g in {
            "map": lambda r: r["test"]["map"], "map50": lambda r: r["test"]["map50"],
            "val_map": lambda r: r["val"]["map"], "recall": lambda r: r["test"]["recall"]}.items()}
        row["_per_seed_class"] = {r.get("seed"): {c: v["ap"] for c, v in (r.get("test", {}).get("per_class") or {}).items()
                                                  if isinstance(v, dict) and isinstance(v.get("ap"), (int, float))}
                                  for r in rs}
        per_class = {}
        for r in rs:
            for cname, v in (r.get("test", {}).get("per_class") or {}).items():
                if isinstance(v, dict) and isinstance(v.get("ap"), (int, float)):
                    per_class.setdefault(cname, []).append(float(v["ap"]))
        row["per_class_ap"] = {c: statistics.fmean(v) for c, v in per_class.items()}
        exact = boards.get("_exact", {})
        own = next((exact[k] for k in ((f"{row['run_name']}_seed{s}", pp) for s in row["seeds"]) if k in exact), None)
        b = own or boards.get((_model_key(model), pp))
        if b:
            row["nano_engine"] = b.get("model")
            row["nano_shared"] = own is None  # measured on another engine of the same architecture (+ same preproc)
            e2e = b.get("end_to_end", {})
            row.update(nano_fps=e2e.get("fps"), nano_p50=e2e.get("p50_ms"), nano_p95=e2e.get("p95_ms"),
                       nano_inf_fps=b.get("inference_only", {}).get("fps"), nano_w=b.get("power_w_usb"),
                       nano_j_per_img=b.get("j_per_image"), nano_precision=b.get("precision"))
            row.update(jury_points(row["nano_fps"], row["nano_p95"]))
        b32 = boards.get("_fp32", {}).get((_model_key(model), pp))
        if b32:
            row["nano_fp32_fps"] = b32.get("end_to_end", {}).get("fps")
        q = next((quants[k] for k in (f"{row['run_name']}_seed{s}" for s in row["seeds"]) if k in quants), None)
        if q:
            row["fp32_map"], row["fp16_map"] = q.get("fp32", {}).get("map"), q.get("fp16", {}).get("map")
            row["quant_n_images"] = q.get("n_images")
        rows.append(row)
    fam_rank = {f: i for i, f in enumerate(FAMILY_ORDER)}
    abl_rank = {a: i for i, a in enumerate(ABLATION_ORDER)}
    rows.sort(key=lambda r: (fam_rank.get(r["family"], 99), r["model"], abl_rank.get(r["ablation_id"], 99),
                             str(r["dataset"]), r["preproc"], r["aug"], r["subset"]))
    return rows


def pick_embedded(rows):
    """Best test mAP50-95 among models meeting FPS >= 30 and p95 < 40 ms on the Nano (end-to-end);
    otherwise the most jury points (FPS level + p95 latency), then the best mAP."""
    on_board = [r for r in rows if r.get("nano_fps") is not None and r.get("map") is not None and not r["smoke"]]
    if not on_board:
        on_board = [r for r in rows if r.get("nano_fps") is not None and r.get("map") is not None]
    if not on_board:
        return None, "no Jetson benchmark (bench_jetson_*.json) yet"
    ok = [r for r in on_board if r.get("meets_target")]
    if ok:
        best = max(ok, key=lambda r: r["map"])
        return best, f"best test mAP50-95 among {len(ok)} model(s) with Nano FPS >= 30 and p95 < 40 ms"
    top = max(r["jury_points"] for r in on_board)
    best = max((r for r in on_board if r["jury_points"] == top), key=lambda r: r["map"])
    return best, (f"no model meets FPS >= 30 and p95 < 40 ms; best test mAP50-95 among the models with the most jury "
                  f"points ({top}/{JURY['max_points']})")


def pareto(points):
    """Indices of points not dominated (lower x and higher y are better)."""
    idx = sorted(range(len(points)), key=lambda i: (points[i][0], -points[i][1]))
    front, best_y = [], float("-inf")
    for i in idx:
        if points[i][1] > best_y:
            front.append(i)
            best_y = points[i][1]
    return front


# ---------------------------------------------------------------------------------------------- output
def _data_label(r):
    s = f"{r['dataset'] or '-'}"
    if r["preproc"] != "none":
        s += "+enh" if r["preproc"] == "uw" else f"+{r['preproc']}"
    if r.get("aug", "none") != "none":
        s += "+aug" if r["aug"] == "uw" else f"+aug-{r['aug']}"
    if r.get("subset", "all") != "all":
        s += f" ({r['subset']})"
    return s


def _f(v, d=3, std=None):
    if v is None:
        return "-"
    s = f"{v:.{d}f}"
    return f"{s} ± {std:.{d}f}" if std is not None else s


JURY_NOTE = ("Jury scale (official, embedded GPU category, end-to-end at 640): FPS level 1 >= 30 FPS = 6 pts, "
             "level 2 15-30 = 4 pts, level 3 5-15 = 2 pts, level 4 < 5 = 1 pt; p95 < 40 ms = 4 pts, 40-100 ms = 2 pts, "
             f"> 100 ms = 1 pt; Jury pts = FPS pts + latency pts (max {JURY['max_points']}).")


def _jury_cells(r):
    return [str(r["fps_level"]) if r.get("fps_level") else "-", _f(r.get("fps_points"), 0), _f(r.get("lat_points"), 0),
            f"{r['jury_points']}/{JURY['max_points']}" if r.get("jury_points") is not None else "-"]


def jetson_speed_table(boards, rows, out):
    """Every FP16 engine measured on the board (benchmark runs and board-only engines): speed, energy, jury points."""
    by_weights = {(f"{r['run_name']}_seed{s}", r["preproc"]): r for r in rows for s in r["seeds"]}
    by_arch = {(_model_key(r["model"]), r["preproc"]): r for r in rows if r["ablation_id"] in ("A0", "A1", None)}
    items = []
    for key, b in boards.get("_exact", {}).items():
        e2e = b.get("end_to_end") or {}
        r = by_weights.get(key)
        ra = None if r else by_arch.get((_model_key(b.get("model") or key[0]), key[1]))
        if r:
            src = f"benchmark run ({r['run_name']})"
        elif ra:
            src = f"speed of {ra['run_name']} (same architecture, + {key[1]} pre-processing)"
        else:
            src = BOARD_ONLY_SOURCES.get(_model_key(b.get("model") or key[0]), "board only (no benchmark run json)")
        r = r or ra
        items.append({"engine": b.get("model") or key[0], "preproc": key[1], "source": src, "board_only": r is None,
                      "params_m": b.get("params_m"), "gflops": b.get("gflops"), "nano_fps": e2e.get("fps"),
                      "nano_p50": e2e.get("p50_ms"), "nano_p95": e2e.get("p95_ms"),
                      "infer_p95": (b.get("inference_only") or {}).get("p95_ms"), "j_per_image": b.get("j_per_image"),
                      "fps_per_w": b.get("fps_per_w"), "power_w": b.get("power_w_usb") or (b.get("power") or {}).get("pom_5v_in_w_mean"),
                      "power_source": "USB wattmeter" if b.get("power_w_usb") else b.get("energy_power_source"),
                      "created": b.get("created"), **jury_points(e2e.get("fps"), e2e.get("p95_ms"))})
    if not items:
        return None
    items.sort(key=lambda x: -(x["nano_fps"] or 0))
    cols = ["Engine", "Source", "Params (M)", "GFLOPs", "Nano FPS e2e", "Nano p95 (ms)", "J/image", "FPS/W",
            "FPS level", "FPS pts", "Latency pts", "Jury pts"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for x in items:
        lines.append("| " + " | ".join([x["engine"] + (" (+uw)" if x["preproc"] == "uw" else ""), x["source"],
                                        _f(x["params_m"], 2), _f(x["gflops"], 1), _f(x["nano_fps"], 1),
                                        _f(x["nano_p95"], 1), _f(x["j_per_image"], 3), _f(x["fps_per_w"], 2),
                                        *_jury_cells(x)]) + " |")
    table = "\n".join(lines)
    notes = ["", "Jetson Nano B01, TensorRT 8.2 FP16, 640x640, batch 1, end-to-end (pre-process + inference + NMS), "
             "latest measurement per engine. Energy: J/image and FPS/W from "
             + ", ".join(sorted({f"{x['power_source']} ({x['power_w']} W)" for x in items})) + ".",
             "Board-only engines have no benchmark run json: their accuracy is not comparable with benchmark_table.md.",
             *[x for x in (_sustained_line(d) for d in _latest_stress(boards)) if x],
             JURY_NOTE]
    (out / "jetson_speed.md").write_text("# Jetson speed by architecture\n\n" + table + "\n" + "\n".join(notes) + "\n",
                                         encoding="utf-8")
    with open(out / "jetson_speed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0].keys()))
        w.writeheader()
        w.writerows(items)
    return table


def _latest_stress(boards):
    latest = {}
    for d in boards.get("_stress", []):
        if str(d.get("date") or "") >= str((latest.get(d.get("model")) or {}).get("date") or ""):
            latest[d.get("model")] = d
    return list(latest.values())


def _sustained_line(d):
    """One line for jetson_speed.md from a board_bench.py stress result (result_<engine>_<time>.json)."""
    s, w = d["stress"], d["stress"].get("windows") or []
    if not w:
        return None
    p95, temps = [x["p95_ms"] for x in w], [x["temperature_c"] for x in w]
    cpu, gpu = sorted({x.get("cpu_mhz") for x in w}), sorted({x.get("gpu_mhz") for x in w})
    watts = [x["sensor_watts"] for x in w if x.get("sensor_watts") is not None]
    clocks = (f"CPU {cpu[0]} MHz / GPU {gpu[0]} MHz throughout, no throttling" if len(cpu) == 1 and len(gpu) == 1
              else f"clocks changed (CPU {cpu} MHz, GPU {gpu} MHz)")
    sp = (d.get("speed") or {}).get("pipeline") or {}
    return (f"**Sustained {s['minutes']:.0f}-min** ({d['model']}, board_bench.py stress test, {s['images']} images): "
            f"FPS {w[0]['fps']:.1f} → {w[-1]['fps']:.1f} (first → last 30-s window; {s['fps']:.2f} overall), "
            f"p95 {min(p95):.1f} to {max(p95):.1f} ms, temperature {d.get('temperature_before_c')} → {max(temps)} °C, "
            f"{clocks}, RAM {d.get('ram_before_mb')} MB before → {d.get('ram_running_mb')} MB while running "
            f"(process peak {d.get('process_peak_mb')} MB)"
            + (f", on-board sensor {min(watts):.1f} to {max(watts):.1f} W" if watts else "") + ". "
            f"board_bench.py times its own pipeline ({(d.get('speed') or {}).get('fps')} FPS, p95 {sp.get('p95_ms')} ms "
            f"in its {(d.get('speed') or {}).get('images')}-image speed run), so compare it with itself over time, "
            "not with the bench_jetson.py rows above.")


def write_table(rows, pick, out):
    cols = ["Model", "Family", "Data", "Abl.", "Seeds", "Params (M)", "GFLOPs", "Size (MB)", "mAP50-95", "mAP50",
            "Recall", "Unseen mAP50-95", "GPU p50 (ms)", "GPU p95 (ms)", "FPS (GPU)", "Train (min)",
            "Nano FPS e2e", "Nano p95 (ms)", "Nano mAP FP32 / FP16", "FPS level", "FPS pts", "Latency pts", "Jury pts",
            "Embedded"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    csv_rows = []
    for r in rows:
        mark = "**pick**" if pick and r is pick else ""
        name = r["model"] + (" (smoke)" if r["smoke"] else "")
        cells = [name, r["family"] or "-", _data_label(r), r["ablation_id"] or "-", ",".join(map(str, r["seeds"])),
                 _f(r["params_m"], 2), _f(r["gflops"], 1), _f(r["size_mb"], 1),
                 _f(r["map"], 3, r["map_std"]), _f(r["map50"], 3, r["map50_std"]), _f(r["recall"], 3, r["recall_std"]),
                 _f(r["unseen_map"], 3, r["unseen_map_std"]), _f(r["lat_p50"], 2), _f(r["lat_p95"], 2), _f(r["fps_gpu"], 0), _f(r["train_min"], 0),
                 _f(r.get("nano_fps"), 1) + (" (same architecture)" if r.get("nano_shared") else ""), _f(r.get("nano_p95"), 1),
                 f"{_f(r['fp32_map'])} / {_f(r['fp16_map'])}" if r.get("fp32_map") is not None else "-",
                 *_jury_cells(r), mark]
        lines.append("| " + " | ".join(cells) + " |")
        csv_rows.append({k: r.get(k) for k in ("model", "family", "dataset", "preproc", "aug", "subset", "ablation_id", "smoke",
                                               "params_m", "gflops", "gflops_fc", "size_mb",
                                               "map", "map_std", "map50", "map50_std", "recall", "recall_std",
                                               "val_map", "unseen_map", "unseen_map50", "lat_p50", "lat_p95", "fps_gpu", "train_min", "nano_fps",
                                               "nano_p50", "nano_p95", "nano_inf_fps", "nano_w", "nano_j_per_img",
                                               "fps_level", "fps_points", "lat_points", "jury_points", "meets_target",
                                               "fp32_map", "fp16_map", "quant_n_images", "nano_fp32_fps", "nano_engine", "nano_shared",
                                               "coco_test_map", "coco_test_flag", "accelerator")} | {
                                                                  "seeds": " ".join(map(str, r["seeds"])),
                                                                  "cut_seeds": " ".join(map(str, r["cut"])),
                                                                  "errors": " ".join(r["errors"]),
                                                                  "embedded_pick": bool(pick and r is pick)})
    acc = sorted({r["accelerator"] for r in rows if r.get("accelerator")})
    notes = [
        "", f"Test split, common evaluator (pycocotools, classes matched by name). mean ± std over seeds when > 1.",
        "Unseen mAP50-95: the dataset's test_unseen split (a subset of test, by its name the images unlike the training scenes), when present.",
        f"GPU latency: bare forward, batch 1, 640x640, FP16, 30 warm-up + 200 runs on {', '.join(acc) or '-'}.",
        "GFLOPs: Ultralytics' count for YOLO, torch FlopCounterMode otherwise (CSV column gflops_fc: FlopCounterMode for all, attention included).",
        "Size: ONNX FP32 file. Recall: AR@100. Nano: Jetson Nano B01, TensorRT FP16, end-to-end (pre + infer + NMS;"
        " + uw colour correction for +uw rows). Each row uses its own engine's board measurement; \"(same architecture)\" "
        "= no engine of its own, measured on the base engine of the same network with the same pre-processing (speed "
        "does not depend on the training data).",
        "Nano mAP FP32 / FP16: mAP50-95 of the row's own weights as TensorRT FP32 vs FP16 engines on the Nano "
        "(jetson/quant_eval_jetson.py: Ultralytics val, first 200 val images), quantization check only.",
        "Data: dataset A (uw-prepared); +enh = UW-Enh (common/underwater.py on every train/val/test image), +aug = "
        "UW-Aug (common/uw_aug.py, training images only); (noext) / (nocp) = train without the Seaclear / copy-paste "
        "images. Abl.: A0 base, A1 UW-Enh, A2 UW-Aug, A3 UW-Aug + UW-Enh, noext, nocp.",
        JURY_NOTE,
    ]
    errs = [f"- {r['run_name']}: failed stages {r['errors']}" for r in rows if r["errors"]]
    cuts = [f"- {r['run_name']}: training cut by the time budget (seed {', '.join(map(str, r['cut']))})"
            for r in rows if r["cut"]]
    if cuts:
        notes += ["", "Runs whose training the safety time budget ended before EPOCHS:", *cuts]
    flags = [f"- {r['run_name']}: coco_test.json score differs from our evaluator by > 1 pt (or unknown ids)"
             for r in rows if r["coco_test_flag"]]
    if flags:
        notes += ["", "Submission-file check:", *flags]
    if errs:
        notes += ["", "Stages that failed (see the result json):", *errs]
    (out / "benchmark_table.md").write_text("\n".join(lines + notes) + "\n", encoding="utf-8")
    with open(out / "benchmark_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    return "\n".join(lines)


def _pts(v):
    return f"{v:+.1f}" if v is not None else "-"


def _d(r, a0, key):
    return (r[key] - a0[key]) * 100 if r.get(key) is not None and a0.get(key) is not None else None


def ablation_table(rows, out):
    """Per model with runs other than A0: rows noext, nocp, A0, A1, A2, A3 (mean ± std over seeds), delta vs A0 in
    points (x100) for val / test mAP50-95, test mAP50, recall and test_unseen mAP50-95, a flag when test mAP50-95 or
    mAP50 drops more than ABLATION_DROP_PTS, and the classes whose AP50-95 moves more than 1 pt
    (ablation_per_class.csv has every class)."""
    by_model = {}
    for r in rows:
        by_model.setdefault(r["model"], []).append(r)
    models = [m for m, rs in by_model.items() if any(r["ablation_id"] != "A0" for r in rs)]
    if not models:
        return None
    order = {a: i for i, a in enumerate(ABLATION_ORDER)}
    cols = ["Model", "Abl.", "Technique", "Seeds", "val mAP50-95", "mAP50-95", "mAP50", "Recall", "Unseen mAP50-95",
            "Δ val", "Δ mAP50-95", "Δ mAP50", "Δ Recall", "Δ Unseen", "Nano p95 (ms)",
            f"Flag (drop > {ABLATION_DROP_PTS:g} pt vs A0)", "Classes moved > 1 pt"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    csv_rows, pc_rows, missing = [], [], []
    for m in models:
        have = {r["ablation_id"] for r in by_model[m]}
        markers = [{"_not_run": note, "ablation_id": a, "dataset": "", "preproc": ""}
                   for (mm, a), note in NOT_RUN.items() if mm == m and a not in have]
        rs = sorted(by_model[m] + markers, key=lambda r: (order.get(r["ablation_id"], 99), str(r["dataset"]), r["preproc"]))
        a0 = next((r for r in rs if r["ablation_id"] == "A0" and not r.get("_not_run")), None)
        missing += [f"{m} {a}" for a in ABLATION_ORDER if a not in have and (m, a) not in NOT_RUN]
        for r in rs:
            if r.get("_not_run"):
                label = ABLATION_LABELS.get(r["ablation_id"], r["ablation_id"])
                lines.append("| " + " | ".join([m, r["ablation_id"], label, "-", *["-"] * 11, r["_not_run"], "-"]) + " |")
                csv_rows.append({"model": m, "ablation_id": r["ablation_id"], "technique": label, "flag": r["_not_run"]})
                continue
            dl = {k: None for k in ("val_map", "map", "map50", "recall", "unseen_map")}
            flag, moved = "", []
            if a0 is not None and r is not a0:
                dl = {k: _d(r, a0, k) for k in dl}
                worst = min(v for v in (dl["map"], dl["map50"], 0.0) if v is not None)
                if worst < -ABLATION_DROP_PTS:
                    flag = f"DROP {worst:+.1f} pt"
                for c, ap in sorted(r["per_class_ap"].items(), key=lambda kv: kv[1] - a0["per_class_ap"].get(kv[0], kv[1])):
                    ap0 = a0["per_class_ap"].get(c)
                    if ap0 is None:
                        continue
                    pc_rows.append({"model": m, "ablation_id": r["ablation_id"], "class": c, "ap_a0": round(ap0, 5),
                                    "ap": round(ap, 5), "delta_pts": round((ap - ap0) * 100, 2)})
                    if abs(ap - ap0) * 100 > ABLATION_DROP_PTS:
                        moved.append(f"{c} {(ap - ap0) * 100:+.1f}")
            elif a0 is None:
                flag = "no A0 run"
            ref = r is a0
            label = ABLATION_LABELS.get(r["ablation_id"], _data_label(r))
            cells = [m + (" (smoke)" if r["smoke"] else ""), r["ablation_id"] or "-", label, ",".join(map(str, r["seeds"])),
                     _f(r["val_map"], 3, r["val_map_std"]), _f(r["map"], 3, r["map_std"]), _f(r["map50"], 3, r["map50_std"]),
                     _f(r["recall"], 3, r["recall_std"]), _f(r["unseen_map"], 3, r["unseen_map_std"]),
                     *["ref" if ref else _pts(dl[k]) for k in ("val_map", "map", "map50", "recall", "unseen_map")],
                     _f(r.get("nano_p95"), 1) + (" (same architecture)" if r.get("nano_shared") else ""),
                     flag or "ok", ", ".join(moved) or "-"]
            lines.append("| " + " | ".join(cells) + " |")
            csv_rows.append({"model": m, "ablation_id": r["ablation_id"], "technique": label, "dataset": r["dataset"],
                             "preproc": r["preproc"], "aug": r["aug"], "subset": r["subset"],
                             "seeds": " ".join(map(str, r["seeds"])), "val_map": r["val_map"], "val_map_std": r["val_map_std"],
                             "map": r["map"], "map_std": r["map_std"], "map50": r["map50"], "map50_std": r["map50_std"],
                             "recall": r["recall"], "unseen_map": r["unseen_map"],
                             **{f"delta_{k}_pts": dl[k] for k in dl}, "nano_p95": r.get("nano_p95"),
                             "nano_engine": r.get("nano_engine"), "nano_shared": r.get("nano_shared"), "flag": flag, "classes_moved": "; ".join(moved), "smoke": r["smoke"]})
    notes = ["", "Ablation, common evaluator; mean ± std over seeds when > 1. Δ = config minus A0 of the same model, in "
             "mAP points (x100). Choose on VAL; the test columns are reported only. Nano p95: the row's own engine on "
             "the board; \"(same architecture)\" = measured on the base engine of the same network with the same "
             "pre-processing (A1: yolo26n_seed0_best + UW-Enh; A2: the A0 engine), since speed does not depend on the "
             "training data.",
             "A0 base (dataset A, default Ultralytics augmentation), A1 + UW-Enh (red compensation + gray-world + CLAHE, "
             "common/underwater.py, on every train/val/test image and on the board), A2 + UW-Aug (physics-based underwater "
             "degradation + blur / low contrast on training images, common/uw_aug.py, from teammate's notebook 04), "
             "A3 UW-Aug + UW-Enh, noext = A0 trained without the Seaclear (external) images, nocp = A0 trained without "
             "the copy-paste images."]
    if missing:
        notes.append("Not run yet: " + ", ".join(missing) + ".")
    (out / "ablation_table.md").write_text("\n".join(lines + notes) + "\n", encoding="utf-8")
    with open(out / "ablation_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(max(csv_rows, key=len).keys()))  # marker rows carry fewer fields
        w.writeheader()
        w.writerows(csv_rows)
    if pc_rows:
        with open(out / "ablation_per_class.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(pc_rows[0].keys()))
            w.writeheader()
            w.writerows(pc_rows)
    return "\n".join(lines + notes)


def recommend_final(rows, model="yolo26n"):
    """FINAL_CFG = best of A1 / A2 / A3 on VAL mAP50-95 (seed 0 when present, so every config is compared on the
    same seed), UW-Enh configs (A1, A3) minus ENH_PENALTY_PTS. Returns (cfg or None, explanation dict)."""
    by = {r["ablation_id"]: r for r in rows if r["model"] == model and r["ablation_id"] and not r["smoke"]} or \
         {r["ablation_id"]: r for r in rows if r["model"] == model and r["ablation_id"]}

    def val(r):
        sv = r["_seed_vals"]["val_map"]
        return sv.get(0, r["val_map"]) if sv else r["val_map"]

    sc = {a: val(by[a]) for a in ("A1", "A2", "A3") if a in by and val(by[a]) is not None}
    if not sc:
        return None, {"reason": f"no A1 / A2 / A3 run of {model} with a val score yet"}
    pen = {a: ENH_PENALTY_PTS / 100 if a in ("A1", "A3") else 0.0 for a in sc}
    best = max(sc, key=lambda a: sc[a] - pen[a])
    a0 = val(by["A0"]) if "A0" in by else None
    info = {"model": model, "val_map_seed0": sc, "penalty": pen, "a0_val_map": a0, "pick": best,
            "rule": f"max val mAP50-95 (seed 0); A1/A3 (UW-Enh) minus {ENH_PENALTY_PTS:g} pt (Nano CPU cost)",
            "missing": [a for a in ("A1", "A2", "A3") if a not in sc]}
    if a0 is not None and sc[best] - pen[best] <= a0:
        info["warning"] = (f"{best} does not beat A0 on val after the rule ({(sc[best] - pen[best]) * 100:.2f} vs "
                           f"{a0 * 100:.2f}): the base recipe is as good; seeds-final adds nothing over seeds-base")
    return best, info


def final_vs_base(rows, final_cfg, out, model="yolo26n"):
    """FINAL vs A0 of one model over all seeds: means, gains in points, Welch t-test (scipy.stats.ttest_ind,
    equal_var=False, as in notebook 04) when both have >= 2 seeds, and the per-class change."""
    real = [r for r in rows if r["model"] == model and not r["smoke"]] or [r for r in rows if r["model"] == model]
    base = next((r for r in real if r["ablation_id"] == "A0"), None)
    fin = next((r for r in real if r["ablation_id"] == final_cfg), None)
    res = {"model": model, "final_cfg": final_cfg, "base_seeds": base["seeds"] if base else [],
           "final_seeds": fin["seeds"] if fin else []}
    if not base or not fin or base is fin:
        res["note"] = "need A0 and FINAL runs of the same model (and FINAL != A0)"
        return res
    for k in ("val_map", "map", "map50", "recall"):
        xb, xf = list(base["_seed_vals"][k].values()), list(fin["_seed_vals"][k].values())
        e = {"base_mean": statistics.fmean(xb) if xb else None, "final_mean": statistics.fmean(xf) if xf else None,
             "n_base": len(xb), "n_final": len(xf)}
        if xb and xf:
            e["gain_pts"] = round((e["final_mean"] - e["base_mean"]) * 100, 2)
        if len(xb) >= 2 and len(xf) >= 2:
            try:
                from scipy import stats
                t = stats.ttest_ind(xf, xb, equal_var=False)
                e.update(welch_t=round(float(t.statistic), 3), welch_p=round(float(t.pvalue), 4))
            except ImportError:
                e["welch"] = "scipy not installed"
        else:
            e["welch"] = "needs >= 2 seeds on both sides"
        res[k] = e
    res["per_class_change_pts"] = {c: round((fin["per_class_ap"][c] - ap) * 100, 2)
                                   for c, ap in base["per_class_ap"].items() if c in fin["per_class_ap"]}
    names = {"val_map": "val mAP50-95 (choice)", "map": "test mAP50-95", "map50": "test mAP50", "recall": "test recall"}
    lines = [f"# FINAL ({final_cfg}: {ABLATION_LABELS.get(final_cfg, final_cfg)}) vs base (A0), {model}", "",
             f"Seeds: base {res['base_seeds']}, final {res['final_seeds']}.", "",
             "| Metric | base mean | final mean | gain (pts) | Welch p |", "|---|---|---|---|---|"]
    for k, n in names.items():
        e = res[k]
        lines.append(f"| {n} | {_f(e['base_mean'], 4)} | {_f(e['final_mean'], 4)} | {_pts(e.get('gain_pts'))} | "
                     f"{e.get('welch_p', e.get('welch', '-'))} |")
    moved = [f"{c} {v:+.1f}" for c, v in sorted(res["per_class_change_pts"].items(), key=lambda kv: kv[1]) if abs(v) >= 0.05]
    lines += ["", "Per-class AP50-95 change (pts, test; unchanged classes omitted, all in final_vs_base.json): "
              + (", ".join(moved) or "none")]
    if res["map50"].get("gain_pts") is not None and res["map50"]["gain_pts"] < -ABLATION_DROP_PTS:
        lines.append(f"WARNING: test mAP50 degraded by more than {ABLATION_DROP_PTS:g} pt.")
    (out / "final_vs_base.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return res


def _style(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.set_title(title, color=TEXT, loc="left", fontsize=11)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT)


def scatter(rows, xkey, xlabel, title, path, front=False, vline=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts = [r for r in rows if r.get(xkey) is not None and r.get("map") is not None]
    if not pts:
        return None
    fams = [f for f in FAMILY_ORDER if any(r["family"] == f for r in pts)]
    fams += sorted({r["family"] for r in pts} - set(fams), key=str)
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    for i, fam in enumerate(fams):
        sel = [r for r in pts if r["family"] == fam]
        ax.errorbar([r[xkey] for r in sel], [r["map"] for r in sel], yerr=[r["map_std"] or 0 for r in sel],
                    fmt=MARKERS[i % len(MARKERS)], ms=8, color=COLORS[i % len(COLORS)], ecolor=COLORS[i % len(COLORS)],
                    elinewidth=1.5, capsize=3, mec="white", mew=1.5, label=fam, zorder=3)
    for r in pts:
        label = r["model"] if r["ablation_id"] in ("A0", None) else f"{r['model']} {r['ablation_id']}"
        ax.annotate(label + (" *" if r["smoke"] else ""), (r[xkey], r["map"]), xytext=(6, 5),
                    textcoords="offset points", fontsize=8, color=TEXT)
    if front and len(pts) > 1:
        fi = pareto([(r[xkey], r["map"]) for r in pts])
        fp = sorted((pts[i][xkey], pts[i]["map"]) for i in fi)
        ax.step([p[0] for p in fp], [p[1] for p in fp], where="post", color="#555555", lw=1.2, ls="--",
                label="Pareto front", zorder=2)
    if vline:
        ax.axvline(vline[0], color="#999999", lw=1, ls=":", zorder=1)
        ax.annotate(vline[1], (vline[0], ax.get_ylim()[0]), xytext=(4, 4), textcoords="offset points",
                    fontsize=8, color="#666666")
    _style(ax, xlabel, "test mAP50-95", title)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", default=[str(HERE / "results")])
    ap.add_argument("--out", default=str(HERE / "results" / "summary"))
    ap.add_argument("--include-smoke", action="store_true", help="also aggregate SMOKE runs (pipeline tests)")
    ap.add_argument("--final", default=None, help="FINAL_CFG for the Welch test (default: the recommendation)")
    ap.add_argument("--ablation-model", default="yolo26n", help="model of the ablation / seeds runs")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # Windows console: '±' in the table
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs, boards, quants = load(a.paths, a.include_smoke)
    if not runs:
        raise SystemExit(f"no <model>_seed<k>.json found in {a.paths}" + ("" if a.include_smoke else " (smoke runs are skipped; --include-smoke)"))
    rows = summarize(runs, boards, quants)
    pick, why = pick_embedded(rows)
    print(write_table(rows, pick, out))
    print(f"\nembedded pick: {pick['run_name'] if pick else '-'} ({why})")
    speed = jetson_speed_table(boards, rows, out)
    if speed:
        print("\nJetson speed by architecture\n" + speed)
    (out / "embedded_pick.json").write_text(json.dumps(
        {"model": pick["model"] if pick else None, "run": pick["run_name"] if pick else None,
         "ablation_id": pick["ablation_id"] if pick else None, "reason": why, "jury": JURY,
         "row": {k: v for k, v in (pick or {}).items() if not k.startswith("_")}}, indent=2, default=str), encoding="utf-8")
    bench_rows = [r for r in rows if r["ablation_id"] == "A0"] or rows  # architecture comparison: config A0 only
    n_fam = len({r["family"] for r in bench_rows})
    made = [scatter(bench_rows, "lat_p50", "GPU latency p50 (ms, FP16, batch 1, 640x640)",
                    f"Accuracy vs speed: {len(bench_rows)} models, {n_fam} families", out / "map_vs_latency.png",
                    front=True),
            scatter(bench_rows, "params_m", "Parameters (M)", "Accuracy vs model size", out / "map_vs_params.png"),
            scatter(rows, "nano_p95", "Jetson Nano end-to-end latency p95 (ms, TensorRT FP16)",
                    "Accuracy vs board latency", out / "map_vs_nano_latency.png", front=True,
                    vline=(JURY["target_p95_ms"], f"jury target p95 < {JURY['target_p95_ms']:.0f} ms"))]
    if speed:
        made += [out / "jetson_speed.md", out / "jetson_speed.csv"]
    abl = ablation_table(rows, out)
    if abl:
        print("\n" + abl)
        made += [out / "ablation_table.md", out / "ablation_table.csv"]
    else:
        print("\n(no ablation runs: every model only has A0)")
    rec, info = recommend_final(rows, a.ablation_model)
    final = a.final or rec
    print(f"\nrecommended FINAL_CFG = {rec} ({info.get('rule', info.get('reason'))}; val seed 0: "
          f"{ {k: round(v, 4) for k, v in info.get('val_map_seed0', {}).items()} }, A0 {info.get('a0_val_map')})")
    if info.get("warning"):
        print("  NOTE:", info["warning"])
    fvb = final_vs_base(rows, final, out, a.ablation_model) if final else {"note": "no FINAL config yet"}
    if final and (out / "final_vs_base.md").is_file() and "note" not in fvb:
        print((out / "final_vs_base.md").read_text(encoding="utf-8"))
        made.append(out / "final_vs_base.md")
    (out / "final_vs_base.json").write_text(json.dumps({"recommended_final_cfg": rec, "recommendation": info,
                                                        "final_cfg_used": final, "final_vs_base": fvb},
                                                       indent=2, default=str), encoding="utf-8")
    print("wrote", out / "benchmark_table.md", out / "benchmark_table.csv", *[m for m in made if m])


if __name__ == "__main__":
    main()
