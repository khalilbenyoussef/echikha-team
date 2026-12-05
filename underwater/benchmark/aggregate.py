"""Aggregate every benchmark result (mine + teammates') into one comparison table and two charts.

    .venv/Scripts/python underwater/benchmark/aggregate.py                     # reads underwater/benchmark/results/
    .venv/Scripts/python underwater/benchmark/aggregate.py path/to/zips_or_jsons ... --include-smoke

Inputs (searched recursively, also inside *.zip): <model>_seed<k>.json from the notebooks,
bench_jetson_<model>.json from jetson/bench_jetson.py, quant_eval_<model>.json from jetson/quant_eval_jetson.py.
Outputs (--out, default results/summary/): benchmark_table.md / .csv, map_vs_latency.png, map_vs_params.png,
map_vs_nano_latency.png (when board files exist), embedded_pick.json.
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

# ---- Jury scale for the embedded part (Jetson Nano, 640x640). Full points: FPS >= 30 and p95 < 40 ms.
# The intermediate steps below are placeholders: replace them with the official grid if it differs.
JURY = {
    "fps_levels": [(30.0, 4), (20.0, 3), (10.0, 2), (0.0, 1)],      # (min end-to-end FPS, level)
    "latency_points": [(40.0, "full"), (60.0, "partial"), (float("inf"), "none")],  # (p95 strictly below, points)
    "target_fps": 30.0, "target_p95_ms": 40.0,
}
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
            key = _model_key(d.get("model") or name[len("bench_jetson_"):-5])
            if d.get("precision") == "fp32":  # FP32 engine of the final model: quantization comparison only
                boards.setdefault("_fp32", {})[key] = {**d, "_src": src}
            else:
                boards[key] = {**d, "_src": src}
        elif name.startswith("quant_eval_"):
            quants[_model_key(d.get("model") or name[len("quant_eval_"):-5])] = {**d, "_src": src}
        elif re.match(r".+_seed\d+\.json$", name) and "model" in d and "test" in d:
            if d.get("smoke") and not include_smoke:
                continue
            k = (d["model"], d.get("dataset_version"), d.get("seed"))
            if k not in runs or str(d.get("created")) > str(runs[k].get("created")):
                runs[k] = {**d, "_src": src}
    return list(runs.values()), boards, quants


def _model_key(s):
    """'yolo11n_seed0_best_fp16' -> 'yolo11n' (board files are named after the weights)."""
    s = Path(str(s)).stem.lower()
    return re.split(r"_seed\d+|_best|_fp16|_fp32|\.engine", s)[0]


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
    if fps is None:
        return None
    return next(lvl for thr, lvl in JURY["fps_levels"] if fps >= thr)


def latency_points(p95):
    if p95 is None:
        return None
    return next(pts for thr, pts in JURY["latency_points"] if p95 < thr)


def summarize(runs, boards, quants):
    groups = {}
    for r in runs:
        groups.setdefault((r["model"], r.get("dataset_version")), []).append(r)
    rows = []
    for (model, dv), rs in groups.items():
        rs = sorted(rs, key=lambda r: r.get("seed", 0))
        row = {"model": model, "family": rs[0].get("family"), "dataset": dv, "seeds": [r.get("seed") for r in rs],
               "smoke": any(r.get("smoke") for r in rs), "accelerator": rs[0].get("accelerator"),
               "errors": sorted({e["stage"] for r in rs for e in r.get("errors", [])})}
        for key, getter in {
            "map": lambda r: r["test"]["map"], "map50": lambda r: r["test"]["map50"],
            "recall": lambda r: r["test"]["recall"], "val_map": lambda r: r["val"]["map"],
            "params_m": lambda r: r["params_m"], "gflops": lambda r: r["gflops"],
            "gflops_fc": lambda r: r["gflops_flopcounter"],
            "size_mb": lambda r: r.get("onnx_size_mb") or r["size_mb"],
            "lat_p50": lambda r: r["latency_p50_ms"], "lat_p95": lambda r: r["latency_p95_ms"],
            "fps_gpu": lambda r: r["fps_gpu"], "train_min": lambda r: r["train_time_min"],
        }.items():
            row[key], row[key + "_std"] = _mean_std(_vals(rs, getter))
        b = boards.get(_model_key(model))
        if b:
            e2e = b.get("end_to_end", {})
            row.update(nano_fps=e2e.get("fps"), nano_p50=e2e.get("p50_ms"), nano_p95=e2e.get("p95_ms"),
                       nano_inf_fps=b.get("inference_only", {}).get("fps"), nano_w=b.get("power_w_usb"),
                       nano_j_per_img=b.get("j_per_image"), nano_precision=b.get("precision"))
            row["fps_level"], row["lat_points"] = fps_level(row["nano_fps"]), latency_points(row["nano_p95"])
            row["meets_target"] = bool(row["nano_fps"] and row["nano_p95"] and row["nano_fps"] >= JURY["target_fps"]
                                       and row["nano_p95"] < JURY["target_p95_ms"])
        b32 = boards.get("_fp32", {}).get(_model_key(model))
        if b32:
            row["nano_fp32_fps"] = b32.get("end_to_end", {}).get("fps")
        q = quants.get(_model_key(model))
        if q:
            row["fp32_map"], row["fp16_map"] = q.get("fp32", {}).get("map"), q.get("fp16", {}).get("map")
        rows.append(row)
    fam_rank = {f: i for i, f in enumerate(FAMILY_ORDER)}
    rows.sort(key=lambda r: (fam_rank.get(r["family"], 99), r["model"], str(r["dataset"])))
    return rows


def pick_embedded(rows):
    """Best test mAP50-95 among models meeting FPS >= 30 and p95 < 40 ms on the Nano (end-to-end);
    otherwise the best FPS level, then the best mAP."""
    on_board = [r for r in rows if r.get("nano_fps") is not None and r.get("map") is not None and not r["smoke"]]
    if not on_board:
        on_board = [r for r in rows if r.get("nano_fps") is not None and r.get("map") is not None]
    if not on_board:
        return None, "no Jetson benchmark (bench_jetson_*.json) yet"
    ok = [r for r in on_board if r.get("meets_target")]
    if ok:
        best = max(ok, key=lambda r: r["map"])
        return best, f"best test mAP50-95 among {len(ok)} model(s) with Nano FPS >= 30 and p95 < 40 ms"
    top = max(r["fps_level"] for r in on_board)
    best = max((r for r in on_board if r["fps_level"] == top), key=lambda r: r["map"])
    return best, f"no model meets FPS >= 30 and p95 < 40 ms; best mAP in the best FPS level ({top})"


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
def _f(v, d=3, std=None):
    if v is None:
        return "-"
    s = f"{v:.{d}f}"
    return f"{s} ± {std:.{d}f}" if std is not None else s


def write_table(rows, pick, out):
    cols = ["Model", "Family", "Data", "Seeds", "Params (M)", "GFLOPs", "Size (MB)", "mAP50-95", "mAP50",
            "Recall", "GPU p50 (ms)", "GPU p95 (ms)", "FPS (GPU)", "Train (min)",
            "Nano FPS e2e", "Nano p95 (ms)", "FPS level", "Latency pts", "Embedded"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    csv_rows = []
    for r in rows:
        mark = "**pick**" if pick and r is pick else ""
        name = r["model"] + (" (smoke)" if r["smoke"] else "")
        cells = [name, r["family"] or "-", r["dataset"] or "-", ",".join(map(str, r["seeds"])),
                 _f(r["params_m"], 2), _f(r["gflops"], 1), _f(r["size_mb"], 1),
                 _f(r["map"], 3, r["map_std"]), _f(r["map50"], 3, r["map50_std"]), _f(r["recall"], 3, r["recall_std"]),
                 _f(r["lat_p50"], 2), _f(r["lat_p95"], 2), _f(r["fps_gpu"], 0), _f(r["train_min"], 0),
                 _f(r.get("nano_fps"), 1), _f(r.get("nano_p95"), 1),
                 str(r.get("fps_level") or "-"), r.get("lat_points") or "-", mark]
        lines.append("| " + " | ".join(cells) + " |")
        csv_rows.append({k: r.get(k) for k in ("model", "family", "dataset", "smoke", "params_m", "gflops", "gflops_fc", "size_mb",
                                               "map", "map_std", "map50", "map50_std", "recall", "recall_std",
                                               "val_map", "lat_p50", "lat_p95", "fps_gpu", "train_min", "nano_fps",
                                               "nano_p50", "nano_p95", "nano_inf_fps", "nano_w", "nano_j_per_img",
                                               "fps_level", "lat_points", "meets_target", "fp32_map", "fp16_map", "nano_fp32_fps",
                                               "accelerator")} | {"seeds": " ".join(map(str, r["seeds"])),
                                                                  "errors": " ".join(r["errors"]),
                                                                  "embedded_pick": bool(pick and r is pick)})
    acc = sorted({r["accelerator"] for r in rows if r.get("accelerator")})
    notes = [
        "", f"Test split, common evaluator (pycocotools, classes matched by name). mean ± std over seeds when > 1.",
        f"GPU latency: bare forward, batch 1, 640x640, FP16, 30 warm-up + 200 runs on {', '.join(acc) or '-'}.",
        "GFLOPs: Ultralytics' count for YOLO, torch FlopCounterMode otherwise (CSV column gflops_fc: FlopCounterMode for all, attention included).",
        "Size: ONNX FP32 file. Recall: AR@100. Nano: Jetson Nano B01, TensorRT FP16, end-to-end (pre + infer + NMS).",
        f"Jury scale: FPS level {JURY['fps_levels']}; latency points (p95 below) {JURY['latency_points']}.",
    ]
    errs = [f"- {r['model']}: failed stages {r['errors']}" for r in rows if r["errors"]]
    if errs:
        notes += ["", "Stages that failed (see the result json):", *errs]
    (out / "benchmark_table.md").write_text("\n".join(lines + notes) + "\n", encoding="utf-8")
    with open(out / "benchmark_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    return "\n".join(lines)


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
        ax.annotate(r["model"] + (" *" if r["smoke"] else ""), (r[xkey], r["map"]), xytext=(6, 5),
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
    print(f"\nembedded pick: {pick['model'] if pick else '-'} ({why})")
    (out / "embedded_pick.json").write_text(json.dumps(
        {"model": pick["model"] if pick else None, "reason": why, "jury": JURY,
         "row": {k: v for k, v in (pick or {}).items() if not k.startswith("_")}}, indent=2, default=str), encoding="utf-8")
    n_fam = len({r["family"] for r in rows})
    made = [scatter(rows, "lat_p50", "GPU latency p50 (ms, FP16, batch 1, 640x640)",
                    f"Accuracy vs speed: {len(rows)} models, {n_fam} families", out / "map_vs_latency.png", front=True),
            scatter(rows, "params_m", "Parameters (M)", "Accuracy vs model size", out / "map_vs_params.png"),
            scatter(rows, "nano_p95", "Jetson Nano end-to-end latency p95 (ms, TensorRT FP16)",
                    "Accuracy vs board latency", out / "map_vs_nano_latency.png", front=True,
                    vline=(JURY["target_p95_ms"], f"jury target p95 < {JURY['target_p95_ms']:.0f} ms"))]
    print("wrote", out / "benchmark_table.md", out / "benchmark_table.csv", *[m for m in made if m])


if __name__ == "__main__":
    main()
