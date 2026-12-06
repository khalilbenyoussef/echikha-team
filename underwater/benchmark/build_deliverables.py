"""Build the team's deliverables package from the repo's own files: underwater/deliverables/echi5a/ + echi5a_deliverables.zip
(both git-ignored).

    .venv/Scripts/python underwater/benchmark/build_deliverables.py               # first build
    .venv/Scripts/python underwater/benchmark/build_deliverables.py --overwrite   # rebuild (e.g. after new seeds)
    .venv/Scripts/python underwater/benchmark/build_deliverables.py --rezip       # only re-zip the existing folder

Contents of echi5a/:
  models/      yolo26n_seed0_best.pt + .onnx (board model), yolo26n_A2_seed0_best.pt + .onnx (UW-Aug)
  code/        git-tracked files only (no outputs, caches or secrets), files > 5 MB skipped: underwater/benchmark
               (src, notebooks, aggregate.py, robustness.py, eval_extra.py, make_submission.py, build_notebooks.py,
               requirements, README), underwater/jetson, gooba/agent, gooba/mission_app
  results/     results/summary/*, board/*.json (latest board run) + board/abl/*.json (A1 speed: yolo26n + UW-Enh)
               + board/stress/result_*.json|md (10-min stress test), notebook04 README + config_summary.csv,
               rfdetr_from_log/README.md,
               teammate_yolo12n/summary.md, gooba/agent/out_real workflow.png + pareto.png
  params_versions.json   versions, epochs, batch, seeds (mean +- std when > 1 seed), data, board, quantization and the
                         submission's pycocotools score: every value read from the run / board / quant jsons
  echi5a_predictions.json (run make_submission.py first), and an empty rapport/ for the PDF report.
--overwrite deletes the folder only if it carries MARKER (it was built by this script).
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
UW = REPO / "underwater"
RES = HERE / "results"
OUT_ROOT = UW / "deliverables"
DEST = OUT_ROOT / "echi5a"
ZIP = OUT_ROOT / "echi5a_deliverables.zip"
MARKER = ".echi5a_deliverables"
DATA_ROOT = UW / "data" / "raw" / "UW-prepared"
BENCH_CODE = ["src", "notebooks", "aggregate.py", "robustness.py", "eval_extra.py", "make_submission.py",
              "build_notebooks.py", "requirements_benchmark.txt", "README_benchmark.md"]
OTHER_CODE = ["underwater/jetson", "gooba/agent", "gooba/mission_app"]
MAX_CODE_BYTES = 5 * 1024 ** 2
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE))


def make_zip():
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(DEST.rglob("*")):
            if p.name == MARKER:
                continue
            arc = Path("echi5a") / p.relative_to(DEST)
            if p.is_dir():
                if not any(p.iterdir()):
                    z.writestr(arc.as_posix() + "/", "")  # empty rapport/ kept as a directory entry
            else:
                z.write(p, arc.as_posix())
    print(f"wrote {ZIP} ({ZIP.stat().st_size / 1024 ** 2:.1f} MB)")


def cp(src, rel):
    dst = DEST / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def put(data, rel):
    dst = DEST / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data)


def tracked(*paths):
    out = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z", "--", *paths], capture_output=True, check=True).stdout
    return [p.decode() for p in out.split(b"\0") if p]


def run_file(folder, zname, member):
    """Bytes of a run file: from the extracted result folder when present, else from the result zip."""
    p = RES / folder / member
    if p.is_file():
        return p.read_bytes()
    with zipfile.ZipFile(RES / zname) as z:
        return z.read(member)


def seeds_block():
    """Seeds per config from the run jsons (same loader as aggregate.py); mean +- std (n-1) when > 1 seed."""
    import aggregate
    runs, _, _ = aggregate.load([str(RES)])
    out = {}
    for label, abl in (("yolo26n A0 (board model)", "A0"), ("yolo26n A2 (UW-Aug)", "A2")):
        rs = sorted((r for r in runs if r["model"] == "yolo26n" and r.get("ablation_id") == abl and not r.get("smoke")),
                    key=lambda r: r["seed"])
        e = {"seeds": [r["seed"] for r in rs],
             "per_seed": {str(r["seed"]): {"val_map50_95": r["val"]["map"], "test_map50_95": r["test"]["map"]} for r in rs}}
        for k, get in (("val_map50_95", lambda r: r["val"]["map"]), ("test_map50_95", lambda r: r["test"]["map"]),
                       ("test_map50", lambda r: r["test"]["map50"])):
            v = [get(r) for r in rs]
            if len(v) > 1:
                e[f"{k}_mean"], e[f"{k}_std"] = round(statistics.fmean(v), 4), round(statistics.stdev(v), 4)
        out[label] = e
    return out


def model_entry(d, role):
    return {"role": role, "run": f"{d.get('run_name') or d['model']}_seed{d['seed']}", "ablation": d.get("ablation_id"),
            "preproc": d.get("preproc"), "aug": d.get("aug") or "none", "seed": d["seed"],
            "epochs": d["epochs"], "epochs_trained": d["epochs_trained"], "batch": d["batch_used"],
            "hyperparameters": d["hyperparameters"], "uw_aug": d.get("uw_aug"),
            "train_time_min": d.get("train_time_min"), "accelerator": d.get("accelerator"),
            "params_m": d.get("params_m"), "gflops": d.get("gflops"),
            "val_map50_95": d["val"]["map"], "test_map50_95": d["test"]["map"], "test_map50": d["test"]["map50"],
            "test_unseen_map50_95": (d.get("test_unseen") or {}).get("map"), "onnx": d.get("onnx"),
            "training_versions": d.get("versions"), "created": d.get("created")}


def build():
    from common import submission
    from common.dataset import DatasetInfo
    sub_path = RES / "submission" / "echi5a_predictions.json"
    if not sub_path.is_file():
        raise SystemExit(f"{sub_path} missing: run make_submission.py --team echi5a --run yolo26n_seed0 first")
    DEST.mkdir(parents=True)
    (DEST / MARKER).write_text("built by build_deliverables.py; safe to replace with --overwrite\n", encoding="utf-8")

    # models
    for m in ("yolo26n_seed0_best.pt", "yolo26n_seed0.onnx"):
        put(run_file("yolo26n_results", "yolo26n_results.zip", f"yolo26n/{m}"), f"models/{m}")
    for m in ("yolo26n_A2_seed0_best.pt", "yolo26n_A2_seed0.onnx"):
        put(run_file("abl-1-job2_acc6_results", "abl-1-job2_acc6_results.zip", f"yolo26n_A2/{m}"), f"models/{m}")
    a0 = json.loads(run_file("yolo26n_results", "yolo26n_results.zip", "yolo26n/yolo26n_seed0.json"))
    a2 = json.loads(run_file("abl-1-job2_acc6_results", "abl-1-job2_acc6_results.zip", "yolo26n_A2/yolo26n_A2_seed0.json"))

    # code: git-tracked files only
    code = tracked(*[f"underwater/benchmark/{p}" for p in BENCH_CODE], *OTHER_CODE)
    big = [p for p in code if (REPO / p).stat().st_size > MAX_CODE_BYTES]
    for p in code:
        if p not in big:
            cp(REPO / p, Path("code") / p)

    # results
    for f in sorted((RES / "summary").iterdir()):
        if f.is_file():
            cp(f, Path("results/summary") / f.name)
    for f in sorted((RES / "board").glob("*.json")):
        cp(f, Path("results/board") / f.name)
    for pattern in ("abl/*.json", "stress/result_*.json", "stress/result_*.md"):
        for f in sorted((RES / "board").glob(pattern)):
            cp(f, Path("results/board") / f.relative_to(RES / "board"))
    for rel in ("notebook04/README.md", "notebook04/config_summary.csv", "rfdetr_from_log/README.md",
                "teammate_yolo12n/summary.md"):
        cp(RES / rel, Path("results") / rel)
    for n in ("workflow.png", "pareto.png"):
        cp(REPO / "gooba" / "agent" / "out_real" / n, Path("results/gooba_agent") / n)

    # submission + its pycocotools score, recomputed here
    cp(sub_path, "echi5a_predictions.json")
    names = DatasetInfo(DATA_ROOT).names
    s = submission.score(json.loads(sub_path.read_text(encoding="utf-8")), DATA_ROOT / "coco_test.json", names)

    # params_versions.json: every value read from the run / board / quant files
    board = json.loads((RES / "board" / "bench_jetson_yolo26n_seed0_best.json").read_text(encoding="utf-8"))
    quant = json.loads((RES / "board" / "quant_eval_yolo26n_seed0_best.json").read_text(encoding="utf-8"))
    uw_f = RES / "board" / "abl" / "bench_jetson_yolo26n_seed0_best_uw.json"
    uw = json.loads(uw_f.read_text(encoding="utf-8")) if uw_f.is_file() else None
    stress_f = sorted((RES / "board" / "stress").glob("result_yolo26n_seed0_best_*.json"))
    stress = json.loads(stress_f[-1].read_text(encoding="utf-8")) if stress_f else None
    counts = {sp: len([p for p in (DATA_ROOT / sp / "images").iterdir() if p.is_file()])
              for sp in ("train", "val", "test", "test_unseen")}
    params = {
        "team": "echi5a",
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "data": {"dataset": "Kaggle dataset uw-prepared (folder UW-prepared), dataset version A",
                 "classes": names, "images": counts,
                 "note": "test_unseen is a subset of test; imgsz 640 (images 640x360)",
                 "leakage_check": {k: v for k, v in a0["dataset_report"].items() if k.startswith("shared_")}},
        "seeds": seeds_block(),
        "models": {"yolo26n_seed0": model_entry(a0, "board model + test submission"),
                   "yolo26n_A2_seed0": model_entry(a2, "UW-Aug variant (robustness)")},
        "prediction": a0.get("prediction") or {"imgsz": 640, "conf": 0.001, "iou": 0.7, "max_det": 300},
        "evaluator": a0.get("evaluator"),
        "board": {"device": "Jetson Nano B01 4 GB",
                  "jetpack": "4.6 (L4T R32.6 / R32.7), see code/underwater/jetson/SETUP_JETSON.md",
                  "container": "ultralytics/ultralytics:latest-jetson-jetpack4", "measured_versions": board["board"],
                  "precision": board["precision"], "imgsz": board["imgsz"], "protocol": board["protocol"],
                  "gpu_mhz": board["clocks"].get("gpu_mhz_max_during"),
                  "end_to_end": {k: board["end_to_end"].get(k) for k in ("fps", "p50_ms", "p95_ms") if k in board["end_to_end"]},
                  "jury": board.get("jury"), "created": board["created"],
                  "a1_speed_uw_enh": None if uw is None else {
                      "engine": uw["model"], "preproc": uw["preproc"], "note": "same network as A0 + UW-Enh in the timing",
                      "end_to_end": {k: uw["end_to_end"].get(k) for k in ("fps", "p50_ms", "p95_ms")},
                      "uw_correction_ms": {k: (uw.get("uw_correction") or {}).get(k) for k in ("p50_ms", "p95_ms")},
                      "created": uw["created"]},
                  "a2_speed": "same network as A0: A0's end_to_end applies",
                  "sustained_10min": None if stress is None else {
                      "script": "board_bench.py (its own pipeline timing)", "minutes": stress["stress"]["minutes"],
                      "images": stress["stress"]["images"], "fps_overall": stress["stress"]["fps"],
                      "fps_first_last_window": [stress["stress"]["windows"][0]["fps"], stress["stress"]["windows"][-1]["fps"]],
                      "p95_ms_range": [min(w["p95_ms"] for w in stress["stress"]["windows"]),
                                       max(w["p95_ms"] for w in stress["stress"]["windows"])],
                      "temperature_c": [stress.get("temperature_before_c"),
                                        max(w["temperature_c"] for w in stress["stress"]["windows"])],
                      "clocks_mhz": {"cpu": sorted({w["cpu_mhz"] for w in stress["stress"]["windows"]}),
                                     "gpu": sorted({w["gpu_mhz"] for w in stress["stress"]["windows"]})},
                      "ram_mb": {"before": stress.get("ram_before_mb"), "running": stress.get("ram_running_mb"),
                                 "process_peak": stress.get("process_peak_mb")},
                      "date": stress.get("date")}},
        "quantization": {"model": quant["model"], "n_images": quant["n_images"], "protocol": quant["protocol"],
                         "fp32_map50_95": quant["fp32"]["map"], "fp16_map50_95": quant["fp16"]["map"],
                         "delta_map50_95": quant["delta_map"], "speedup_fp16": quant["speedup_fp16"]},
        "submission": {"file": "echi5a_predictions.json", "run": "yolo26n_seed0",
                       "pycocotools_on_all_test_images": {"n_images": s["n_images"], "map50_95": round(s["map"], 4),
                                                          "map50": round(s["map50"], 4), "ar100": round(s["recall"], 4)}},
    }
    (DEST / "params_versions.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    (DEST / "rapport").mkdir()
    print("skipped code files > 5 MB:", big or "none")
    print("seeds:", {k: v["seeds"] for k, v in params["seeds"].items()})
    print("submission pycocotools:", params["submission"]["pycocotools_on_all_test_images"])
    print("board end-to-end:", params["board"]["end_to_end"])
    print(f"wrote {DEST}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--overwrite", action="store_true", help="replace the existing folder (only one built by this script)")
    g.add_argument("--rezip", action="store_true", help="only rebuild the zip from the existing folder")
    a = ap.parse_args()
    if a.rezip:
        if not DEST.is_dir():
            raise SystemExit(f"{DEST} missing: build it first")
        make_zip()
        return
    if DEST.exists():
        if not a.overwrite:
            raise SystemExit(f"{DEST} exists: not overwriting (pass --overwrite)")
        if not (DEST / MARKER).is_file():
            raise SystemExit(f"{DEST} has no {MARKER}: not built by this script, not deleting it")
        shutil.rmtree(DEST)
    build()
    make_zip()


if __name__ == "__main__":
    main()
