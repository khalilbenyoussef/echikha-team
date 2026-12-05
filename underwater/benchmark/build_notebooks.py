"""Generate the self-contained Kaggle notebooks of the benchmark.

Kaggle cannot import local files, so each notebook embeds src/common/*.py and its runner with %%writefile
cells. Edit the code in src/ and re-run this script; never edit the generated notebooks by hand.

    .venv/Scripts/python underwater/benchmark/build_notebooks.py          -> underwater/benchmark/notebooks/*.ipynb
Local smoke runs (paths switched by BENCH_* environment variables): see run_local_smoke.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"
OUT = HERE / "notebooks"
COMMON = ["__init__.py", "dataset.py", "coco_eval.py", "profile.py", "results.py", "underwater.py"]

PINS = {
    "ultralytics": ["ultralytics==8.4.227", "pycocotools==2.0.11", "onnx>=1.16", "onnxslim>=0.1.50", "onnxruntime>=1.18"],
    "rfdetr": ["rfdetr[train,onnx]==1.13.0", "pycocotools==2.0.11", "onnx>=1.16", "onnxruntime>=1.18", "onnxslim>=0.1.50"],
    "deim": ["pycocotools==2.0.11", "faster-coco-eval>=1.6.5", "onnx>=1.16", "onnxsim>=0.4.36", "onnxruntime>=1.18",
             "calflops", "transformers", "tensorboard", "scipy", "PyYAML"],
}

ENV_CELL = '''# ---- environment (do not edit) : local runs override CONFIG with BENCH_* variables (run_local_smoke.py)
import os, sys, json, time, shutil, platform, subprocess, traceback, importlib
from pathlib import Path
E = os.environ.get
LOCAL = E("BENCH_LOCAL") == "1"
ON_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ or Path("/kaggle/working").is_dir()
DATA_ROOT = E("BENCH_DATA_ROOT", DATA_ROOT)
SMOKE = E("BENCH_SMOKE", "1" if SMOKE else "0") == "1"
DEVICE = E("BENCH_DEVICE", str(DEVICE))
SEEDS = json.loads(E("BENCH_SEEDS", json.dumps(SEEDS)))
ACCOUNT_TAG = E("BENCH_ACCOUNT_TAG", ACCOUNT_TAG)
PREPROC = E("BENCH_PREPROC", globals().get("PREPROC", "none"))  # only nb_ultralytics has the "uw" option
WORKERS = int(E("BENCH_WORKERS", "0" if platform.system() == "Windows" else "4"))  # Windows: workers>0 -> paging-file crash
WORK = Path(E("BENCH_WORK", "/kaggle/working")).resolve()  # saved as notebook output: results, zip, predictions
SCRATCH = Path(E("BENCH_SCRATCH", "/tmp/bench" if ON_KAGGLE and not LOCAL else str(WORK))).resolve()  # data copies, runs
WORK.mkdir(parents=True, exist_ok=True)
SCRATCH.mkdir(parents=True, exist_ok=True)
os.chdir(WORK)
for d in ("bench_src/common", "bench_src/runners"):
    Path(d).mkdir(parents=True, exist_ok=True)
LAT_WARMUP, LAT_RUNS = (5, 20) if SMOKE else (30, 200)
if SMOKE:
    EPOCHS, PATIENCE = 1, 1
T_START = time.time()
print(f"LOCAL={LOCAL} KAGGLE={ON_KAGGLE} SMOKE={SMOKE} DEVICE={DEVICE} WORKERS={WORKERS} WORK={WORK}")
print(f"DATA_ROOT={DATA_ROOT} DATASET_VERSION={DATASET_VERSION} PREPROC={PREPROC} SEEDS={SEEDS} EPOCHS={EPOCHS}")
'''

INSTALL_CELL = '''# ---- install (pinned; skipped for local runs, which use the project .venv)
PKGS = {pkgs!r}
if not LOCAL:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-warn-conflicts", *PKGS], check=True)
import torch
if DEVICE != "cpu" and not torch.cuda.is_available():
    print("no CUDA GPU -> DEVICE=cpu"); DEVICE = "cpu"
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "|",
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] or "cpu")
'''

IMPORT_CELL = '''# ---- import the embedded code
sys.path.insert(0, str(WORK / "bench_src"))
from common import dataset as ds, coco_eval, results as res
from common import profile as prof
from runners import {runner} as R
for m in (ds, coco_eval, res, prof, R):
    importlib.reload(m)
OUT_NAME = res.run_name({run_base}, DATASET_VERSION, PREPROC)  # <model> for A0, <model>_A1 ... for ablation runs
print("run:", OUT_NAME, "| ablation id:", res.ablation_id(DATASET_VERSION, PREPROC))
'''

DATA_CELL = '''# ---- dataset: locate (auto-detect under /kaggle/input), sanity checks, smoke subset, conversions
data = ds.prepare(DATA_ROOT, SCRATCH / "data_work", need={need!r}, smoke=SMOKE)
if PREPROC != "none":  # corrected copies of train/valid/test (same names), used for training AND prediction
    data = ds.apply_preproc(data, PREPROC, SCRATCH / "data_work", examples_dir=WORK / OUT_NAME / "plots")
print("COCO ground truth:", data["coco_root"])
print("YOLO data.yaml   :", data["yolo_yaml"])
'''

RUN_CELL = '''# ---- train -> predict val+test -> common evaluator -> profile -> ONNX, for each seed
OUT = WORK / OUT_NAME
OUT.mkdir(parents=True, exist_ok=True)
cfg = dict({cfg_items}, device=DEVICE, workers=WORKERS, dataset_version=DATASET_VERSION, preproc=PREPROC,
           account_tag=ACCOUNT_TAG, smoke=SMOKE, runs_dir=str(SCRATCH / "runs"), lat_warmup=LAT_WARMUP, lat_runs=LAT_RUNS)
R.write_params(OUT / "params.yaml", cfg)
(OUT / "dataset_report.json").write_text(json.dumps(data["report"], indent=2, default=str))
deadline = T_START + TIME_BUDGET_H * 3600
for i, seed in enumerate(SEEDS):
    left = len(SEEDS) - i
    cfg["time_budget_h"] = max(0.05, ((deadline - time.time()) / 3600 - 0.4 * left) / left)  # 0.4 h/seed for eval+export
    print(f"=== seed {{seed}}: training budget {{cfg['time_budget_h']:.2f}} h ===")
    try:
        R.run_seed(cfg, seed, data, OUT, WORK / "preds")
    except Exception:
        traceback.print_exc()
print(f"total {{(time.time() - T_START) / 60:.1f}} min")
'''

ZIP_CELL = '''# ---- one small file to download: json + ONNX + best weights + plots
for j in sorted(OUT.glob("*_seed*.json")):
    r = json.loads(j.read_text())
    print(j.name, "|", r.get("ablation_id"), "| test mAP50-95", r["test"].get("map"), "| mAP50", r["test"].get("map50"),
          "| p50", r.get("latency_p50_ms"), "ms | errors:", [e["stage"] for e in r["errors"]])
ZIP = res.zip_dir(OUT, WORK / f"{OUT_NAME}_results.zip")
'''

FOOTER_MD = '''## Collect the result
After **Save Version -> Save & Run All (Commit)** finishes: open the version -> **Output** -> download
`{zip}` (json + ONNX + best weights + plots). Put it in `underwater/benchmark/results/` and run
`python underwater/benchmark/aggregate.py`.'''


def code(src):
    return nbf.v4.new_code_cell(src.strip("\n"))


def md(src):
    return nbf.v4.new_markdown_cell(src.strip("\n"))


def writefile_cells(runner_file):
    cells = []
    for f in COMMON:
        cells.append(code(f"%%writefile bench_src/common/{f}\n" + (SRC / "common" / f).read_text(encoding="utf-8")))
    for f in ("__init__.py", runner_file):
        cells.append(code(f"%%writefile bench_src/runners/{f}\n" + (SRC / "runners" / f).read_text(encoding="utf-8")))
    return cells


def notebook(title_md, config_src, pkgs, runner, need, cfg_items, run_base, zip_name):
    nb = nbf.v4.new_notebook()
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"},
                   "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}}
    nb.cells = [md(title_md), code(config_src), code(ENV_CELL),
                code(INSTALL_CELL.format(pkgs=pkgs)), md("### Embedded benchmark code (generated from `underwater/benchmark/src/`)"),
                *writefile_cells(runner + ".py"), code(IMPORT_CELL.format(runner=runner, run_base=run_base)),
                code(DATA_CELL.format(need=need)), code(RUN_CELL.format(cfg_items=cfg_items)), code(ZIP_CELL),
                md(FOOTER_MD.format(zip=zip_name))]
    return nb


COMMON_MD = '''Standardized SmallTrash-Net benchmark: same data and splits, imgsz 640, seeds, and ONE evaluator
(`common/coco_eval.py`, pycocotools; classes matched by name) for every model.
Run with **GPU T4 x2, Internet On**, then **Save Version -> Save & Run All (Commit)** (runs in the background, 12 h max).
Only the CONFIG cell is meant to be edited.'''

NB_ULTRA = dict(
    title_md="# SmallTrash-Net benchmark: Ultralytics (YOLO11n / YOLO26n / YOLOv12n)\n" + COMMON_MD + '''

Same hyper-parameters for every YOLO model (`params.yaml`): imgsz 640, 100 epochs, patience 20, batch 32 (halved on
CUDA OOM), cos_lr, default augmentation. ONNX: opset 12, 1x3x640x640, classic head with NMS after inference
(`nms=None`; YOLO26's NMS-free head needs TensorRT >= 8.5, the Jetson Nano has 8.2).

Pre-processing ablation: `PREPROC = "uw"` corrects every train/valid/test image (`common/underwater.py`: red-channel
compensation, gray-world white balance, CLAHE on LAB L) into cached copies with the same file names, before
training AND prediction. The run is then named `<model>_A1` (data A) or `<model>_A3` (data B).''',
    config_src='''# ================================ CONFIG (edit here) ================================
MODEL           = "yolo11n"   # "yolo11n" | "yolo26n" | "yolo12n"  (same hyper-parameters for all)
DATA_ROOT       = "/kaggle/input/uw-prepared/UW-prepared"  # folder with data.yaml (copy the path from Input; auto-detected under /kaggle/input if wrong)
DATASET_VERSION = "A"         # "A" = balanced (benchmark) | "B" = balanced + underwater augmentation
PREPROC         = "none"      # "none" | "uw" (red compensation + gray-world + CLAHE on every train/val/test image)
                              # ablation id: A0 = A+none (benchmark), A1 = A+uw, A2 = B+none, A3 = B+uw
SEEDS           = [0]         # [0] for the benchmark, [0, 1, 2] for the final model
EPOCHS          = 100
PATIENCE        = 20
BATCH           = 32          # halved automatically on CUDA OOM
SMOKE           = False       # True: 50 train / 20 val / 20 test images, 1 epoch, short latency run
ACCOUNT_TAG     = "account-1" # which Kaggle account ran this (stored in the results json)
TIME_BUDGET_H   = 5.0         # whole notebook budget (h): training stops early so results are back in time
DEVICE          = 0           # 0 = one GPU, "0,1" = both T4s (DDP), "cpu"
''',
    pkgs=PINS["ultralytics"], runner="ultralytics_runner", need=("yolo",),
    cfg_items='model=E("BENCH_MODEL", MODEL), epochs=EPOCHS, patience=PATIENCE, batch=int(E("BENCH_BATCH", BATCH))',
    run_base='E("BENCH_MODEL", MODEL)',
    zip_name="<run>_results.zip: yolo11n_results.zip for A0, yolo26n_A1_results.zip for an ablation run",
)

NB_RFDETR = dict(
    title_md="# SmallTrash-Net benchmark: RF-DETR Nano\n" + COMMON_MD + '''

RF-DETR Nano (rfdetr 1.13) trained on the COCO export at **resolution 640**: rfdetr requires a multiple of
patch_size x num_windows = 16 x 2 = 32 for Nano (and its training resize uses multiples of 64), so 640 is used
as-is. Effective batch 16 (batch_size x grad_accum_steps), rfdetr early stopping (patience 10) and best
checkpoint. ONNX with rfdetr's exporter: opset 12 is tried, opset 17 is used (attention needs >= 14, GridSample >= 16).''',
    config_src='''# ================================ CONFIG (edit here) ================================
DATA_ROOT       = "/kaggle/input/uw-prepared/UW-prepared"  # folder with data.yaml (copy the path from Input; auto-detected under /kaggle/input if wrong)
DATASET_VERSION = "A"         # "A" = balanced (benchmark) | "B" = balanced + underwater augmentation
SEEDS           = [0]
EPOCHS          = 100         # early stopping usually ends sooner; TIME_BUDGET_H is the hard stop
PATIENCE        = 10          # rfdetr early-stopping patience (epochs)
BATCH_SIZE      = 8           # x grad_accum_steps = 16 effective; halved automatically on CUDA OOM
SMOKE           = False       # True: 50 train / 20 val / 20 test images, 1 epoch, short latency run
ACCOUNT_TAG     = "account-2"
TIME_BUDGET_H   = 5.0         # whole notebook budget (h): training stops early so results are back in time
DEVICE          = 0           # 0 = GPU, "cpu"
''',
    pkgs=PINS["rfdetr"], runner="rfdetr_runner", need=("coco",),
    cfg_items='epochs=EPOCHS, patience=PATIENCE, batch_size=int(E("BENCH_BATCH", BATCH_SIZE)), '
              'progress_bar=None if not LOCAL else "tqdm"',
    run_base='"rfdetr_nano"', zip_name="rfdetr_nano_results.zip",
)

NB_DEIM = dict(
    title_md="# SmallTrash-Net benchmark (OPTIONAL): D-FINE-N trained with DEIM\n" + COMMON_MD + '''

Clones the official DEIM repo (github.com/ShihuaHuang95/DEIM), writes a COCO dataset config
(`remap_mscoco_category: False`) and a D-FINE-N + DEIM config whose epoch schedule is the official N recipe scaled
to EPOCHS, fine-tunes from the COCO DEIM-D-FINE-N checkpoint (Google Drive; falls back to the ImageNet backbone),
then exports ONNX with the repo's `tools/deployment/export_onnx.py` (opset 16). Every stage is guarded: if
something fails, the notebook prints `STAGE '...' FAILED -> skipped` and still produces the results zip.''',
    config_src='''# ================================ CONFIG (edit here) ================================
DATA_ROOT       = "/kaggle/input/uw-prepared/UW-prepared"  # folder with data.yaml (copy the path from Input; auto-detected under /kaggle/input if wrong)
DATASET_VERSION = "A"         # "A" = balanced (benchmark) | "B" = balanced + underwater augmentation
SEEDS           = [0]
EPOCHS          = 100         # the DEIM schedule (aug policy, mixup, no-aug last epochs) is scaled to this
BATCH           = 32          # total batch; lr scaled linearly from the official 128
SMOKE           = False       # True: 50 train / 20 val / 20 test images, 1 epoch, short latency run
ACCOUNT_TAG     = "account-3"
TIME_BUDGET_H   = 5.0         # whole notebook budget (h): training stops early so results are back in time
DEVICE          = 0           # 0 = GPU, "cpu"
PATIENCE        = None        # (DEIM keeps the best checkpoint; no early stopping)
''',
    pkgs=PINS["deim"] + ["gdown"], runner="deim_runner", need=("coco",),
    cfg_items='epochs=max(EPOCHS, 2), batch=int(E("BENCH_BATCH", BATCH))',
    run_base='"dfine_n_deim"', zip_name="dfine_n_deim_results.zip",
)

NOTEBOOKS = {"nb_ultralytics.ipynb": NB_ULTRA, "nb_rfdetr_nano.ipynb": NB_RFDETR, "nb_deim_dfine_n.ipynb": NB_DEIM}


def main(names=None):
    OUT.mkdir(parents=True, exist_ok=True)
    for fname, spec in NOTEBOOKS.items():
        if names and fname not in names:
            continue
        nb = notebook(**spec)
        nbf.validate(nb)
        nbf.write(nb, OUT / fname)
        print(f"wrote {OUT / fname} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main(sys.argv[1:])
