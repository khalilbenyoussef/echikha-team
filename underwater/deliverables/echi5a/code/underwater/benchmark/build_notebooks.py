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


def writefile_cells(runner_file, common=COMMON):
    cells = []
    for f in common:
        cells.append(code(f"%%writefile bench_src/common/{f}\n" + (SRC / "common" / f).read_text(encoding="utf-8")))
    for f in ("__init__.py", runner_file):
        cells.append(code(f"%%writefile bench_src/runners/{f}\n" + (SRC / "runners" / f).read_text(encoding="utf-8")))
    return cells


def notebook(title_md, config_src, pkgs, runner, need, cfg_items, run_base, zip_name, common=COMMON, cells=None):
    """`cells` replaces some of the shared cells (keys env, import, data, run, zip, footer) for one notebook only."""
    c = {"env": ENV_CELL, "import": IMPORT_CELL.format(runner=runner, run_base=run_base),
         "data": DATA_CELL.format(need=need), "run": RUN_CELL.format(cfg_items=cfg_items), "zip": ZIP_CELL,
         "footer": FOOTER_MD.format(zip=zip_name), **(cells or {})}
    nb = nbf.v4.new_notebook()
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"},
                   "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}}
    nb.cells = [md(title_md), code(config_src), code(c["env"]),
                code(INSTALL_CELL.format(pkgs=pkgs)), md("### Embedded benchmark code (generated from `underwater/benchmark/src/`)"),
                *writefile_cells(runner + ".py", common), code(c["import"]),
                code(c["data"]), code(c["run"]), code(c["zip"]),
                md(c["footer"])]
    return nb


COMMON_MD = '''Standardized SmallTrash-Net benchmark: same data and splits, imgsz 640, seeds, and ONE evaluator
(`common/coco_eval.py`, pycocotools; classes matched by name) for every model.
Run with **GPU T4 x2, Internet On**, then **Save Version -> Save & Run All (Commit)** (runs in the background, 12 h max).
Only the CONFIG cell is meant to be edited.'''

# ---- nb_ultralytics: its own cells (PLAN presets, AUG, SUBSET, submission file); the other notebooks keep the shared ones
ULTRA_ENV_CELL = '''# ---- environment (do not edit) : local runs override CONFIG with BENCH_* variables (run_local_smoke.py)
import os, sys, json, time, shutil, platform, subprocess, traceback, importlib, re
from pathlib import Path
E = os.environ.get
LOCAL = E("BENCH_LOCAL") == "1"
ON_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ or Path("/kaggle/working").is_dir()
DATA_ROOT = E("BENCH_DATA_ROOT", DATA_ROOT)
SMOKE = E("BENCH_SMOKE", "1" if SMOKE else "0") == "1"
DEVICE = E("BENCH_DEVICE", str(DEVICE))
SEEDS = json.loads(E("BENCH_SEEDS", json.dumps(SEEDS)))
ACCOUNT_TAG = E("BENCH_ACCOUNT_TAG", ACCOUNT_TAG)
PLAN = E("BENCH_PLAN", PLAN)
JOB = E("BENCH_JOB", str(JOB))
JOB = int(JOB) if JOB in ("1", "2") else JOB
FINAL_CFG = E("BENCH_FINAL_CFG", FINAL_CFG)
PREPROC = E("BENCH_PREPROC", PREPROC)
AUG = E("BENCH_AUG", AUG)
SUBSET = E("BENCH_SUBSET", SUBSET)
_workers = "0" if platform.system() == "Windows" else ("2" if PLAN != "custom" and JOB == "both" else "4")
WORKERS = int(E("BENCH_WORKERS", _workers))  # Windows: workers>0 -> paging-file crash; JOB="both": 2 per job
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
print(f"PLAN={PLAN} JOB={JOB} DATA_ROOT={DATA_ROOT} DATASET_VERSION={DATASET_VERSION} PREPROC={PREPROC} AUG={AUG} "
      f"SUBSET={SUBSET} SEEDS={SEEDS} EPOCHS={EPOCHS}")
'''

ULTRA_IMPORT_CELL = '''# ---- import the embedded code
sys.path.insert(0, str(WORK / "bench_src"))
from common import dataset as ds, coco_eval, results as res, submission, uw_aug
from common import profile as prof
from runners import ultralytics_runner as R
for m in (ds, coco_eval, res, submission, uw_aug, prof, R):
    importlib.reload(m)
if PLAN == "custom":
    OUT_NAME = res.run_name(E("BENCH_MODEL", MODEL), DATASET_VERSION, PREPROC, AUG, SUBSET)  # <model> for A0, <model>_A1 ...
    print("run:", OUT_NAME, "| ablation id:", res.ablation_id(DATASET_VERSION, PREPROC, AUG, SUBSET))
else:  # presets: fixed protocol; TIME_BUDGET_H is only a safety stop ("cut": true in the json if it ends a training)
    DATASET_VERSION, TIME_BUDGET_H = R.PRESET["dataset_version"], R.PRESET["time_budget_h"]
    EPOCHS, PATIENCE = (1, 1) if SMOKE else (R.PRESET["epochs"], R.PRESET["patience"])
    for j in R.plan_jobs(PLAN, JOB, FINAL_CFG):
        print(f"PLAN {PLAN} job {j['job']}: {j['model']} {j['ablation']} ({res.ABLATION_LABELS[j['ablation']]}), seed {j['seed']}")
    print(f"EPOCHS={EPOCHS} PATIENCE={PATIENCE} TIME_BUDGET_H={TIME_BUDGET_H} (safety stop) WORKERS={WORKERS}")
'''

ULTRA_DATA_CELL = '''# ---- dataset: locate (auto-detect under /kaggle/input), sanity checks, smoke subset, conversions
data = ds.prepare(DATA_ROOT, SCRATCH / "data_work", need=("yolo",), smoke=SMOKE)
if PLAN == "custom":  # UW-Enh copies (PREPROC="uw") and train subset (SUBSET); presets do this per job in the next cell
    data = R.job_data(data, PREPROC, SUBSET, SCRATCH / "data_work", examples_dir=WORK / OUT_NAME / "plots")
print("COCO ground truth:", data["coco_root"])
print("YOLO data.yaml   :", data["yolo_yaml"])
'''

ULTRA_RUN_CELL = '''# ---- train -> predict val+test -> common evaluator -> submission file -> profile -> ONNX
cfg = dict(model=E("BENCH_MODEL", MODEL), epochs=EPOCHS, patience=PATIENCE, batch=int(E("BENCH_BATCH", BATCH)),
           device=DEVICE, workers=WORKERS, dataset_version=DATASET_VERSION, preproc=PREPROC, aug=AUG, subset=SUBSET,
           account_tag=ACCOUNT_TAG, smoke=SMOKE, runs_dir=str(SCRATCH / "runs"), lat_warmup=LAT_WARMUP, lat_runs=LAT_RUNS)
if PLAN == "custom":
    OUT = WORK / OUT_NAME
    OUT.mkdir(parents=True, exist_ok=True)
    R.write_params(OUT / "params.yaml", cfg)
    (OUT / "dataset_report.json").write_text(json.dumps(data["report"], indent=2, default=str))
    deadline = T_START + TIME_BUDGET_H * 3600
    for i, seed in enumerate(SEEDS):
        left = len(SEEDS) - i
        cfg["time_budget_h"] = max(0.05, ((deadline - time.time()) / 3600 - 0.4 * left) / left)  # 0.4 h/seed for eval+export
        print(f"=== seed {seed}: training budget {cfg['time_budget_h']:.2f} h ===")
        try:
            R.run_seed(cfg, seed, data, OUT, WORK / "preds")
        except Exception:
            traceback.print_exc()
    OUT_DIRS, ZIP_NAME = [OUT], f"{OUT_NAME}_results.zip"
else:  # JOB 1 / 2: this process, GPU 0; JOB "both": one subprocess per GPU (logs in /kaggle/working/logs)
    import torch
    N_GPUS = torch.cuda.device_count() if DEVICE != "cpu" else 0
    OUT_DIRS = R.run_plan(PLAN, JOB, FINAL_CFG, data, cfg, WORK, SCRATCH / "data_work", T_START, TIME_BUDGET_H, N_GPUS)
    ZIP_NAME = f"{PLAN}-job{JOB}_{ACCOUNT_TAG}_results.zip"
print(f"total {(time.time() - T_START) / 60:.1f} min")
'''

ULTRA_ZIP_CELL = '''# ---- one small file to download: json + submission file + ONNX + best weights + plots
for out in OUT_DIRS:
    for j in sorted(Path(out).glob("*_seed*.json")):
        if not re.search(r"_seed\\d+\\.json$", j.name):  # skip <run>_seed<k>_coco_test.json (the submission file)
            continue
        r = json.loads(j.read_text())
        sub = (r.get("coco_submission") or {}).get("pycocotools") or {}
        print(j.name, "|", r.get("ablation_id"), "| val mAP50-95", r["val"].get("map"), "| test", r["test"].get("map"),
              "| test mAP50", r["test"].get("map50"), "| coco_test.json", sub.get("map"),
              "| CHECK" if (r.get("coco_submission") or {}).get("flag") else "", "| cut", r.get("cut"),
              "| p50", r.get("latency_p50_ms"), "ms | errors:", [e["stage"] for e in r["errors"]])
        if r.get("uw_aug"):
            st = r["uw_aug"].get("stats") or {}
            print("    UW-Aug:", st.get("calls"), "calls,", st.get("counts"), "|", st.get("ms_per_call"), "ms/call |",
                  r["uw_aug"].get("samples"))
ZIP = (res.zip_dir(OUT_DIRS[0], WORK / ZIP_NAME) if PLAN == "custom" else res.zip_dirs(OUT_DIRS, WORK / ZIP_NAME))
'''

ULTRA_FOOTER_MD = '''## Collect the result
After **Save Version -> Save & Run All (Commit)** finishes: open the version -> **Output** -> download the zip
(json + `<run>_seed<k>_coco_test.json` submission file + ONNX + best weights + plots): `<run>_results.zip` for
PLAN="custom" (`yolo11n_results.zip`, `yolo26n_A1_results.zip` ...), `<PLAN>-job<JOB>_<ACCOUNT_TAG>_results.zip` for a
preset (`abl-1-job2_account-6_results.zip`). Put it in `underwater/benchmark/results/` and run
`python underwater/benchmark/aggregate.py`.'''

NB_ULTRA = dict(
    title_md="# SmallTrash-Net benchmark: Ultralytics (YOLO11n / YOLO26n / YOLOv12n)\n" + COMMON_MD + '''

Same hyper-parameters for every YOLO model (`params.yaml`): imgsz 640, batch 32 (halved on CUDA OOM), cos_lr,
default augmentation. ONNX: opset 12, 1x3x640x640, classic head with NMS after inference (`nms=None`; YOLO26's
NMS-free head needs TensorRT >= 8.5, the Jetson Nano has 8.2). Every run also writes `<run>_seed<k>_coco_test.json`
in the official submission format, re-scored with pycocotools against `UW-prepared/coco_test.json`.

**Presets** (one job per Kaggle account; set only `PLAN`, `JOB`, `ACCOUNT_TAG`): dataset A, 50 epochs, patience 50,
`TIME_BUDGET_H` 4.5 as a safety stop only (`"cut": true` in the json if it ends a training).

| PLAN | job 1 | job 2 |
|---|---|---|
| `abl-1` | yolo26n A0 base, seed 0 | yolo26n A2 UW-Aug, seed 0 |
| `abl-2` | yolo26n A1 UW-Enh, seed 0 | yolo26n A3 UW-Aug + UW-Enh, seed 0 |
| `abl-3` | yolo26n noext (no Seaclear images), seed 0 | yolo26n nocp (no copy-paste images), seed 0 |
| `bench` | yolo11n A0, seed 0 | yolo12n A0, seed 0 |
| `seeds-base` | yolo26n A0, seed 1 | yolo26n A0, seed 2 |
| `seeds-final` | yolo26n FINAL_CFG, seed 1 | yolo26n FINAL_CFG, seed 2 |

`JOB = 1` or `2` runs that job alone on GPU 0 (4 dataloader workers); `JOB = "both"` runs both at once, one
subprocess per GPU (2 workers each), or one after the other with a single GPU. `PLAN = "custom"` is the single run
configured in CONFIG (the behaviour of earlier versions of this notebook).

UW-Enh (`PREPROC = "uw"`, `common/underwater.py`): red-channel compensation, gray-world white balance, CLAHE on LAB L,
applied to every train/valid/test image before training AND prediction (and on the board). UW-Aug (`AUG = "uw"`,
`common/uw_aug.py`, from teammate's notebook 04): physics-based underwater degradation (Jerlov water types) + blur /
low contrast on training images only; the notebook saves 6 augmented samples to `plots/` and counts every call.
`SUBSET = "noext"` trains without the external Seaclear images (`train_noext.txt`), `"nocp"` without the `cp_*`
copy-paste images; val/test are never changed.''',
    config_src='''# ================================ CONFIG (edit here) ================================
# Presets (one job per Kaggle account, see the table above / STATUS.md): change only PLAN, JOB and ACCOUNT_TAG.
PLAN            = "custom"    # "custom" (the single run below) | "abl-1" | "abl-2" | "abl-3" | "bench" | "seeds-base" | "seeds-final"
JOB             = "both"      # presets: 1 | 2 | "both" (both jobs at once, one per GPU; one after the other on 1 GPU)
ACCOUNT_TAG     = "account-1" # which Kaggle account ran this (stored in the results json, part of a preset's zip name)
FINAL_CFG       = "A2"        # PLAN="seeds-final" only: the winner of A1/A2/A3 on VAL (aggregate.py prints it); "A0" if none wins
DATA_ROOT       = "/kaggle/input/uw-prepared/UW-prepared"  # folder with data.yaml (copy the path from Input; auto-detected under /kaggle/input if wrong)
SMOKE           = False       # True: 50 train / 20 val / 20 test images, 1 epoch, short latency run
DEVICE          = 0           # 0 = one GPU, "0,1" = both T4s (DDP; PLAN="custom" without UW-Aug only), "cpu"
# ---- PLAN="custom" only (presets set these themselves: dataset A, 50 epochs, patience 50, TIME_BUDGET_H 4.5)
MODEL           = "yolo11n"   # "yolo11n" | "yolo26n" | "yolo12n"  (same hyper-parameters for all)
DATASET_VERSION = "A"         # "A" = uw-prepared (the only version used now)
PREPROC         = "none"      # "none" | "uw" = UW-Enh: red compensation + gray-world + CLAHE on every train/val/test image
AUG             = "none"      # "none" | "uw" = UW-Aug: physics-based underwater degradation + blur / low contrast, train images only
SUBSET          = "all"       # "all" | "noext" (train without the Seaclear images) | "nocp" (train without the cp_* copy-paste images)
                              # ablation id: A0 base | A1 UW-Enh | A2 UW-Aug | A3 UW-Aug + UW-Enh | noext | nocp
SEEDS           = [0]         # [0] for the benchmark, [0, 1, 2] for the final model
EPOCHS          = 100
PATIENCE        = 20
BATCH           = 32          # halved automatically on CUDA OOM (presets too)
TIME_BUDGET_H   = 5.0         # whole notebook budget (h): training stops early so results are back in time
''',
    pkgs=PINS["ultralytics"], runner="ultralytics_runner", need=("yolo",),
    cfg_items='model=E("BENCH_MODEL", MODEL), epochs=EPOCHS, patience=PATIENCE, batch=int(E("BENCH_BATCH", BATCH))',
    run_base='E("BENCH_MODEL", MODEL)',
    zip_name="(see the footer)",
    common=COMMON + ["uw_aug.py", "submission.py"],
    cells={"env": ULTRA_ENV_CELL, "import": ULTRA_IMPORT_CELL, "data": ULTRA_DATA_CELL, "run": ULTRA_RUN_CELL,
           "zip": ULTRA_ZIP_CELL, "footer": ULTRA_FOOTER_MD},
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
