# Underwater benchmark: status (2026-12-05, evening)

Timeline: Kaggle runs start by about **22:00** (5 h budget each) → results back by about **03:00** → Jetson
Nano measurement **tomorrow 9:00** → deadline 2026-12-06 12:00.

## Real dataset (Kaggle `uw-prepared`, checked locally in `underwater/data/raw/`)

- **Dataset root**: the folder `UW-prepared` (holds `data.yaml`), one level inside the Kaggle dataset.
  On Kaggle: `DATA_ROOT = "/kaggle/input/uw-prepared/UW-prepared"`, or
  `/kaggle/input/datasets/<owner>/uw-prepared/UW-prepared` if Kaggle mounts it with the owner in the path
  (`prepared.json` shows the team's raw dataset mounted as `/kaggle/input/datasets/<owner>/uw-raw/UW-raw`).
  Copy the exact path from the Input panel. If `DATA_ROOT` stops one level too high, the notebook still finds
  `UW-prepared` under it.
- **Format**: YOLO, box labels (5 values per line; `prepared.json` says `segment`, but there are no polygons).
  All images are 640x360. The splits are `train`, `val`, `test` and `test_unseen`.
- **Classes (12, in this order)**: animal_etc, animal_fish, animal_shells, animal_sponge, animal_urchin,
  bag_plastic, bottle_glass, bottle_plastic, can_metal, net_plastic, rope_fiber, tire_rubber.

| Split | Images | Boxes | Empty labels | Missing labels | Bad boxes |
|---|---|---|---|---|---|
| train | 11 806 | 38 958 | 920 (negatives, 8 %) | 0 | 0 |
| val | 1 057 | 3 388 | 173 (16 %) | 0 | 0 |
| test | 532 | 1 398 | 101 (19 %) | 0 | 0 |
| test_unseen | 242 | 947 | 43 | 0 | 0 |

| Class | train | val | test | test_unseen |
|---|---|---|---|---|
| animal_etc | 4 601 | 487 | 253 | 171 |
| animal_fish | 2 583 | 89 | **14** | **14** |
| animal_shells | 2 443 | 127 | 67 | 51 |
| animal_sponge | 2 525 | 174 | 55 | 39 |
| animal_urchin | 8 275 | 1 107 | 354 | 303 |
| bag_plastic | 2 135 | 154 | 53 | **10** |
| bottle_glass | 3 259 | 296 | 137 | 101 |
| bottle_plastic | 2 664 | 163 | 64 | 47 |
| can_metal | 2 540 | 152 | 69 | 40 |
| net_plastic | 1 868 | 139 | 59 | 44 |
| rope_fiber | 3 072 | 308 | 112 | 99 |
| tire_rubber | 2 993 | 192 | 161 | 28 |

- **Duplicates between splits (MD5)**: 0 for train-val, train-test and val-test. All 242 `test_unseen` images
  are byte-identical to `test` images: `test_unseen` is a subset of test (by its name, the test images unlike the training scenes; to confirm with whoever prepared it), not a leak. Inside train there are
  217 exact duplicate files (balancing copies), which is harmless.
- **Balance**: train is reasonably balanced after Seaclear + copy-paste (`balance.csv`). It ranges from
  1 868 (net_plastic) to 8 275 (animal_urchin), 4.4x, and urchin is still 21 % of the boxes. val and test keep
  the natural distribution (12x and 25x). **animal_fish has only 14 test boxes** (and bag_plastic 10 in
  test_unseen), so their per-class AP is very noisy. Say so in the report and rely on the overall mAP.
- `test_unseen` is now scored by every runner (`test_unseen` block in the json, "Unseen mAP50-95" column in
  the tables). It is never used for training or model selection.

## Done and tested

| Piece | Tested how | Result |
|---|---|---|
| `benchmark/src/common/` (dataset, coco_eval, profile, results) | unit checks + every smoke run | evaluator gives 1.0 on GT-as-predictions, also with shifted category ids (matched by name) |
| `nb_ultralytics.ipynb`, yolo26n, A0 | local smoke, 90-image stand-in, 1 epoch | errors [], ONNX opset 12 classic head, 2.39 M params, 5.4 GFLOPs |
| `nb_ultralytics.ipynb`, yolo11n, A0 | local smoke (first time; after the ablation changes) | errors [], run `yolo11n` (A0), ONNX + best.pt + json in the zip |
| `nb_ultralytics.ipynb`, yolo26n, **PREPROC="uw" (A1)** | local smoke (after the ablation changes) | errors [], run named `yolo26n_A1`; training, prediction and native val on the corrected copies; `correct()` 4.0 ms p50 per 640x640 image; 3 before/after images in `plots/` |
| **Real data** `nb_ultralytics.ipynb`, yolo26n, A0 | local smoke on `data/raw/UW-prepared` (SMOKE subset 50/20/20/20, GPU, batch 4, workers 0) | errors [], 1.1 min; val / test / test_unseen all scored; ONNX output [1, 16, 8400] (4 + 12 classes); Ultralytics val cross-check 0.028 vs common evaluator 0.026 |
| **Real data** `nb_ultralytics.ipynb`, yolo26n, uw (A1) | same, `PREPROC="uw"` | errors []; `correct()` **2.1 ms** p50 per 640x360 image on the laptop CPU; real before/after figures saved to `benchmark/figures/uw_preproc_example_{1,2,3}.jpg` |
| `nb_rfdetr_nano.ipynb` | local smoke on the stand-in (after the ablation changes) | errors [], 30.6 M params, 97 GFLOPs, ONNX opset 17 (12 falls back) |
| **Real data** `nb_rfdetr_nano.ipynb` | local smoke on `data/raw` | COCO conversion (incl. test_unseen), 12 classes, 1 training epoch + validation OK (val mAP50-95 0.046, best EMA checkpoint written). It then died writing Lightning's 440 MB `last.ckpt`: laptop out of commit memory (`MemoryError`), and on the retry out of disk (paging file grew, `No space left on device`). Not retried a third time to keep C: above 4 GB. **Kaggle (30 GB RAM) `SMOKE = True` on account-2 is the real check: do it first.** |
| `nb_deim_dfine_n.ipynb` (optional) | local smoke (before the ablation changes; no more time spent on DEIM) | errors [], 3.73 M params, ONNX opset 16 (legacy exporter on Windows) |
| `src/common/underwater.py` | float reference, thread test, timing | steps 1+2 within 1 grey level of a float implementation; identical results in 8 threads; **4.4 ms** per 640x640 image on the laptop CPU (one image at a time) |
| `aggregate.py` | smoke results + synthetic A0-A3 results and board files | benchmark table, Pareto charts (A0 only), embedded pick (reports the run name, e.g. `yolo26n_A2`), `ablation_table.md` with Δ vs A0, the >1 pt DROP flag, and the classes that dropped |
| `jetson/bench_jetson.py` | Python 3.8 syntax check + laptop run on `.pt` files (no TensorRT here) | `--preproc auto` picks uw for `*_A1` weights; uw timed inside end-to-end (+6.7 ms p50 on the laptop); `bench_jetson_<engine>_uw.json` written |
| `TIME_BUDGET_H = 5.0` | default in all three notebooks | the first epoch prints the projected total time |

Not testable here: TensorRT engines, `build_engines.sh`, `run_all.sh` and `quant_eval_jetson.py` (they need the Nano
tomorrow).

Fixed while checking the real data:
- `prepare()` reused cached conversions (smoke subset, COCO ground truth) without checking where they came from.
  SMOKE=True followed by SMOKE=False in one Kaggle session would have scored against the 20-image smoke GT.
  Caches now live in `data_work/smoke` or `data_work/full` and are rebuilt when the source changes.
- The `test_unseen` split was silently ignored. It is now scored.
- `bench_jetson.py --preproc uw` put `benchmark/src/common` on `sys.path`, where our `profile.py` shadowed
  Python's `profile` module (torch import failed). It now loads `underwater.py` by file path.

## What is left (in order)

1. **Share `uw-prepared` (dataset A)** with every account (Settings → Sharing → collaborators, or public).
   Dataset B comes later. The notebooks default to `DATA_ROOT = "/kaggle/input/uw-prepared/UW-prepared"`.
2. **Real-data check on Kaggle**, on each account: import the notebook, add the dataset (only the one for that run,
   so auto-detection cannot pick the wrong one), set the CONFIG below with `SMOKE = True`, then **Run All**
   (interactive, 5-10 min). Check that it prints the 12 classes in the order above, the split counts above,
   `shared_*` = 0, `test_unseen: 242 ... also in test`, and `errors: []` at the end. This repeats on Kaggle what
   was checked locally (pip versions, GPU, mount path).
3. **Real runs**: set `SMOKE = False`, then **Save Version → Save & Run All (Commit)**. Start `nb_rfdetr_nano` first.
4. **About 03:00**: download every `<run>_results.zip` into `underwater/benchmark/results/` and run
   `python underwater/benchmark/aggregate.py`. Read `benchmark_table.md`, `ablation_table.md` and the PNGs.
5. **Jetson, 9:00** (`jetson/SETUP_JETSON.md`):
   1. Copy `jetson/*.py`, `jetson/*.sh`, `benchmark/src/common/underwater.py` and the `*_best.pt` files.
   2. Run `build_engines.sh`, then `FINAL=<pick>_seed0_best bash run_all.sh`.
   3. Copy `out/*.json` to `benchmark/results/board/` and re-run `aggregate.py`. The embedded pick needs these files.
6. **Report**: the tables and charts from `results/summary/`. Use `benchmark/figures/uw_preproc_example_{1,2,3}.jpg`
   for the uw figure (real test images: before | after).

## Exact Kaggle CONFIG for every run

The values are the same for every run unless the row says otherwise:
- `SEEDS = [0]`
- `TIME_BUDGET_H = 5.0`
- `DEVICE = 0`
- Accelerator **GPU T4 x2**, Internet **On**
- Check run: `SMOKE = True`. Real run: `SMOKE = False`.

`DATA_ROOT` for data A is `"/kaggle/input/uw-prepared/UW-prepared"` (or `/kaggle/input/datasets/<owner>/uw-prepared/UW-prepared`,
as shown under **Input**). For data B, use the folder of dataset B that holds `data.yaml` (`<B-root>` below).

| # | Notebook | Account (`ACCOUNT_TAG`) | CONFIG (besides the common values) | Result zip |
|---|---|---|---|---|
| 1 | `nb_rfdetr_nano.ipynb` (**start first, longest**) | `"account-2"` | `DATA_ROOT = "/kaggle/input/uw-prepared/UW-prepared"`, `DATASET_VERSION = "A"`, `EPOCHS = 100`, `PATIENCE = 10`, `BATCH_SIZE = 8` | `rfdetr_nano_results.zip` |
| 2 | `nb_ultralytics.ipynb` | `"account-1"` | `MODEL = "yolo11n"`, `DATA_ROOT` = data A, `DATASET_VERSION = "A"`, `PREPROC = "none"`, `EPOCHS = 100`, `PATIENCE = 20`, `BATCH = 32` | `yolo11n_results.zip` |
| 3 | `nb_ultralytics.ipynb` | teammate (`"teammate-1"`) | as #2 with `MODEL = "yolo26n"` | `yolo26n_results.zip` (A0) |
| 4 | `nb_ultralytics.ipynb` | teammate (`"teammate-2"`) | as #2 with `MODEL = "yolo12n"` | `yolo12n_results.zip` |
| 5 | `nb_ultralytics.ipynb` (ablation A1) | any free account (`"account-4"`) | as #2 with `MODEL = "yolo26n"`, `PREPROC = "uw"` | `yolo26n_A1_results.zip` |
| 6 | `nb_ultralytics.ipynb` (ablation A2, when B exists) | free account (`"account-5"`) | as #2 with `MODEL = "yolo26n"`, `DATA_ROOT = "<B-root>"`, `DATASET_VERSION = "B"`, `PREPROC = "none"` | `yolo26n_A2_results.zip` |
| 7 | `nb_ultralytics.ipynb` (ablation A3, when B exists) | free account (`"account-6"`) | as #6 with `PREPROC = "uw"` | `yolo26n_A3_results.zip` |
| 8 | `nb_deim_dfine_n.ipynb` (optional) | `"account-3"` | `DATA_ROOT` = data A, `DATASET_VERSION = "A"`, `EPOCHS = 100`, `BATCH = 32` | `dfine_n_deim_results.zip` |

**Priority if accounts or GPU quota run short:**
1. #1, #2, #3 (the benchmark core).
2. #5 (A1: the uw effect on the same data).
3. #4.
4. #6 and #7 (they need dataset B).
5. #8 (optional).

The ablation is on yolo26n because its A0 run (#3) already exists. To run it on another model, change `MODEL`
in #5-#7 (the A0 run of that model is the reference).

## Known limits and risks

- **RF-DETR Nano and D-FINE-N are compared on the Kaggle GPU only**: their attention/GridSample ops are not
  supported by TensorRT 8.2 on the Nano. The Nano comparison is between the YOLO models.
- **uw cost on the Nano is unknown until tomorrow**: 2.1 ms per real 640x360 frame on the laptop CPU (4.4 ms at
  640x640), several times more on the A57.
  It runs inside the end-to-end time, so an A1/A3 model can lose the p95 < 40 ms target even if it gains mAP.
  The json field `uw_correction` gives the exact cost. The ablation still holds as an accuracy result.
- `quant_eval_jetson.py` (FP32 vs FP16) has no uw option. For an A1/A3 final model, it scores raw val images.
  The FP32-FP16 difference is still a fair check, but the absolute mAP is not.
- The uw copies are re-encoded as JPEG (quality 95). That is a small extra compression that A0 does not get.
- `SEEDS = [0]`: no ± in the benchmark table. Use `[0, 1, 2]` for the final model if there is time; the
  aggregate then reports mean ± std.
- The jury's intermediate FPS and latency steps in `aggregate.py` (`JURY`) are placeholders. Only "FPS >= 30
  and p95 < 40 ms = full points" is official.
- Ultralytics 8.4.227 prints `WARNING 'half' is deprecated ... Use 'quantize'` at prediction. It is only a
  warning (FP16 prediction still works with the pinned version); left as is to keep the tested code.
- Smoke metrics (mAP around 0.01-0.05 after 1 epoch on 50 images) only prove the pipeline. They say nothing
  about the real accuracy.
