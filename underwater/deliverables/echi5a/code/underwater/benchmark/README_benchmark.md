# SmallTrash-Net: multi-architecture benchmark

Standardized comparison of nano-size detectors from several families on the challenge data ("detect underwater"):
**YOLO11n, YOLO26n, YOLOv12n** (Ultralytics), **RF-DETR Nano** (Roboflow, DINOv2 backbone, DETR-style),
and optionally **D-FINE-N trained with DEIM**. Every model gets the same data and splits, input 640x640, seeds
and evaluator. Each model trains in its own Kaggle notebook, on a different account, in parallel.

```
benchmark/
  src/common/            single source of truth, embedded into every notebook
    dataset.py           find dataset, YOLO<->COCO, class list, sanity checks (class order, counts, MD5 overlap)
    coco_eval.py         THE evaluator (pycocotools): mAP50-95, mAP50, AR@100, per-class AP; classes by name
    profile.py           params, GFLOPs, size, GPU latency FP16 bs1 640 (30 warm-up + 200 runs), peak VRAM
    results.py           results/<run>_seed<k>.json + result zip; ablation ids (A0-A3, noext, nocp), run names
    underwater.py        UW-Enh colour correction (pre-processing ablation; also used on the Jetson)
    uw_aug.py            UW-Aug training augmentation (from teammate's notebook 04)
    submission.py        official-format test predictions + pycocotools check (logic from teammate's notebook 04)
  src/runners/           one file per family (train -> predict -> evaluate -> profile -> ONNX)
  build_notebooks.py     -> notebooks/nb_ultralytics.ipynb, nb_rfdetr_nano.ipynb (+ nb_deim_dfine_n.ipynb)
  run_local_smoke.py     executes the notebooks locally in SMOKE mode (BENCH_* environment variables)
  aggregate.py           all results (+ Jetson files) -> table (md/csv), charts, embedded-model pick, ablation table,
                         FINAL_CFG recommendation (val) and Welch t-test FINAL vs base
  make_submission.py     --team <name>: <team>_predictions.json from the best finished run on val
  robustness.py          A0 / A1 / A2 on degraded val / test images -> results/summary/robustness.md
  eval_extra.py          score runs on an extra labelled set (Seaclear-unseen-40) -> results/summary/<name>.md
  requirements_benchmark.txt
../jetson/               Jetson Nano measurement (SETUP_JETSON.md, build_engines.sh, bench_jetson.py, ...)
```
Edit code only in `src/`, then run `python build_notebooks.py`. Never edit the generated notebooks by hand.

## Which notebook on which account

| Notebook | CONFIG to set | Account | Accelerator | Expected time (real run) |
|---|---|---|---|---|
| `nb_rfdetr_nano.ipynb` | `DATA_ROOT`, `ACCOUNT_TAG` | account 2 (**start first, longest**) | GPU T4 x2 (uses 1 GPU) | see below |
| `nb_ultralytics.ipynb` `MODEL="yolo11n"` | `DATA_ROOT`, `ACCOUNT_TAG` | account 1 (me) | GPU T4 x2 (uses 1 GPU) | see below |
| `nb_ultralytics.ipynb` `MODEL="yolo26n"` | same notebook | teammate | GPU T4 x2 | as yolo11n |
| `nb_ultralytics.ipynb` `MODEL="yolo12n"` | same notebook | teammate | GPU T4 x2 | a bit more than yolo11n (attention) |
| `nb_deim_dfine_n.ipynb` (optional) | `DATA_ROOT`, `ACCOUNT_TAG` | account 3 | GPU T4 x2 | 2-6 h |

Each notebook has a `TIME_BUDGET_H = 5.0` guard (default): the whole notebook, pip install included, is
planned to end within 5 h. Training stops cleanly after the epoch that crosses the budget, leaving 0.4 h per
seed for evaluation, profiling and ONNX. Started by about 22:00, results are back by about 03:00, before the
Jetson measurement at 9:00. The first epoch prints `[train] epoch 1 took X min -> N epochs ~ Y h`: if Y is far
above 5 h, the run will stop on the budget rather than on early stopping, and the json says so through
`epochs_trained` < `epochs`. Use **T4 x2** rather than P100: some recent PyTorch builds dropped the P100 (sm_60).
If a P100 run fails with `no kernel image is available`, switch to T4.

## Share the dataset with every account

1. The teammate's cleaned dataset is the Kaggle **Dataset** `uw-prepared` (version A; the underwater augmentation
   is now done at training time by UW-Aug, so no dataset B is needed). Its owner opens it -> **Settings -> Sharing -> Add collaborators** and
   adds each Kaggle username (Viewer is enough). Or make it public.
2. In each notebook: **Add Input** (right panel) -> search `uw-prepared` -> **Add**. Attach only the dataset of
   that run. The dataset root is the folder **`UW-prepared`** (it holds `data.yaml`), one level inside the
   dataset: `DATA_ROOT = "/kaggle/input/uw-prepared/UW-prepared"` (the default), or
   `/kaggle/input/datasets/<owner>/uw-prepared/UW-prepared` if Kaggle mounts it there. Copy the exact path from
   the Input panel. If the path is wrong, the notebook searches under `DATA_ROOT`, then `/kaggle/input`, for
   `data.yaml` / `_annotations.coco.json`, and prints what it picked.
3. Set `DATASET_VERSION = "A"` for the benchmark. It is stored in every results json.
   Both layouts are accepted: YOLO (`train|val|test/images+labels`, `data.yaml`) and Roboflow COCO
   (`train|valid|test/_annotations.coco.json`). Missing formats are converted into `/tmp/bench/data_work`.
   The input dataset is never modified.

## Launch (runs in the background)

1. kaggle.com -> **Create -> New Notebook -> File -> Import Notebook** -> upload the `.ipynb`.
2. Right panel: **Accelerator: GPU T4 x2**, **Internet: On** (the account needs phone verification). Add the dataset input.
3. Edit only the CONFIG cell (first code cell). **Real-data check first**: `SMOKE = True` -> **Run All**
   (interactive session, about 5-10 min including pip). It runs the whole pipeline on 50 train / 20 val / 20 test
   images of the real dataset for 1 epoch and prints `dataset_report` (counts, class order, MD5 overlap between
   splits) and `errors: []` at the end. This is the only check on the real data: it is never downloaded to the
   laptop. Then set `SMOKE = False`.
4. **Save Version -> Save & Run All (Commit) -> Save**. The run continues with the browser closed. Its progress
   is under **View Versions**.
5. When it is done: open the version -> **Output** -> download the single file
   `<model>_results.zip` (`yolo11n_results.zip`, `rfdetr_nano_results.zip`, ...; for a nb_ultralytics preset
   `<PLAN>-job<JOB>_<ACCOUNT_TAG>_results.zip`). It holds the results json, ONNX, best weights, plots,
   `params.yaml`, `dataset_report.json` and, for nb_ultralytics, the `<run>_seed<k>_coco_test.json` submission file.
6. Put every zip (mine and the teammates') in `underwater/benchmark/results/` and run
   `python underwater/benchmark/aggregate.py`. Output: `results/summary/benchmark_table.md|csv`,
   `map_vs_latency.png` (Pareto front), `map_vs_params.png`. With Jetson files: `map_vs_nano_latency.png` and
   `embedded_pick.json`. With ablation runs: `ablation_table.md|csv`.

## Standardized conditions

| | Value |
|---|---|
| Data | the same Kaggle Dataset version (A) for every model; train already balanced; valid/test never modified |
| Splits | the dataset's own train / valid / test; `dataset_report.json` logs counts, class order and MD5 overlap between splits |
| Input size | 640x640 for every model (RF-DETR Nano: 640 is a multiple of its 32-px block, patch 16 x 2 windows) |
| Seeds | `SEEDS=[0]` for the benchmark; `[0, 1, 2]` for the final model (aggregate reports mean ± std) |
| Training | each family's recommended recipe, same epoch cap (100) and early stopping; YOLO models share one `params.yaml` |
| Predictions | conf/threshold 0.001, at most 300 boxes per image |
| Evaluator | `src/common/coco_eval.py` (pycocotools), the same file for everyone; classes matched by name, images by file name |
| Metrics | test mAP50-95 (main), mAP50, recall = AR@100, per-class AP; val metrics kept for model selection; test_unseen mAP when the dataset has that split (in uw-prepared: 242 of the 532 test images; by its name, the ones unlike the training scenes; confirm with whoever prepared it) |
| Speed | bare forward pass, batch 1, FP16, 30 warm-up + 200 timed runs, p50/p95 and FPS on the same Kaggle GPU type; board numbers from the Jetson Nano (TensorRT FP16, end-to-end) |
| Export | ONNX opset 12, 1x3x640x640, YOLO with classic head + NMS after inference (`nms=None`); RF-DETR opset 17 (GridSample) |

## Ablation as short jobs (nb_ultralytics PLAN presets)

The ablation runs as short jobs, **one job per Kaggle account**: in `nb_ultralytics.ipynb` set only `PLAN`, `JOB`
(1, 2 or `"both"`) and `ACCOUNT_TAG`. Every preset job uses dataset A, 50 epochs, patience 50, and
`TIME_BUDGET_H = 4.5` as a safety stop only (`"cut": true` in the json if it ends a training). `JOB = 1` or `2` runs
one job on GPU 0 with 4 dataloader workers; `JOB = "both"` runs both, one subprocess per GPU with
`CUDA_VISIBLE_DEVICES` and 2 workers each (one after the other with a single GPU), relaunching a job that dies of
CUDA OOM with half the batch (runner from teammate's notebook 04). The zip is `<PLAN>-job<JOB>_<ACCOUNT_TAG>_results.zip`.
`PLAN = "custom"` is the single run of earlier versions (same results: yolo26n smoke on the real data still gives
val 0.01097 / test 0.02561).

| PLAN | job 1 | job 2 |
|---|---|---|
| `abl-1` | yolo26n A0 base, seed 0 | yolo26n A2 UW-Aug, seed 0 |
| `abl-2` | yolo26n A1 UW-Enh, seed 0 | yolo26n A3 UW-Aug + UW-Enh, seed 0 |
| `abl-3` | yolo26n noext, seed 0 | yolo26n nocp, seed 0 |
| `bench` | yolo11n A0, seed 0 | yolo12n A0, seed 0 |
| `seeds-base` | yolo26n A0, seed 1 | yolo26n A0, seed 2 |
| `seeds-final` | yolo26n `FINAL_CFG`, seed 1 | yolo26n `FINAL_CFG`, seed 2 |

| Ablation id | What changes vs A0 | CONFIG (PLAN custom) | Run name (yolo26n) |
|---|---|---|---|
| A0 | nothing (benchmark config) | `PREPROC "none"`, `AUG "none"`, `SUBSET "all"` | `yolo26n` |
| A1 | UW-Enh on every train/val/test image (and on the board) | `PREPROC "uw"` | `yolo26n_A1` |
| A2 | UW-Aug on training images | `AUG "uw"` | `yolo26n_A2` |
| A3 | UW-Aug + UW-Enh | `PREPROC "uw"`, `AUG "uw"` | `yolo26n_A3` |
| noext | train without the external Seaclear images (files listed in `train_noext.txt`) | `SUBSET "noext"` | `yolo26n_noext` |
| nocp | train without the copy-paste images (`cp_*` files) | `SUBSET "nocp"` | `yolo26n_nocp` |

A0 and A1 keep the meaning and run names they had before (results jsons without the `aug` / `subset` fields count
as `"none"` / `"all"`). Val and test are never changed.

**UW-Enh** (`src/common/underwater.py`): red-channel compensation, gray-world white balance, CLAHE on the L channel
of LAB; OpenCV/NumPy, about 4-7 ms per 640x640 image on a laptop CPU. Corrected copies are cached in
`/tmp/bench/data_work/data_uw/` with the same file names and sizes; training, prediction and the native val use
them, the COCO ground truth is unchanged. Three before/after examples go to `plots/uw_example_*.jpg`.

**UW-Aug** (`src/common/uw_aug.py`, from teammate's notebook 04): `degrade()`, `random_degrade_params()` and the
Jerlov water-type table are notebook 04's `uw_lib` code: image formation model I = J·t + B·(1 − t),
t = exp(−β·d), β from the Jerlov per-metre transmission (types I to 9C), range 0.5-6 m growing towards the top
of the frame, blue-green veil, marine snow; applied with p = 0.5. Its other transforms (motion blur p 0.15,
Gaussian blur p 0.10, low contrast p 0.30, gray p 0.01) and `hsv_h = 0.03` are kept with the same parameters,
re-implemented with OpenCV: Ultralytics 8.4.227 does accept `augmentations=` in `train()`, but only as
albumentations objects, and its Albumentations step silently does nothing when the package is missing. UW-Aug is
inserted into the training dataset right before RandomHSV (it survives `close_mosaic`), on training images only.
Every call is counted (json `uw_aug.stats`: calls, how often each transform fired, CPU ms per image), the run
records an error if it never ran, and six augmented training samples (input | output, boxes drawn) go to
`plots/seed<k>_uw_aug_sample_*.jpg` plus `seed<k>_uw_aug_samples.jpg`. Cost: about 18 ms per degraded 640x640
image on one laptop CPU thread (~10 ms per image on average), in the dataloader workers, at training time only:
nothing on the board.

**Data ablations** (from teammate's notebook 04): `SUBSET = "noext"` keeps only the train images listed in
`UW-prepared/train_noext.txt` (= without Seaclear); `"nocp"` drops the train images whose name starts with `cp_`.
The notebook writes an image-list file (nothing is copied) and stops with an error if the list or the `cp_` files
are missing.

**Choosing the final recipe** (rules from teammate's notebook 04): choose on VAL, the test split is only reported.
`aggregate.py` prints `recommended FINAL_CFG` = best of A1 / A2 / A3 on val mAP50-95 (seed 0), where UW-Enh
(A1, A3) must win by >= 1 point because it costs CPU time on the Nano; it says so when none beats A0.
`ablation_table.md|csv` has one row per noext, nocp, A0, A1, A2, A3 (mean ± std over seeds), Δ vs A0 in points
for val / test mAP50-95, mAP50, recall and test_unseen mAP50-95, a `DROP` flag beyond 1 point, and the classes
whose AP50-95 moves by more than 1 point (`ablation_per_class.csv` has all). Once FINAL and A0 both have >= 2 seeds
(`seeds-base`, `seeds-final`), `final_vs_base.md|json` gives the gain and a Welch t-test (`scipy.stats.ttest_ind`,
`equal_var=False`). The GPU charts compare architectures on A0 only. On the Jetson, `bench_jetson.py` applies UW-Enh
inside the end-to-end time for `*_A1` / `*_A3` engines (`--preproc auto`).

## Official submission file

Every nb_ultralytics run writes `<run>_seed<k>_coco_test.json` in the official format (logic from teammate's
notebook 04, `src/common/submission.py`): boxes rescaled from the 640-px prepared images to the original size given
by `UW-prepared/coco_test.json`, `image_id` looked up by file name, `category_id` by class NAME, conf 0.001,
max_det 300. The file is re-scored with pycocotools against `coco_test.json` and stored next to our evaluator's test
mAP (`coco_submission` in the json; flagged when they differ by more than 1 point). On the real-data smoke both
give 0.02561. Then:

```bash
.venv/Scripts/python underwater/benchmark/make_submission.py --team <name>     # reads benchmark/results/
```
picks the finished run with the best val mAP50-95, takes its `coco_test` file (or, for runs of the older notebook,
re-predicts the test images from its best weights with the same pre-processing), writes
`results/submission/<name>_predictions.json` and prints its pycocotools score on all test images, with a
consistency check against our evaluator.

Teammates training other models elsewhere can score them with the same evaluator: predictions as a COCO json
(`file_name`, `category_name`, `bbox` [x,y,w,h] px, `score`), then
`python src/common/coco_eval.py <split>/_annotations.coco.json preds.json --out metrics.json`.

## Local smoke test (laptop, code only)

```bash
.venv/Scripts/python underwater/benchmark/build_notebooks.py
.venv/Scripts/python underwater/benchmark/run_local_smoke.py --device 0 --batch 4      # default data: underwater/data/standin
.venv/Scripts/python underwater/benchmark/aggregate.py underwater/data/smoke --include-smoke --out underwater/data/smoke/summary
```
Test matrix of the nb_ultralytics presets (every PLAN x `JOB` 1 / 2 / "both", each zip checked; 31/31 OK on
2026-12-05):
```bash
.venv/Scripts/python underwater/benchmark/tests/make_standin_abl.py     # stand-in + train_noext.txt, cp_* files, coco_test.json
bash underwater/benchmark/tests/run_matrix.sh underwater/data/standin_abl standin abl-1:1 abl-1:2 abl-1:both  # ... any PLAN:JOB
```
The laptop only checks the code, on a 90-image stand-in dataset (50 train / 20 val / 20 test, 1 epoch,
`workers=0` for the Windows paging-file limit, no pip). The real dataset is checked on Kaggle with `SMOKE = True`
(step 3 above). Executed notebooks and results go to `underwater/data/smoke/` (git-ignored).

## Run-time estimates

The stand-in smoke runs (laptop RTX 3050 4 GB, 1 epoch on 50 images) only prove the pipeline. They say nothing
about the real-data epoch time. The real figure is the first-epoch line of each Kaggle run
(`[train] epoch 1 took X min -> N epochs ~ Y h`). Expect RF-DETR Nano (30 M parameters, 97 GFLOPs at 640) to be
by far the slowest per epoch and the most likely to stop on the 5 h budget; the YOLO nano models (2.4-2.6 M
parameters, 5-7 GFLOPs) are more likely to stop on early stopping. This is why RF-DETR is started first.

## Paragraph for the report

> **Standardized multi-architecture comparison.** To choose the detector on evidence, we compared N model families
> under identical conditions: YOLO11n, YOLO26n and YOLOv12n (CNN / attention-augmented one-stage detectors),
> RF-DETR Nano (a real-time DETR with a DINOv2 backbone, NMS-free) [and D-FINE-N trained with DEIM]. Every model was
> trained on the same balanced dataset (version A) with the same train/validation/test splits, at the same input
> resolution (640x640) and seed. Each used its family's recommended training recipe with the same epoch cap and
> early stopping. All models were scored by one shared evaluator (pycocotools COCO metrics, classes matched by
> name, so no id offset between tools can bias the result) on the held-out test split: mAP50-95, mAP50 and
> recall (AR@100). Speed was measured with one protocol for all (batch 1, FP16, 30 warm-up + 200 timed runs, median
> and 95th-percentile latency) on the same GPU type, together with parameters, GFLOPs and model size. The embedded
> candidates were then benchmarked on the Jetson Nano (TensorRT FP16, end-to-end latency including pre-processing
> and NMS, power from a USB wattmeter cross-checked with the on-board INA3221 sensor). The final model is the most
> accurate one that meets the real-time target (>= 30 FPS, p95 < 40 ms). Table X and Figure Y (accuracy vs latency,
> Pareto front) summarize the results.
