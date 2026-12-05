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
    results.py           results/<model>_seed<k>.json + result zip
  src/runners/           one file per family (train -> predict -> evaluate -> profile -> ONNX)
  build_notebooks.py     -> notebooks/nb_ultralytics.ipynb, nb_rfdetr_nano.ipynb (+ nb_deim_dfine_n.ipynb)
  run_local_smoke.py     executes the notebooks locally in SMOKE mode (BENCH_* environment variables)
  aggregate.py           all results (+ Jetson files) -> table (md/csv), charts, embedded-model pick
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

1. The teammate's cleaned dataset is a Kaggle **Dataset** (version A = balanced, B = balanced + underwater
   augmentation). Its owner opens it -> **Settings -> Sharing -> Add collaborators** and adds each Kaggle username
   (Viewer is enough). Or make it public.
2. In each notebook: **Add Input** (right panel) -> search the dataset -> **Add**. It appears under
   `/kaggle/input/<dataset-slug>/`. Copy that path into `DATA_ROOT`. If the path is wrong, the notebook searches
   `/kaggle/input` for `data.yaml` / `_annotations.coco.json` and prints what it picked.
3. Set `DATASET_VERSION = "A"` for the benchmark. It is stored in every results json.
   Both layouts are accepted: YOLO (`train|valid|test/images+labels`, `data.yaml`) and Roboflow COCO
   (`train|valid|test/_annotations.coco.json`). Missing formats are converted into `/kaggle/working`.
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
   `<model>_results.zip` (`yolo11n_results.zip`, `rfdetr_nano_results.zip`, ...). It holds the results json,
   ONNX, best weights, plots, `params.yaml` and `dataset_report.json`.
6. Put every zip (mine and the teammates') in `underwater/benchmark/results/` and run
   `python underwater/benchmark/aggregate.py`. Output: `results/summary/benchmark_table.md|csv`,
   `map_vs_latency.png` (Pareto front), `map_vs_params.png`. With Jetson files: `map_vs_nano_latency.png` and
   `embedded_pick.json`.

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
| Metrics | test mAP50-95 (main), mAP50, recall = AR@100, per-class AP; val metrics kept for model selection |
| Speed | bare forward pass, batch 1, FP16, 30 warm-up + 200 timed runs, p50/p95 and FPS on the same Kaggle GPU type; board numbers from the Jetson Nano (TensorRT FP16, end-to-end) |
| Export | ONNX opset 12, 1x3x640x640, YOLO with classic head + NMS after inference (`nms=None`); RF-DETR opset 17 (GridSample) |

Teammates training other models elsewhere can score them with the same evaluator: predictions as a COCO json
(`file_name`, `category_name`, `bbox` [x,y,w,h] px, `score`), then
`python src/common/coco_eval.py <split>/_annotations.coco.json preds.json --out metrics.json`.

## Local smoke test (laptop, code only)

```bash
.venv/Scripts/python underwater/benchmark/build_notebooks.py
.venv/Scripts/python underwater/benchmark/run_local_smoke.py --device 0 --batch 4      # default data: underwater/data/standin
.venv/Scripts/python underwater/benchmark/aggregate.py underwater/data/smoke --include-smoke --out underwater/data/smoke/summary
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
