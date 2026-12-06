# echi5a team: SmallTrash-Net underwater (GREENATHON 1.0, ENSIT)

Detection of small underwater litter and marine fauna, 12 classes, on an embedded board (Jetson Nano B01).
This repository holds our standardized multi-architecture benchmark and ablation study, its Jetson measurements,
the official test-set submission, a second independent replication, and the teammate's YOLOv12n study.

## Folder map

| Folder | What it is |
|---|---|
| [`underwater/`](underwater/) | **Main pipeline.** [`benchmark/`](underwater/benchmark/README_benchmark.md): one evaluator (pycocotools), Kaggle notebooks per architecture, ablation presets (A0 base, A1 UW-Enh, A2 UW-Aug, A3 both, noext, nocp), `aggregate.py`, `make_submission.py`, `robustness.py`. [`jetson/`](underwater/jetson/SETUP_JETSON.md): TensorRT 8.2 FP16 engines and the end-to-end benchmark on the Nano. [`STATUS.md`](underwater/STATUS.md): run log. [`INVENTORY.md`](underwater/INVENTORY.md): every file and its git status |
| [`underwater/benchmark/results/summary/`](underwater/benchmark/results/summary/) | Result tables: `benchmark_table.md`, `ablation_table.md`, `jetson_speed.md`, `final_vs_base.md`, charts |
| [`underwater/benchmark/results/notebook04/`](underwater/benchmark/results/notebook04/README.md) | **Second replication**: the teammate's notebook 04 (same data, separate protocol: 25 epochs, Ultralytics evaluator). Configs, seeds and mean ± std |
| [`gooba/`](gooba/README.md) | Teammate's work: the YOLOv12n study ([`gooba/underwater/`](gooba/underwater/)), the experiment agent in Python and Rust (P6, [`gooba/agent/`](gooba/agent/README.md)), the mission platform (simulation bonus, [`gooba/mission_app/`](gooba/mission_app/README.md)) and the report builder ([`gooba/report/`](gooba/report/)) |

The earlier drone version is in the git history, commit e8de7b7.

## What is in the repo, what is not, and why

**In the repo** (every file is under 50 MB):

| What | Where |
|---|---|
| Final weights, `.pt` + `.onnx`: YOLO26n seeds 0, 1, 2; YOLO26n A1 and A2; YOLO11n | [`underwater/models/`](underwater/models/README.md) |
| Kaggle result zips (run json, weights, ONNX, submission file, plots), all under 50 MB | `underwater/benchmark/results/*_results.zip` |
| Deliverables package: models, code, results, `params_versions.json`, submission | `underwater/deliverables/echi5a/` and `echi5a_deliverables.zip` |
| Seaclear-unseen-40 extra test set (15 frames, CC BY 4.0). Unzip it into `underwater/data/seaclear_unseen/` for `eval_extra.py` | `underwater/benchmark/extra_test/Seaclear-unseen-40.zip` |
| Teammate's Nano runbook, check and run scripts, stand-in board bundle | `underwater/jetson/teammate/` |
| Exploration notebooks, only the `.ipynb` files | `underwater/what i test/` |

**Not in the repo:**

| What | Why |
|---|---|
| The dataset (about 8 GB) | Too large for git. It is the Kaggle dataset [`uw-prepared`](https://www.kaggle.com/datasets/mouradkadri/uw-prepared): put its `UW-prepared` folder in `underwater/data/raw/`. |
| TensorRT engines (`.engine`) | Tied to the board and to its TensorRT version. Build them on the Nano with `underwater/jetson/build_engines.sh`. |
| Any file over 50 MB, such as `notebook04_results1.zip` (615 MB) | GitHub size limits. Its summary is in `underwater/benchmark/results/notebook04/`. |
| `.venv`, caches, secrets (`.env`, `jetson.env`, keys), board IPs and passwords | Local or private. |

Every local file and its git status is listed in `underwater/INVENTORY.md`.

## Headline results

Data: the Kaggle dataset `uw-prepared` (11,806 train, 1,057 val and 532 test images, 640 px). It is "detect underwater"
with leakage removed, plus Seaclear images and copy-paste balancing in train only. The configuration is chosen on
**val**; test is only reported.

**Main pipeline** (`underwater/benchmark`: 50 epochs, pycocotools evaluator, test split):

| Model | Config | Seeds | val mAP50-95 | **test mAP50-95** | test mAP50 | test_unseen mAP50-95 |
|---|---|---|---|---|---|---|
| YOLO26n | A0 base | 0, 1, 2 | 0.621 ± 0.003 | **0.621 ± 0.002** | 0.876 ± 0.006 | 0.608 ± 0.002 |
| YOLO11n | A0 base | 0 | 0.629 | **0.615** | 0.870 | 0.605 |
| RF-DETR Nano (**from log**) | A0 base | 0 | 0.637 | **0.647** | 0.906 | 0.640 |
| YOLO26n | A1 + UW-Enh | 0 | 0.598 | 0.609 | 0.857 | 0.594 |
| YOLO26n | A2 + UW-Aug | 0 | 0.599 | 0.606 | 0.861 | 0.598 |
| YOLO26n | A3 + UW-Aug + UW-Enh | – | not run in the 50-epoch protocol; see notebook 04 augenh_s0: val 0.578 / test 0.589 (25 epochs) | – | – | – |

- **RF-DETR Nano** numbers are copied from the Kaggle run log, because its result zip is not downloadable yet
  ([`results/rfdetr_from_log/`](underwater/benchmark/results/rfdetr_from_log/README.md)). The run stopped at 16 epochs on
  its time budget while still improving. It is the most accurate model so far, but GPU-only: TensorRT 8.2 on the Nano
  cannot run its deformable attention.
- **YOLO26n A0** is the mean ± std (sample std) over seeds 0, 1 and 2. Seed 0, the model on the board and in the
  submission, scores val 0.625 / test 0.620, so it is a typical seed. The other rows are seed 0 only.
- No Welch test against A2 yet: it needs at least 2 seeds on both sides, and A2 has only seed 0. Its val score is
  2.2 pts below the A0 mean, about 7 times the seed std (0.3 pt). Notebook 04's 3-seed Welch test points the same way
  (p = 0.0018, below).

**Second replication** (notebook 04: 25 epochs, Ultralytics evaluator): YOLO26n base, seeds 0 1 2, val **0.606 ± 0.008**,
test **0.613 ± 0.004**. Its UW-Aug recipe over 3 seeds: test 0.587 ± 0.004 (−2.55 pts, Welch p = 0.0018).

**Jetson Nano B01** (TensorRT 8.2 **FP16**, 640x640, end-to-end = pre-processing + inference + NMS; jury run of
2026-12-06, [`jetson_speed.md`](underwater/benchmark/results/summary/jetson_speed.md)):

| Engine | FPS | p95 latency | Jury points (FPS + latency) |
|---|---|---|---|
| YOLO26n (our embedded pick) | **17.2** | **59 ms** | 4 + 2 = 6 / 10 |
| YOLO11n | 15.9 | 65 ms | 4 + 2 = 6 / 10 |
| YOLO26n + UW-Enh (A1 speed: same network, colour correction inside the timing) | 12.7 | 80 ms | 2 + 2 = 4 / 10 |
| YOLOv12n (teammate's study) | 9.3 | 109 ms | 2 + 1 = 3 / 10 |

- **FP16 vs FP32**: YOLO26n 0.626 vs 0.630 mAP50-95 on the Nano, so FP16 costs **−0.4 pt** (200 val images).
- **A2 (UW-Aug)** has A0's speed: it is the same network, and only the training images differ. It was not measured
  separately. **UW-Enh** (A1) costs 19.8 ms p95 per
  frame on the Nano's CPU, which takes YOLO26n from 17.2 to 12.7 FPS.
- **Sustained 10 min** (YOLO26n, 9,652 frames): 16.3 → 16.2 FPS, p95 63.4 to 64.0 ms, 42 → 61.5 °C, clocks
  locked at CPU 1479 / GPU 921 MHz the whole time (no throttling), 3.7 GB RAM in use. This stress test uses a
  separate timing script, so compare it only with itself.
- No nano model reaches the full-points target (≥ 30 FPS and p95 < 40 ms) on this board.

**What we learned**
- Neither underwater technique beats the base. UW-Enh (colour correction) and UW-Aug (physics-based degradation)
  are 2.2 to 2.3 pts below the 3-seed base mean on val in the main pipeline (seed std 0.3 pt), and 1.5 to 2.0 pts
  below in notebook 04.
- The external Seaclear images are worth about +5 pts of test mAP50-95 (notebook 04, noext ablation).
- UW-Aug does buy robustness ([`robustness.md`](underwater/benchmark/results/summary/robustness.md)). Under a strong
  underwater colour cast and haze, A2 keeps 0.60 test mAP50-95 while the base falls to 0.24. A2 is also +4 pts on the
  mean of the held-out degradations. But every model loses about 50 pts under JPEG quality 20 or sensor noise, so the
  board camera must send clean, high-quality frames.
- On 15 new Seaclear frames never used in training (new frames of known scenes, comparable to `test_unseen`;
  [`seaclear_unseen.md`](underwater/benchmark/results/summary/seaclear_unseen.md),
  [checks](underwater/benchmark/results/summary/seaclear_unseen_checks.md)), every model scores 0.72 to 0.76
  mAP50-95. On the same 10 classes, the official test gives 0.65 to 0.67, so there is no sign of overfitting to the
  official split. The set is too small to rank models.

**Submission**: `underwater/benchmark/results/submission/echi5a_predictions.json`, from **YOLO26n seed 0, the model on
the board**, so one model serves the submission, the board and the report. It scores **0.616 mAP50-95** (mAP50 0.877)
with pycocotools against `coco_test.json` on all 532 test images. YOLO11n seed 0 is 0.4 pts better on val, and
RF-DETR Nano is more accurate but cannot run on the Nano.

## How to reproduce

1. **Environment**: Python 3.12, `pip install -r underwater/benchmark/requirements_benchmark.txt`.
2. **Data**: attach the Kaggle dataset `uw-prepared` (root folder `UW-prepared`, holds `data.yaml` and `coco_test.json`).
   For local scoring, put it in `underwater/data/raw/`.
3. **Train** on Kaggle (GPU T4 x2): `underwater/benchmark/notebooks/nb_ultralytics.ipynb` with `MODEL` or a `PLAN` / `JOB`
   preset, and `nb_rfdetr_nano.ipynb` for RF-DETR. Each run writes `<run>_results.zip`. The exact settings per
   account are in `underwater/benchmark/README_benchmark.md` and `underwater/STATUS.md`.
4. **Aggregate**: put the zips in `underwater/benchmark/results/`, then run
   `python underwater/benchmark/aggregate.py` to get the tables and charts in `results/summary/`.
5. **Submission**: `python underwater/benchmark/make_submission.py --team echi5a --run yolo26n_seed0` (the board
   model; without `--run` it picks the best run on val). It writes `<team>_predictions.json` and re-scores it with
   pycocotools on all test images.
6. **Jetson Nano**: follow `underwater/jetson/SETUP_JETSON.md`, then run `FINAL=<run>_best bash run_all.sh`.
   Copy `out/*.json` to `underwater/benchmark/results/board/` and re-run `aggregate.py`.

## Credits

- Team **echi5a**: [member names]. The main pipeline is in `underwater/`. The teammate's notebook 04 provided UW-Aug,
  the submission logic and the second replication. The YOLOv12n study, agent, mission platform and report are in `gooba/`.
- Data: "detect underwater" (Roboflow Universe, CC BY 4.0). Seaclear Marine Debris Dataset (Duras et al., Scientific
  Data 2024, CC BY 4.0, doi:10.4121/4f1dff25-e157-4399-a5d4-478055461689).
- Methods: Jerlov water-type attenuation values as in UWCNN (Li et al., 2020) for UW-Aug. Red-channel compensation
  (Ancuti et al., 2018) + gray-world + CLAHE for UW-Enh.
- Software: Ultralytics (YOLO11 / YOLO26 / YOLOv12), RF-DETR (Roboflow), pycocotools, NVIDIA TensorRT, PyTorch.
