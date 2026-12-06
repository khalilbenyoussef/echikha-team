# Notebook 04: second replication (separate protocol)

These are the summary files of the teammate's Kaggle notebook **"04 · SmallTrash-Net underwater: baseline → contributions
→ ablation → seeds → test → Jetson"** (`underwater/reference/04-train-underwater-jetson_v3.ipynb`), from its run of
2026-12-05 20:30 to 2026-12-06 04:53 (2x Tesla T4, two jobs in parallel, Ultralytics 8.4.227, torch 2.11).

**This is a separate protocol. Do not compare its numbers line by line with `../summary/benchmark_table.md`, and do not
feed them into `aggregate.py`.** It uses the same data (Kaggle dataset `uw-prepared`: 11,806 train, 1,057 val and 532 test
images, 12 classes, imgsz 640), but it differs from the main pipeline in three ways:

| | Notebook 04 (this folder) | Main pipeline (`underwater/benchmark/`) |
|---|---|---|
| Epochs | 25 per compared run (50 for `final_long`), batch 32 | 50, patience 50 |
| Evaluator | Ultralytics `model.val()` (its own mAP) | `common/coco_eval.py` (pycocotools), classes matched by name |
| Code | `train_job.py` + `uw_lib.py` inside the notebook | `nb_ultralytics` + `src/` |

Selection rule (same in both): choose on **val**; test is only reported.

## Configs

| Config | Runs (seed) | What it is |
|---|---|---|
| `base` | `base_s0`, `base_s1`, `base_s2` | YOLO26n with default settings on the prepared data (Seaclear images and copy-paste balancing included), default Ultralytics augmentation |
| `aug` | `aug_s0` | base + **UW-Aug**: a physics-based underwater degradation (Jerlov water types, veil, haze, marine snow, blur), applied to training images only |
| `enh` | `enh_s0` | base + **UW-Enh**: red-channel compensation, gray-world and CLAHE, applied to train, val and test images and on the board |
| `augenh` | `augenh_s0` | base + UW-Aug + UW-Enh |
| `noext` | `noext_s0` | base without the 1,532 Seaclear (external) training images |
| `nocp` | `nocp_s0` | base without the copy-paste training images |
| `final` | `aug_s0`, `final_n_s1`, `final_n_s2` | `FINAL_CFG`, the notebook's best contribution on val among aug / enh / augenh (UW-Enh gets a penalty for its CPU cost on the Nano). Here it picked **aug**. Seed 0 is `aug_s0`; seeds 1 and 2 were trained afterwards |
| `final_long` | `final_long` (seed 0) | The aug recipe with 2x the epochs (50). This is the model the notebook put on the boards and in its COCO submission. The compared runs keep 25 epochs |
| (extra) `yolo11n base` | `yolo11n_base_s0` | YOLO11n under the same conditions as base (multi-architecture row) |

`probe_raw` and `probe_uw` are 1-epoch pre-flight timing probes. They are not results.

## Results: mAP50-95, mean ± std over seeds

Computed from this folder's `jobs/<run>.json`. They match the notebook's own `results.csv` and `seeds_test.csv` exactly.
std is the sample standard deviation (n−1), as in `aggregate.py`. A single value means one seed. Also in
`config_summary.csv`.

| Config | Seeds | Epochs | val mAP50-95 | test mAP50-95 | test mAP50 | test_unseen mAP50-95 |
|---|---|---|---|---|---|---|
| base | 0 1 2 | 25 | 0.606 ± 0.008 | 0.613 ± 0.004 | 0.866 ± 0.004 | 0.601 ± 0.002 |
| aug | 0 | 25 | 0.582 | 0.592 | 0.846 | 0.576 |
| enh | 0 | 25 | 0.588 | 0.594 | 0.849 | 0.576 |
| augenh | 0 | 25 | 0.578 | 0.589 | 0.843 | 0.573 |
| noext | 0 | 25 | 0.543 | 0.556 | 0.806 | 0.537 |
| nocp | 0 | 25 | 0.613 | 0.618 | 0.874 | 0.608 |
| final (= aug) | 0 1 2 | 25 | 0.578 ± 0.004 | 0.587 ± 0.004 | 0.840 ± 0.006 | 0.573 ± 0.006 |
| final_long | 0 | 50 | 0.619 | 0.613 | 0.866 | 0.593 |
| yolo11n base | 0 | 25 | 0.610 | 0.607 | 0.858 | 0.593 |

What the notebook's own numbers say:
- **None of the three contributions beats the base.** At equal epochs, the final recipe (aug) is −2.55 pts of test
  mAP50-95 below base over 3 seeds against 3 (Welch p = 0.0018, `params_versions.json` → `summary`). The main
  pipeline finds the same direction: A1 and A2 are both below A0 on val.
- **The Seaclear data helps a lot.** noext is −5.2 pts on test against base seed 0.
- **Copy-paste shows no measurable gain** at 25 epochs. nocp is +0.9 pts on test against base seed 0, but its 0.618 is
  one seed and lies inside base's own seed spread (0.609 to 0.618).
- `final_long` reaches base level (0.613) only because it trains for twice as long, so it is not an equal-epoch comparison.
- FP32 vs TensorRT FP16 on the T4 (`quantization.csv`): −0.69 pts (base_s0), −0.31 pts (final_long), +0.02 pts (yolo11n).

## Files

| File | Content |
|---|---|
| `results.csv` | one row per run: config, seed, epochs, hours, val / test / test_unseen metrics, per-class AP50-95 (test) |
| `ablation.csv` | noext, nocp, base, aug, enh, augenh (seed 0), gain vs base_s0 in points |
| `seeds_test.csv` | base and final seeds 0-2 + yolo11n |
| `per_class.csv` | per-class test AP50-95, base vs final (3-seed means) |
| `multiarch.csv` | yolo26n vs yolo11n (base, seed 0) |
| `quantization.csv` | FP32 vs TensorRT FP16 on T4; NCNN FP32 / FP16 (Raspberry Pi 5 format) for final_long |
| `pareto_t4.csv` / `.png` | T4 latency p50 / p95, GPU W, J/image vs test mAP50-95 |
| `balance.csv` / `.png` | per-class instances: raw train, + Seaclear, + copy-paste, val, test |
| `prepared.json` | the dataset preparation report of notebook 03 (sources, leakage removed, balancing, test_unseen) |
| `params_versions.json` | library versions, UW-Aug / UW-Enh parameters, Seaclear provenance, FINAL_CFG, board / submission runs, every job config |
| `status.json` | timeline of the Kaggle run (pre-flight notes, each job's time and val / test mAP) |
| `jobs/<run>.json`, `jobs/<run>.cfg.json` | each run's result (val, test, test_unseen with per-class AP) and its exact config |
| `runs/<run>/results.csv` | Ultralytics per-epoch training log |
| `edge/README_BOARD.md`, `edge/config.json` | the notebook's edge package instructions (Jetson Nano TensorRT FP16 / Raspberry Pi 5 NCNN) and its model choice |
| `config_summary.csv` | the table above (mean / std per config) |

Not copied: weights (`.pt`, `.onnx`, NCNN), logs, curve and confusion-matrix images, the 150 board test images and
`NomEquipe_predictions.json`. They are all in the full result zip, which is kept locally as
`underwater/benchmark/results/notebook04_results1.zip` (616 MB, not committed).
