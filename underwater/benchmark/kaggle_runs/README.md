# Kaggle run notebooks (evidence of the runs)

Copies of the notebooks as downloaded from each Kaggle account (originals kept locally in `underwater/what i test/`).
The result zips are not in git (weights + predictions, ~15 MB each): they stay in `underwater/benchmark/results/` on
the laptop, see `underwater/INVENTORY.md`. The numbers are in `../results/summary/benchmark_table.md`.

| Notebook | Account | Run | Result zip | Status |
|---|---|---|---|---|
| `yolo26n_A0_seed0_acc1.ipynb` | acc1 | yolo26n, A0 (base), seed 0, 50 epochs | `yolo26n_results.zip` | finished, test mAP50-95 0.6195 |
| `yolo11n_A0_seed0_acc3.ipynb` | acc3 | yolo11n, A0 (base), seed 0, 50 epochs | `yolo11n_results.zip` | finished, test mAP50-95 0.6151 |
| `abl-2-job1_yolo26n_A1_seed0_acc1.ipynb` | acc1 | PLAN `abl-2`, JOB 1 = yolo26n A1 (UW-Enh), seed 0 | `abl-2-job1_acc1_results.zip` | finished, test mAP50-95 0.6085 (*) |
| `rfdetr_nano_seed0_acc5_draft_interrupted.ipynb` | acc5 | RF-DETR Nano, seed 0 (draft) | none | **not finished**: stopped by hand after epoch 3 (best EMA metric 0.5638) |

The two A0 runs used the older `nb_ultralytics` (no PLAN presets, zip named `<model>_results.zip`).
(*) This copy of the abl-2 notebook was saved without outputs (no cell executed): it shows the config only. The run
itself is documented by its result zip (results json, `best.pt`, test predictions).

Still running at the time of this commit: A2 (`abl-1` job 2, acc6) and A3 (`abl-2` job 2, acc7).
