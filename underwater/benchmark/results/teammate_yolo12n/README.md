# Teammate's YOLOv12n study (separate pipeline)

Four small files from the teammate's `results.zip` (`out/` folder): `summary.md`, `data_report.json`,
`results.json`, `model_info.json`. The weights, predictions and training folders stay local.

**Separate pipeline, NOT in the benchmark table.** These runs use the teammate's own notebook on the raw Roboflow
data with its own class balancing (train 3726 -> 5112 images, val 1065 images), not `uw-prepared` with
`nb_ultralytics`. Their numbers are not comparable with `../summary/benchmark_table.md`, and `aggregate.py` does
not read these files.

Setup: `yolo12n.pt`, 640 px, 50 epochs, batch 16, the same hyper-parameters for every arm (plus one AdamW + cosine
run on D). The arms differ only in the training data:

- **A**: balanced baseline.
- **B**: A + water cast, physics model `I = J·e^(−βd) + A·(1 − e^(−βd))`, bluish / greenish (this `A` is the
  water light, not arm A).
- **C**: B + blur / low contrast.
- **D**: C + light noise.

The degradations (B-D) are applied only to the extra copies made by the balancing, never to the original train
images. Per-run numbers are in `summary.md`.

## Key findings

- **Test look-alikes: 235 of the 532 test images** have a look-alike in train (val: 448 of 1065). The "clean"
  columns in `summary.md` score only the other 297 test / 617 val images.
- **Robustness to held-out distortions (val mAP50-95, mean of 2 seeds): arm A 0.217 vs arm D 0.357.** D gives up
  about 1.3 points of plain val mAP50-95 (0.607 vs 0.619), while test is similar (0.576 vs 0.568).
