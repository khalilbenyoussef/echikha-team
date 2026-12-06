# Extra test set: Seaclear-unseen-40

Source: Seaclear Marine Debris Dataset (Duras et al., Scientific Data 2024), CC BY 4.0, doi:10.4121/4f1dff25-e157-4399-a5d4-478055461689. 15 frames never used in training and not near-identical to any train/val frame (seed 0).

**15 images, 56 boxes, 10 of the 12 classes** (animal_etc 10, animal_sponge 8, animal_urchin 14, bag_plastic 1, bottle_glass 3, bottle_plastic 4, can_metal 2, net_plastic 5, rope_fiber 8, tire_rubber 1). No box of: animal_fish, animal_shells.

| Model | Protocol | UW-Enh | mAP50-95 | mAP50 | Recall (AR@100) | Boxes predicted | Official test mAP50-95 (ref.) | Official test, same 10 classes (ref.) |
|---|---|---|---|---|---|---|---|---|
| yolo26n_seed0 | benchmark | no | 0.746 | 0.982 | 0.771 | 183 | 0.620 | 0.667 |
| yolo26n_A1_seed0 | benchmark | yes | 0.758 | 0.976 | 0.782 | 200 | 0.609 | 0.662 |
| yolo26n_A2_seed0 | benchmark | no | 0.725 | 0.969 | 0.741 | 241 | 0.606 | 0.656 |
| yolo11n_seed0 | benchmark | no | 0.748 | 0.949 | 0.772 | 234 | 0.615 | 0.668 |
| nb04 final_long | notebook 04 | no | 0.738 | 0.976 | 0.759 | 213 | 0.613 (Ultralytics evaluator) | 0.663 (Ultralytics evaluator) |
| nb04 base_s0 | notebook 04 | no | 0.726 | 0.963 | 0.753 | 272 | 0.609 (Ultralytics evaluator) | 0.652 (Ultralytics evaluator) |

Per-class AP50-95 (classes with at least one box):

| Model | animal_etc (10) | animal_sponge (8) | animal_urchin (14) | bag_plastic (1) | bottle_glass (3) | bottle_plastic (4) | can_metal (2) | net_plastic (5) | rope_fiber (8) | tire_rubber (1) |
|---|---|---|---|---|---|---|---|---|---|---|
| yolo26n_seed0 | 0.69 | 0.84 | 0.57 | 0.80 | 0.87 | 0.86 | 0.53 | 0.64 | 0.87 | 0.80 |
| yolo26n_A1_seed0 | 0.61 | 0.87 | 0.55 | 0.80 | 0.70 | 0.92 | 0.60 | 0.86 | 0.88 | 0.80 |
| yolo26n_A2_seed0 | 0.64 | 0.90 | 0.49 | 0.80 | 0.70 | 0.86 | 0.60 | 0.77 | 0.88 | 0.60 |
| yolo11n_seed0 | 0.56 | 0.78 | 0.58 | 0.80 | 0.83 | 0.90 | 0.70 | 0.76 | 0.86 | 0.70 |
| nb04 final_long | 0.62 | 0.87 | 0.56 | 0.90 | 0.77 | 0.90 | 0.53 | 0.77 | 0.86 | 0.60 |
| nb04 base_s0 | 0.56 | 0.80 | 0.59 | 0.80 | 0.83 | 0.92 | 0.55 | 0.72 | 0.88 | 0.60 |

## Caveats

- **15 images only.** One image can move mAP by several points, so differences of a few points between models are not significant. Use this set as a sanity check of generalisation, not as a ranking.
- **14 of the 15 images are neighbours of an official test frame** (same video or sequence, never used in training). This set is therefore not fully independent of the test split.
- 6 images also show objects outside our 12 classes that are not labelled. A detection on one of them counts as a false positive.
- mAP averages over the 10 classes present: pycocotools leaves animal_fish, animal_shells out of the mean, so false positives of those classes cost nothing here.
- Part of the gap to the official test score comes from the class mix: on the official test, yolo26n_seed0 scores animal_fish 0.28, animal_shells 0.49 AP50-95 on the classes missing here. The last column restricts the official test score to the classes present here, which is the fairer reference.
- The notebook 04 models were trained under their own protocol (25 epochs, 50 for final_long), but they are scored here with exactly the same settings and evaluator as the benchmark runs. Their reference test score comes from the Ultralytics evaluator and is not directly comparable.

## Protocol

- Set: `underwater/data/seaclear_unseen/Seaclear-unseen-40` (test/images + test/labels, YOLO format).
- Predictions as in the benchmark: Ultralytics, imgsz 640, conf 0.001, iou 0.7, max_det 300, FP16 (device 0). Scored with `common/coco_eval.py` (pycocotools, AR@100), classes matched by name.
- UW-Enh runs (preproc `uw` in their json) get `common/underwater.py` correct() on the images first, as in training and on the board.
- Weights: yolo26n_seed0 `underwater/benchmark/results/yolo26n_results/yolo26n/yolo26n_seed0_best.pt`; yolo26n_A1_seed0 `underwater/benchmark/results/abl-2-job1_acc1_results/yolo26n_A1/yolo26n_A1_seed0_best.pt`; yolo26n_A2_seed0 `underwater/benchmark/results/abl-1-job2_acc6_results.zip!yolo26n_A2/yolo26n_A2_seed0_best.pt`; yolo11n_seed0 `underwater/benchmark/results/yolo11n_results/yolo11n/yolo11n_seed0_best.pt`; nb04 final_long `underwater/benchmark/results/notebook04_results1.zip!backup/final_long_best.pt`; nb04 base_s0 `underwater/benchmark/results/notebook04_results1.zip!backup/base_s0_best.pt`.
- Generated 2026-12-06 07:42 by `benchmark/eval_extra.py`.
