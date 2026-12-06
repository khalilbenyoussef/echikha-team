# Seaclear-unseen-40: checks

This file checks the extra test set `underwater/data/seaclear_unseen/Seaclear-unseen-40`, built by notebook
`05-seaclear-unseen-40.ipynb`. It covers four points: whether two evaluators agree on it, whether it overlaps with
train or val, why recall can look low next to a high mAP50, and why it has 15 frames instead of 40. The scores
themselves are in [seaclear_unseen.md](seaclear_unseen.md).

## Summary

- **The evaluators agree.** Ultralytics `model.val()` and our pycocotools scoring (`eval_extra.py`) agree within 0.006
  mAP50-95 and 0.008 mAP50 for all six models (Table 1). The notebook's own result table agrees with our scores within
  about 1 pt on the four models both evaluated (Table 1b).
- **No frame is copied from train or val.** None of the 15 frames is the same file, the same photo name or a
  near-identical copy of a train or val frame. The near-identical rule fires once (947 against ext_948), and that is a
  false alarm: both frames are low-texture sand with different objects in view.
- **But 11 of the 15 frames are new frames of scenes that also appear in train**: same objects, camera moved slightly,
  a few frames or seconds apart. The official split has the same property: 191 of the 224 numbered `test_unseen` frames
  have a train frame one frame number away. So this set is comparable to `test_unseen`. It is not a test on new sites.
- **Recall near 0.50 means a confidence threshold near 0.8.** With the usual low threshold, recall is 0.92 to 0.97
  (Ultralytics R) or 0.74 to 0.78 (pycocotools AR@100). Recall drops to about 0.50 only when boxes below a confidence
  of about 0.8 are removed (Table 4).
- **15 instead of 40**: `N_IMAGES = 40` is an upper limit, not a target. Only 15 Seaclear frames passed the notebook's
  filters. No frame was removed after selection.

## 1. Agreement between the two evaluators

The notebook says to score the set with `YOLO("best.pt").val(data=".../data.yaml", split="test")`. The Ultralytics
columns below come from exactly that call (imgsz 640, FP16, conf 0.001, iou 0.7). A notebook table made the same way,
with the same weights, should match these rows within about 0.01, allowing for differences in Ultralytics version and GPU.
UW-Enh images were used for A1, as in training.

**Table 1.** Ultralytics evaluator against pycocotools (`eval_extra.py`), 15 images, 56 boxes, 10 classes.

| Model | Ultralytics P | Ultralytics R | Ultralytics mAP50 | Ultralytics mAP50-95 | conf where Ultralytics reads P, R (max F1) | pycocotools mAP50 | pycocotools mAP50-95 | AR@100 | AR@1 |
|---|---|---|---|---|---|---|---|---|---|
| yolo26n_seed0 | 0.946 | 0.965 | 0.984 | 0.749 | 0.45 | 0.982 | 0.746 | 0.771 | 0.640 |
| yolo26n_A1_seed0 | 0.934 | 0.939 | 0.983 | 0.764 | 0.52 | 0.976 | 0.758 | 0.782 | 0.658 |
| yolo26n_A2_seed0 | 0.931 | 0.919 | 0.977 | 0.725 | 0.53 | 0.969 | 0.725 | 0.741 | 0.609 |
| yolo11n_seed0 | 0.811 | 0.951 | 0.955 | 0.747 | 0.27 | 0.949 | 0.748 | 0.772 | 0.648 |
| nb04 final_long | 0.934 | 0.931 | 0.976 | 0.740 | 0.48 | 0.976 | 0.738 | 0.759 | 0.634 |
| nb04 base_s0 | 0.921 | 0.929 | 0.962 | 0.723 | 0.49 | 0.963 | 0.726 | 0.753 | 0.622 |

The pycocotools columns reproduce [seaclear_unseen.md](seaclear_unseen.md) exactly.

**Table 1b.** The notebook's result table against our pycocotools scores (mAP50-95 / mAP50). Rows are matched by
name; yolo26n-UW is compared with A1 (UW-Enh).

| Notebook row | Notebook | Our row | Ours (pycocotools) | Difference (pts) |
|---|---|---|---|---|
| yolo26n-base | 0.7566 / 0.9733 | yolo26n_seed0 | 0.7463 / 0.9824 | +1.0 / −0.9 |
| yolo26n-UW | 0.7589 / 0.9666 | yolo26n_A1_seed0 | 0.7580 / 0.9756 | +0.1 / −0.9 |
| final_long | 0.7427 / 0.9657 | nb04 final_long | 0.7381 / 0.9763 | +0.5 / −1.1 |
| yolo11n | 0.7467 / 0.9519 | yolo11n_seed0 | 0.7476 / 0.9491 | −0.1 / +0.3 |
| yolov12n | 0.7090 / 0.9620 | (not scored by `eval_extra.py`) | - | - |

The two tables agree within about 1 pt: at most 1.0 pt on mAP50-95 and 1.1 pt on mAP50. On 15 images and 56 boxes,
one box changes a class AP by several points, so gaps of this size are expected between two evaluation setups.

The gaps are large enough to reorder close models. yolo26n-base and yolo11n swap places between the two tables. The
three main-pipeline models (yolo26n base, yolo26n UW-Enh, yolo11n) are within 1.3 pts of each other in both tables,
which is why this set is not used to rank models. The teammate's YOLOv12n scores 0.709 mAP50-95 in the notebook
table, 3 to 5 pts below the others.

## 2. Overlap with train and val

**Method.** Each of the 15 frames was compared with all 13,395 UW-prepared frames (11,806 train, 1,057 val, 532 test):

- **Exact copy**: SHA-256 of the file bytes.
- **Same name**: the source photo name, normalised as in notebooks 03 and 05 (Roboflow suffix, `_bal<n>` and `ext_` removed).
- **Perceptual hashes**: 64-bit pHash and dHash. The Hamming distance was taken to every frame, and also to the
  mirrored frame.
- **Near-identical rule** from notebooks 02, 03 and 05: dHash ≤ 8, and the 64×64 grey thumbnails differ by ≤ 4 on
  average and ≤ 20 at the 99th percentile (0-255 scale).
- **By eye**: each frame placed next to its pixel-nearest train frame and its pixel-nearest test frame.

**Table 2.** Results of each check.

| Check | train | val | test |
|---|---|---|---|
| Exact copy | 0 / 15 | 0 / 15 | 0 / 15 |
| Same photo name | 0 / 15 | 0 / 15 | 0 / 15 |
| Near-identical rule | 1 / 15 (947, a false alarm by eye) | 0 / 15 | 14 / 15 |
| Near-identical rule, mirrored frame | 0 / 15 | 0 / 15 | - |
| Smallest pHash distance | 4 to 16 | 6 to 18 | 2 to 18 |

- The 14 test matches are the 14 frames that `images.csv` flags as `neighbour_of_a_test_frame`.
- pHash alone cannot separate frames in this dataset. 412 of the 1,057 val frames, which were already leakage-checked,
  have a train frame within pHash distance 10. So pHash is listed here but not used as a verdict.

**Table 3.** Per frame: the pixel-nearest train frame and whether it shows the same scene.

| Frame | Classes | Pixel-nearest train frame | Pixel distance | Frame-number gap to train | Same scene as that train frame (by eye) | Near-identical rule: train / val | Pixel distance to val | Neighbour of a test frame |
|---|---|---|---|---|---|---|---|---|
| 1018 | bottle_glass | 1010 | 3.19 | 2 | no | 0 / 0 | 4.08 | yes |
| 1158 | animal_etc, animal_urchin, net_plastic, rope_fiber | ext_1160 | 3.69 | 1 | yes | 0 / 0 | 4.26 | yes |
| 2021_09_15_10_17_40_front_fixed_twice_15_24_21 | can_metal | ext_…_15_23_16 | 3.06 | 65 s | yes | 0 / 0 | 3.93 | no |
| 2021_09_16_16_15_03_front_17_23_14 | animal_etc, animal_sponge, animal_urchin, rope_fiber | …_Front_17-24-05 | 3.32 | 51 s | yes | 0 / 0 | 4.55 | yes |
| 2021_09_16_16_15_03_front_17_24_26 | animal_sponge, animal_urchin, rope_fiber | …_Front_17-24-05 | 4.08 | 21 s | yes | 0 / 0 | 4.80 | yes |
| 2182 | animal_etc, animal_sponge, animal_urchin, bottle_glass, net_plastic | 2218 | 3.39 | 1 | no | 0 / 0 | 3.88 | yes |
| 2382 | animal_etc, net_plastic | ext_2383 | 3.96 | 1 | yes | 0 / 0 | 5.14 | yes |
| 2706 | animal_etc, animal_sponge, bottle_plastic, rope_fiber | ext_2702 | 5.59 | 2 | yes | 0 / 0 | 5.84 | yes |
| 3328 | animal_etc, animal_urchin, bottle_plastic, rope_fiber | 2488 | 4.07 | 1 | no | 0 / 0 | 4.98 | yes |
| 4089 | bag_plastic, bottle_glass, can_metal | ext_4092 | 4.11 | 1 | yes | 0 / 0 | 5.26 | yes |
| 4201 | rope_fiber | ext_4200 | 7.30 | 1 | yes | 0 / 0 | 10.63 | yes |
| 594 | bottle_plastic, net_plastic | 593 | 3.83 | 1 | yes | 0 / 0 | 6.01 | yes |
| 596 | bottle_plastic, net_plastic | 593 | 5.41 | 1 | yes | 0 / 0 | 7.51 | yes |
| 947 | animal_etc | ext_948 | 2.73 | 1 | no (same seabed, different objects) | 1 / 0 | 3.70 | yes |
| cam1_16_26_03_10_11_2020_mp4_00733 | tire_rubber | Cam1_…-mp4_00730 | 4.65 | 3 | yes | 0 / 0 | 9.35 | yes |

How to read Table 3:

- **Pixel distance** is the mean absolute difference between 64×64 grey thumbnails, on a 0-255 scale.
- **Frame-number gap** is the distance to the closest train frame of the same sequence. For photos named by time, it is
  the time between the two frames.
- **"by eye: no"** means the pixel-nearest train frame shows a different view. A train frame one number away can still
  exist, as for 2182 and 3328.

**Table 4.** The same checks on the official splits, for comparison.

| Set | Frames | Near-identical to a train frame (rule) | Train frame one frame number away |
|---|---|---|---|
| Seaclear-unseen | 15 | 1 (a false alarm) | 9 of 15 (11 of 15 show the same scene by eye) |
| Official `test_unseen` | 242 | 4 | 191 of 224 numbered frames |
| Official test, without `test_unseen` | 290 | 238 | 171 of 280 numbered frames |
| Official val | 1,057 | 7 | - |

**What this shows**

- `test_unseen` is exactly the set of test frames that have no near-identical train frame. The rule finds 238 of the
  other 290 test frames but only 4 of the 242 `test_unseen` frames. This also shows that this implementation
  reproduces the notebooks' rule.
- The Seaclear-unseen frames pass the same bar.
- Like `test_unseen`, most of them come from scenes that also have frames in train. The set therefore measures how
  well the models handle new frames of known scenes, not new sites.
- Its closest official counterpart is `test_unseen`: 0.607 mAP50-95 for yolo26n_seed0, over all 12 classes.

## 3. Why recall can be about 0.50 while mAP50 is about 0.97

mAP50 sums precision over every confidence level. The predictions are kept down to conf 0.001, with up to 300 boxes
per image. So mAP50 measures how well the boxes are ranked, not how the model behaves at one threshold. Recall depends
on which confidence threshold it is read at.

**Table 5.** Recall at fixed confidence thresholds: the share of the 56 boxes found, at IoU 0.5 / averaged over IoU
0.50:0.95. Each box is matched greedily by score, within its class.

| Model | conf 0.25 | conf 0.5 | conf 0.7 | conf 0.8 | conf 0.9 |
|---|---|---|---|---|---|
| yolo26n_seed0 | 0.93 / 0.72 | 0.89 / 0.69 | 0.77 / 0.64 | 0.59 / 0.51 | 0.20 / 0.19 |
| yolo26n_A1_seed0 | 0.89 / 0.70 | 0.84 / 0.67 | 0.79 / 0.64 | 0.66 / 0.56 | 0.32 / 0.30 |
| yolo26n_A2_seed0 | 0.89 / 0.69 | 0.86 / 0.66 | 0.80 / 0.64 | 0.64 / 0.52 | 0.16 / 0.16 |
| yolo11n_seed0 | 0.88 / 0.70 | 0.84 / 0.68 | 0.80 / 0.66 | 0.55 / 0.49 | 0.32 / 0.29 |
| nb04 final_long | 0.89 / 0.69 | 0.84 / 0.67 | 0.79 / 0.62 | 0.61 / 0.51 | 0.16 / 0.15 |
| nb04 base_s0 | 0.89 / 0.70 | 0.82 / 0.66 | 0.73 / 0.61 | 0.54 / 0.47 | 0.21 / 0.20 |

- The default settings give 0.92 to 0.97 (Ultralytics R) or 0.74 to 0.78 (pycocotools AR@100). Ultralytics reads its R
  at the confidence that maximises F1, which is 0.27 to 0.53 here (Table 1). AR@100 is averaged over IoU 0.50:0.95.
- A recall of about 0.50 appears only near conf 0.8: 0.54 to 0.66 at IoU 0.5, and 0.47 to 0.56 over IoU 0.50:0.95.
- AR@1 (0.61 to 0.66) does not explain it either.
- A table with recall ≈ 0.50 and mAP50 ≈ 0.97 therefore most likely reads recall from boxes filtered at conf ≈ 0.8,
  and mAP50 from the usual low-threshold evaluation.
- The models are fine. The operating threshold for the board should be chosen on val, not set to 0.8.

## 4. Why 15 frames and not 40

This explanation comes from the notebook code, cells 3 and 4.

- **`N_IMAGES = 40` is an upper limit.** The selection goes through every eligible frame and takes each one that is
  not a near-copy of a frame already chosen, until it reaches 40. It stopped at 15 because only 15 frames qualified.
- **Nothing was removed after selection.** `SOURCE.txt` is written from the selection and already says 15. The zip
  holds 15 images and 15 label files.
- **The pool is small because notebook 03 already used almost every Seaclear frame.** It added every usable Seaclear
  frame to training (3,138 `ext_` frames in train), except those near-identical to a val or test frame. The only
  Seaclear frames left outside training are:
  - frames with none of our 12 classes;
  - frames near-identical to a val frame. Notebook 05 excludes these (no near-copies of train or val);
  - frames near-identical to a test frame. These are allowed unless they are the same photo;
  - frames that notebook 03 dropped for other reasons.
- **Consecutive frames that are near-copies of each other count only once.**
- The result shows this: 14 of the 15 frames are neighbours of a test frame (the third group).
- With a cap of 40 per run, the class mix is also uneven. animal_fish and animal_shells have no box in the set.
- Notebook 05 prints the exact count per filter and the pool size (cell 3), but the saved copy has no outputs.
  Re-running cell 3 on Kaggle gives those counts.

## Protocol

- Generated on 2026-12-06 from the local copies of UW-prepared (`underwater/data/raw/UW-prepared`) and of the set.
- Prediction and scoring settings are as in [seaclear_unseen.md](seaclear_unseen.md): Ultralytics 8.4.227, imgsz 640,
  conf 0.001, iou 0.7, max_det 300, FP16. Scoring uses `common/coco_eval.py` (pycocotools) or Ultralytics `model.val()`.
- The weights are the same as in seaclear_unseen.md.
- The overlap checks follow the method in section 2, using OpenCV hashes and thumbnails.
