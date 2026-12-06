# Robustness to degradations (P3): yolo26n A0 / A1 / A2

mAP50-95 per condition; in brackets: config minus A0 on the same images, in mAP points (x100). Last row: mean over the held-out conditions.

| Condition | Type | val A0 base | val A1 UW-Enh | val A2 UW-Aug | test A0 base | test A1 UW-Enh | test A2 UW-Aug |
|---|---|---|---|---|---|---|---|
| clean | clean | 0.625 | 0.598 (-2.7) | 0.599 (-2.6) | 0.619 | 0.608 (-1.1) | 0.607 (-1.2) |
| water | in-family | 0.237 | 0.347 (+10.9) | 0.595 (+35.7) | 0.240 | 0.357 (+11.7) | 0.604 (+36.4) |
| JPEG q20 | held-out | 0.066 | 0.042 (-2.4) | 0.092 (+2.5) | 0.075 | 0.039 (-3.6) | 0.103 (+2.8) |
| noise σ10 | held-out | 0.092 | 0.058 (-3.3) | 0.162 (+7.1) | 0.076 | 0.058 (-1.7) | 0.156 (+8.1) |
| low-res x0.4 | held-out | 0.599 | 0.580 (-1.9) | 0.594 (-0.4) | 0.599 | 0.577 (-2.2) | 0.593 (-0.6) |
| mix | held-out | 0.087 | 0.073 (-1.4) | 0.145 (+5.8) | 0.101 | 0.076 (-2.5) | 0.165 (+6.4) |
| **mean held-out** | held-out (mean) | 0.211 | 0.188 (-2.3) | 0.248 (+3.7) | 0.213 | 0.188 (-2.5) | 0.254 (+4.2) |

## Drop vs each model's own clean score (mAP points)

| Condition | Type | val A0 | val A1 | val A2 | test A0 | test A1 | test A2 |
|---|---|---|---|---|---|---|---|
| water | in-family | -38.8 | -25.2 | -0.5 | -37.9 | -25.1 | -0.3 |
| JPEG q20 | held-out | -55.9 | -55.6 | -50.8 | -54.5 | -56.9 | -50.5 |
| noise σ10 | held-out | -53.4 | -54.0 | -43.7 | -54.4 | -55.0 | -45.1 |
| low-res x0.4 | held-out | -2.6 | -1.9 | -0.5 | -2.0 | -3.1 | -1.4 |
| mix | held-out | -53.8 | -52.6 | -45.4 | -51.8 | -53.2 | -44.2 |
| mean held-out | held-out (mean) | -41.4 | -41.0 | -35.1 | -40.7 | -42.0 | -35.3 |

## Protocol

- Models: yolo26n seed 0, best.pt from the result zips: A0 `yolo26n_results.zip!yolo26n/yolo26n_seed0_best.pt` (preproc none); A1 `abl-2-job1_acc1_results.zip!yolo26n_A1/yolo26n_A1_seed0_best.pt` (preproc uw); A2 `abl-1-job2_acc6_results.zip!yolo26n_A2/yolo26n_A2_seed0_best.pt` (preproc none).
- A1 (UW-Enh) gets `common/underwater.py` correct() after the degradation, as on the board (clean: the same JPEG q95 corrected copies as in the benchmark; degraded: lossless).
- Images: UW-prepared val (1057) and test (532), labels unchanged; degraded copies as lossless PNG, fixed seed 0 per image, deleted after the run.
- Predictions as in the benchmark: Ultralytics, imgsz 640, conf 0.001, iou 0.7, max_det 300, FP16 (0); scored with `common/coco_eval.py` (pycocotools) on the 640-px labels.
- Conditions: **clean** (clean): original images; **water** (in-family): uw_aug.degrade, Jerlov 1C, range 3.25 m, veil BGR (0.525, 0.50, 0.055), gradient 0.3, light 0.85, marine snow 40; **JPEG q20** (held-out): JPEG quality 20; **noise σ10** (held-out): Gaussian noise sigma 10/255; **low-res x0.4** (held-out): downscale x0.4 (area) then upscale (bilinear); **mix** (held-out): gamma 1.4 + colour drift x(0.7,0.95,0.9)+(0,0.05,0.06) RGB, box blur 5, JPEG 30.
- In-family = inside UW-Aug's degradation family (A2 trained on it); held-out = not part of UW-Aug.
- Sanity check: the clean scores reproduce the Kaggle run jsons within 0.10 mAP points.
- Run 2026-12-06 07:32 - 2026-12-06 07:39, laptop GPU (RTX 3050). Single seed per model: differences of about 1 point are within run-to-run noise.
