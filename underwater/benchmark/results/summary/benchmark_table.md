| Model | Family | Data | Abl. | Seeds | Params (M) | GFLOPs | Size (MB) | mAP50-95 | mAP50 | Recall | Unseen mAP50-95 | GPU p50 (ms) | GPU p95 (ms) | FPS (GPU) | Train (min) | Nano FPS e2e | Nano p95 (ms) | Nano mAP FP32 / FP16 | FPS level | FPS pts | Latency pts | Jury pts | Embedded |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo11n | YOLO11 | A | A0 | 0 | 2.60 | 6.5 | 10.2 | 0.615 | 0.870 | 0.694 | 0.605 | 9.29 | 9.99 | 108 | 78 | 15.9 | 65.3 | 0.604 / 0.604 | 2 | 4 | 2 | 6/10 |  |
| yolo26n | YOLO26 | A | A0 | 0,1,2 | 2.39 | 5.4 | 9.4 | 0.621 ± 0.002 | 0.876 ± 0.006 | 0.696 ± 0.005 | 0.608 ± 0.002 | 10.89 | 12.13 | 92 | 93 | 17.2 | 59.3 | 0.630 / 0.626 | 2 | 4 | 2 | 6/10 | **pick** |
| yolo26n | YOLO26 | A+enh | A1 | 0 | 2.39 | 5.4 | 9.4 | 0.609 | 0.857 | 0.692 | 0.594 | 10.32 | 10.99 | 97 | 90 | 12.7 (same architecture) | 80.4 | - | 3 | 2 | 2 | 4/10 |  |
| yolo26n | YOLO26 | A+aug | A2 | 0 | 2.39 | 5.4 | 9.4 | 0.606 | 0.861 | 0.688 | 0.598 | 10.32 | 11.09 | 97 | 105 | 17.2 (same architecture) | 59.3 | - | 2 | 4 | 2 | 6/10 |  |

Test split, common evaluator (pycocotools, classes matched by name). mean ± std over seeds when > 1.
Unseen mAP50-95: the dataset's test_unseen split (a subset of test, by its name the images unlike the training scenes), when present.
GPU latency: bare forward, batch 1, 640x640, FP16, 30 warm-up + 200 runs on 2x Tesla T4.
GFLOPs: Ultralytics' count for YOLO, torch FlopCounterMode otherwise (CSV column gflops_fc: FlopCounterMode for all, attention included).
Size: ONNX FP32 file. Recall: AR@100. Nano: Jetson Nano B01, TensorRT FP16, end-to-end (pre + infer + NMS; + uw colour correction for +uw rows). Each row uses its own engine's board measurement; "(same architecture)" = no engine of its own, measured on the base engine of the same network with the same pre-processing (speed does not depend on the training data).
Nano mAP FP32 / FP16: mAP50-95 of the row's own weights as TensorRT FP32 vs FP16 engines on the Nano (jetson/quant_eval_jetson.py: Ultralytics val, first 200 val images), quantization check only.
Data: dataset A (uw-prepared); +enh = UW-Enh (common/underwater.py on every train/val/test image), +aug = UW-Aug (common/uw_aug.py, training images only); (noext) / (nocp) = train without the Seaclear / copy-paste images. Abl.: A0 base, A1 UW-Enh, A2 UW-Aug, A3 UW-Aug + UW-Enh, noext, nocp.
Jury scale (official, embedded GPU category, end-to-end at 640): FPS level 1 >= 30 FPS = 6 pts, level 2 15-30 = 4 pts, level 3 5-15 = 2 pts, level 4 < 5 = 1 pt; p95 < 40 ms = 4 pts, 40-100 ms = 2 pts, > 100 ms = 1 pt; Jury pts = FPS pts + latency pts (max 10).
