| Model | Family | Data | Abl. | Seeds | Params (M) | GFLOPs | Size (MB) | mAP50-95 | mAP50 | Recall | Unseen mAP50-95 | GPU p50 (ms) | GPU p95 (ms) | FPS (GPU) | Train (min) | Nano FPS e2e | Nano p95 (ms) | FPS level | Latency pts | Embedded |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo11n | YOLO11 | A | A0 | 0 | 2.60 | 6.5 | 10.2 | 0.615 | 0.870 | 0.694 | 0.605 | 9.29 | 9.99 | 108 | 78 | 16.0 | 64.6 | 2 | none |  |
| yolo26n | YOLO26 | A | A0 | 0 | 2.39 | 5.4 | 9.4 | 0.620 | 0.882 | 0.692 | 0.607 | 10.68 | 11.53 | 94 | 96 | 17.2 | 60.0 | 2 | partial | **pick** |
| yolo26n | YOLO26 | A+enh | A1 | 0 | 2.39 | 5.4 | 9.4 | 0.609 | 0.857 | 0.692 | 0.594 | 10.32 | 10.99 | 97 | 90 | - | - | - | - |  |

Test split, common evaluator (pycocotools, classes matched by name). mean ± std over seeds when > 1.
Unseen mAP50-95: the dataset's test_unseen split (a subset of test, by its name the images unlike the training scenes), when present.
GPU latency: bare forward, batch 1, 640x640, FP16, 30 warm-up + 200 runs on 2x Tesla T4.
GFLOPs: Ultralytics' count for YOLO, torch FlopCounterMode otherwise (CSV column gflops_fc: FlopCounterMode for all, attention included).
Size: ONNX FP32 file. Recall: AR@100. Nano: Jetson Nano B01, TensorRT FP16, end-to-end (pre + infer + NMS; + uw colour correction for +uw rows).
Data: dataset A (uw-prepared); +enh = UW-Enh (common/underwater.py on every train/val/test image), +aug = UW-Aug (common/uw_aug.py, training images only); (noext) / (nocp) = train without the Seaclear / copy-paste images. Abl.: A0 base, A1 UW-Enh, A2 UW-Aug, A3 UW-Aug + UW-Enh, noext, nocp.
Jury scale: FPS level [(30.0, 4), (20.0, 3), (10.0, 2), (0.0, 1)]; latency points (p95 below) [(40.0, 'full'), (60.0, 'partial'), (inf, 'none')].
