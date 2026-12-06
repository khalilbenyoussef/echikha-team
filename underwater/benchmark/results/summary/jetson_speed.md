# Jetson speed by architecture

| Engine | Source | Params (M) | GFLOPs | Nano FPS e2e | Nano p95 (ms) | J/image | FPS/W | FPS level | FPS pts | Latency pts | Jury pts |
|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo26n_seed0_best | benchmark run (yolo26n) | 2.39 | 5.3 | 17.2 | 59.1 | 0.363 | 2.75 | 2 | 4 | 2 | 6/10 |
| yolo11n_seed0_best | benchmark run (yolo11n) | 2.60 | 6.4 | 16.0 | 63.7 | 0.408 | 2.45 | 2 | 4 | 2 | 6/10 |
| yolo12n_C_default_s0 | teammate's YOLOv12n study, arm C (separate pipeline, results/teammate_yolo12n/) | 2.57 | 6.4 | 8.9 | 124.5 | 0.729 | 1.37 | 3 | 2 | 1 | 3/10 |

Jetson Nano B01, TensorRT 8.2 FP16, 640x640, batch 1, end-to-end (pre-process + inference + NMS), latest measurement per engine. Energy: J/image and FPS/W from POM_5V_IN (6.26 W), POM_5V_IN (6.499 W), POM_5V_IN (6.529 W).
Board-only engines have no benchmark run json: their accuracy is not comparable with benchmark_table.md.
Jury scale (official, embedded GPU category, end-to-end at 640): FPS level 1 >= 30 FPS = 6 pts, level 2 15-30 = 4 pts, level 3 5-15 = 2 pts, level 4 < 5 = 1 pt; p95 < 40 ms = 4 pts, 40-100 ms = 2 pts, > 100 ms = 1 pt; Jury pts = FPS pts + latency pts (max 10).
