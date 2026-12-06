# Jetson speed by architecture

| Engine | Source | Params (M) | GFLOPs | Nano FPS e2e | Nano p95 (ms) | J/image | FPS/W | FPS level | FPS pts | Latency pts | Jury pts |
|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo26n_seed0_best | benchmark run (yolo26n) | 2.39 | 5.3 | 17.0 | 60.5 | 0.381 | 2.62 | 2 | 4 | 2 | 6/10 |
| yolo11n_seed0_best | benchmark run (yolo11n) | 2.60 | 6.4 | 15.9 | 65.0 | 0.406 | 2.46 | 2 | 4 | 2 | 6/10 |
| yolo12n_C_default_s0 | teammate's YOLOv12n study, arm C (separate pipeline, results/teammate_yolo12n/) | 2.57 | 6.4 | 9.2 | 110.6 | 0.713 | 1.40 | 3 | 2 | 1 | 3/10 |

Jetson Nano B01, TensorRT 8.2 FP16, 640x640, batch 1, end-to-end (pre-process + inference + NMS), latest measurement per engine. Energy: J/image and FPS/W from POM_5V_IN (6.465 W), POM_5V_IN (6.495 W), POM_5V_IN (6.57 W).
Board-only engines have no benchmark run json: their accuracy is not comparable with benchmark_table.md.
Jury scale (official, embedded GPU category, end-to-end at 640): FPS level 1 >= 30 FPS = 6 pts, level 2 15-30 = 4 pts, level 3 5-15 = 2 pts, level 4 < 5 = 1 pt; p95 < 40 ms = 4 pts, 40-100 ms = 2 pts, > 100 ms = 1 pt; Jury pts = FPS pts + latency pts (max 10).
