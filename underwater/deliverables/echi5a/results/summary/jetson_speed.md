# Jetson speed by architecture

| Engine | Source | Params (M) | GFLOPs | Nano FPS e2e | Nano p95 (ms) | J/image | FPS/W | FPS level | FPS pts | Latency pts | Jury pts |
|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo26n_seed0_best | benchmark run (yolo26n) | 2.39 | 5.3 | 17.2 | 59.3 | 0.375 | 2.67 | 2 | 4 | 2 | 6/10 |
| yolo11n_seed0_best | benchmark run (yolo11n) | 2.60 | 6.4 | 15.9 | 65.3 | 0.400 | 2.50 | 2 | 4 | 2 | 6/10 |
| yolo26n_seed0_best (+uw) | speed of yolo26n_A1 (same architecture, + uw pre-processing) | 2.39 | 5.3 | 12.7 | 80.4 | 0.449 | 2.23 | 3 | 2 | 2 | 4/10 |
| yolo12n_C_default_s0 | teammate's YOLOv12n study, arm C (separate pipeline, results/teammate_yolo12n/) | 2.57 | 6.4 | 9.3 | 109.2 | 0.694 | 1.44 | 3 | 2 | 1 | 3/10 |

Jetson Nano B01, TensorRT 8.2 FP16, 640x640, batch 1, end-to-end (pre-process + inference + NMS), latest measurement per engine. Energy: J/image and FPS/W from POM_5V_IN (5.717 W), POM_5V_IN (6.36 W), POM_5V_IN (6.432 W), POM_5V_IN (6.439 W).
Board-only engines have no benchmark run json: their accuracy is not comparable with benchmark_table.md.
**Sustained 10-min** (yolo26n_seed0_best, board_bench.py stress test, 9652 images): FPS 16.3 → 16.2 (first → last 30-s window; 16.08 overall), p95 63.4 to 64.0 ms, temperature 42.0 → 61.5 °C, CPU 1479 MHz / GPU 921 MHz throughout, no throttling, RAM 929 MB before → 3742 MB while running (process peak 2796 MB), on-board sensor 5.9 to 6.2 W. board_bench.py times its own pipeline (16.08 FPS, p95 64.06 ms in its 200-image speed run), so compare it with itself over time, not with the bench_jetson.py rows above.
Jury scale (official, embedded GPU category, end-to-end at 640): FPS level 1 >= 30 FPS = 6 pts, level 2 15-30 = 4 pts, level 3 5-15 = 2 pts, level 4 < 5 = 1 pt; p95 < 40 ms = 4 pts, 40-100 ms = 2 pts, > 100 ms = 1 pt; Jury pts = FPS pts + latency pts (max 10).
