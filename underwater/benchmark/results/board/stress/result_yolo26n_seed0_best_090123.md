# yolo26n_seed0_best on Linux-4.9.253-tegra-aarch64-with-glibc2.27

- Date 2026-12-06 08:50; engine ultralytics 8.4.227 / yolo26n_seed0_best.engine; input 640 x 640
- Power mode: not reported
- Model size 9.4 MB
- RAM: system used 929 MB before loading, 3742 MB while running; process peak 2796 MB
- Temperature: 42.0 C before, 61.0 C after

| | mean ms | p50 ms | p95 ms |
|---|---|---|---|
| model only | 48.48 | 48.31 | 50.25 |
| whole pipeline | 62.19 | 61.79 | 64.06 |

**FPS (whole pipeline): 16.08** over 200 images

On-board sensor (INA3221 on-board sensor, board input): 5.9 W during the speed run, 0.3669 J per image

## Stress test, 10.0 minutes, 9652 images

| after s | FPS | p95 ms | temperature C | clocks / throttle flags |
|---|---|---|---|---|
| 30 | 16.28 | 63.42 | 45.0 | cpu_mhz=1479, gpu_mhz=921, sensor_watts=5.96 |
| 60 | 16.17 | 63.57 | 46.5 | cpu_mhz=1479, gpu_mhz=921, sensor_watts=5.94 |
| 90 | 16.27 | 63.72 | 48.0 | cpu_mhz=1479, gpu_mhz=921, sensor_watts=6.02 |
| 120 | 16.28 | 63.49 | 49.5 | cpu_mhz=1479, gpu_mhz=921, sensor_watts=6.02 |
| 151 | 16.21 | 63.7 | 50.5 | cpu_mhz=1479, gpu_mhz=921, sensor_watts=5.94 |
| 181 | 16.22 | 63.49 | 51.5 | cpu_mhz=1479, gpu_mhz=921, sensor_watts=5.97 |
| 211 | 16.21 | 63.62 | 53.0 | cpu_mhz=1479, gpu_mhz=921, sensor_watts=5.94 |
| 241 | 16.22 | 63.49 | 53.5 | cpu_mhz=1479, gpu_mhz=921, sensor_watts=5.93 |
| 271 | 16.22 | 63.67 | 54.5 | cpu_mhz=1479, gpu_mhz=921, sensor_watts=6.03 |
| 302 | 16.18 | 63.97 | 55.5 | cpu_mhz=1479, gpu_mhz=921, sensor_watts=5.99 |
| 332 | 16.18 | 63.73 | 56.5 | cpu_mhz=1479, gpu_mhz=921, sensor_watts=6.08 |
| 362 | 16.19 | 63.81 | 56.5 | cpu_mhz=1479, gpu_mhz=921, sensor_watts=6.05 |
| 392 | 16.21 | 63.67 | 57.5 | cpu_mhz=1479, gpu_mhz=921, sensor_watts=6.09 |
| 423 | 16.2 | 63.58 | 58.5 | cpu_mhz=1479, gpu_mhz=921, sensor_watts=6.02 |
| 453 | 16.21 | 63.42 | 59.0 | cpu_mhz=1479, gpu_mhz=921, sensor_watts=6.12 |
| 483 | 16.2 | 63.85 | 59.5 | cpu_mhz=1479, gpu_mhz=921, sensor_watts=6.13 |
| 513 | 16.21 | 63.73 | 60.0 | cpu_mhz=1479, gpu_mhz=921, sensor_watts=6.14 |
| 544 | 16.21 | 63.74 | 60.5 | cpu_mhz=1479, gpu_mhz=921, sensor_watts=6.18 |
| 574 | 16.19 | 63.76 | 61.0 | cpu_mhz=1479, gpu_mhz=921, sensor_watts=6.16 |
| 600 | 16.19 | 63.78 | 61.5 | cpu_mhz=1479, gpu_mhz=921, sensor_watts=6.1 |
