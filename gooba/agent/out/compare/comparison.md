# Python vs Rust

Laptop CPU (Intel64 Family 6 Model 154 Stepping 3, GenuineIntel), 4 threads, ONNX Runtime 1.20.1 (the same library file for both), 9 alternating rounds of 60 images. Median over rounds. NOT measured on the Jetson.

| measure | Python | Rust | Python / Rust | verdict (rule R1) |
|---|---|---|---|---|
| 640 px: decode | 8.8 ms | 7.0 ms | 1.27x | Rust lower |
| 640 px: pre | 5.0 ms | 2.6 ms | 1.94x | Rust lower |
| 640 px: infer | 56.3 ms | 60.2 ms | 0.93x | no clear difference |
| 640 px: post | 0.1 ms | 0.2 ms | 0.69x | Python lower |
| 640 px: total | 71.3 ms | 70.2 ms | 1.02x | no clear difference |
| 640 px: total p95 | 93.3 ms | 102.0 ms | 0.92x | no clear difference |
| 320 px: decode | 8.7 ms | 6.9 ms | 1.26x | no clear difference |
| 320 px: pre | 1.8 ms | 0.8 ms | 2.37x | Rust lower |
| 320 px: infer | 15.7 ms | 15.7 ms | 1.00x | no clear difference |
| 320 px: post | 0.1 ms | 0.1 ms | 1.42x | Rust lower |
| 320 px: total | 26.2 ms | 23.4 ms | 1.12x | no clear difference |
| 320 px: total p95 | 31.8 ms | 30.4 ms | 1.04x | no clear difference |
| 640 px, crowded (conf 0.001): decode | 8.8 ms | 7.2 ms | 1.23x | Rust lower |
| 640 px, crowded (conf 0.001): pre | 5.0 ms | 2.6 ms | 1.92x | Rust lower |
| 640 px, crowded (conf 0.001): infer | 57.7 ms | 57.3 ms | 1.01x | no clear difference |
| 640 px, crowded (conf 0.001): post | 1.3 ms | 0.3 ms | 4.25x | Rust lower |
| 640 px, crowded (conf 0.001): total | 72.8 ms | 66.8 ms | 1.09x | no clear difference |
| 640 px, crowded (conf 0.001): total p95 | 86.7 ms | 91.7 ms | 0.95x | no clear difference |
| cold start to first result | 662.6 ms | 240.7 ms | 2.75x | Rust lower |
| peak memory | 175.2 MB | 139.9 MB | 1.25x | Rust lower |
| agent analysis step | 157.8 ms | 38.1 ms | 4.14x | Rust lower |

## Rounds in which Rust's total was lower

- 640 px: 6 of 9 (Rust minus Python, median -2.3 ms, range -5.6 to +7.2)
- 320 px: 8 of 9 (Rust minus Python, median -2.7 ms, range -8.4 to +2.5)
- 640 px, crowded (conf 0.001): 6 of 9 (Rust minus Python, median -3.7 ms, range -30.2 to +6.5)
