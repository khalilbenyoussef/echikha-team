# Final model weights

Ultralytics weights (`*_best.pt`, the best epoch on val) and their ONNX export (opset 12, 640x640, batch 1, static,
classic head with NMS after inference). Each pair was trained on Kaggle (2x T4, 50 epochs, batch 32) and copied
from its result zip in `underwater/benchmark/results/`. Scores are mAP50-95 with pycocotools.

| Files | Run | Config | val | test |
|---|---|---|---|---|
| `yolo26n_seed0_best.pt`, `yolo26n_seed0.onnx` | yolo26n seed 0 | A0 base | 0.625 | 0.620 |
| `yolo26n_seed1_best.pt`, `yolo26n_seed1.onnx` | yolo26n seed 1 | A0 base | 0.618 | 0.623 |
| `yolo26n_seed2_best.pt`, `yolo26n_seed2.onnx` | yolo26n seed 2 | A0 base | 0.620 | 0.622 |
| `yolo26n_A1_seed0_best.pt`, `yolo26n_A1_seed0.onnx` | yolo26n A1 seed 0 | + UW-Enh (correct the images with `benchmark/src/common/underwater.py` first) | 0.598 | 0.609 |
| `yolo26n_A2_seed0_best.pt`, `yolo26n_A2_seed0.onnx` | yolo26n A2 seed 0 | + UW-Aug (training only) | 0.599 | 0.606 |
| `yolo11n_seed0_best.pt`, `yolo11n_seed0.onnx` | yolo11n seed 0 | A0 base | 0.629 | 0.615 |

- **YOLO26n seed 0 is the board and submission model.** Over seeds 0, 1 and 2, YOLO26n A0 scores val 0.621 ± 0.003
  and test 0.621 ± 0.002.
- **TensorRT engines are not included.** An engine is tied to the board and to its TensorRT version, so build it on
  the Jetson Nano from the `.pt`, following `underwater/jetson/SETUP_JETSON.md` (`build_engines.sh`).
