# RF-DETR Nano, seed 0: numbers from the Kaggle run log

**Status: copied by hand from the Kaggle run log.** The run (account 5, notebook `nb_rfdetr_nano`) wrote
`rfdetr_nano_seed0.json`, but then hung in the ONNX export. Kaggle does not let us download the version's Output until
the run ends, so `rfdetr_nano_results.zip` is not in `results/` yet, and `aggregate.py` does not show this row. Once the
zip can be downloaded, put it in `results/` and re-run `aggregate.py`: the row then comes from the json (with params,
GFLOPs and GPU latency) and replaces this page.

## Setup

- Same data as every benchmark run: Kaggle dataset `uw-prepared`, 640x640. Scored with the benchmark's evaluator
  (`common/coco_eval.py`, pycocotools, classes matched by name).
- RF-DETR Nano (Roboflow, DINOv2 backbone, DETR-style), seed 0, the family's recommended recipe (`nb_rfdetr_nano`).
- **16 epochs in 3 h 37 min.** Training was stopped by the 3.62 h time budget while it was still improving: the best EMA
  val mAP50-95 was 0.6375 at epoch 15. More epochs would probably score higher.

## Results (seed 0)

| Split | mAP50-95 | mAP50 | AR@100 |
|---|---|---|---|
| val | 0.637 | 0.893 | 0.729 |
| test | **0.647** | 0.906 | 0.730 |
| test_unseen | 0.640 | 0.894 | 0.725 |

Per-class test AP50-95:

| animal_etc | animal_fish | animal_shells | animal_sponge | animal_urchin | bag_plastic | bottle_glass | bottle_plastic | can_metal | net_plastic | rope_fiber | tire_rubber |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.646 | 0.359 | 0.502 | 0.710 | 0.523 | 0.774 | 0.652 | 0.718 | 0.621 | 0.724 | 0.673 | 0.862 |

The mean of the 12 per-class values is 0.647, matching the test mAP50-95.

For reference, with the same evaluator and test split (seed 0): YOLO26n A0 0.620, YOLO11n A0 0.615
(`../summary/benchmark_table.md`). RF-DETR Nano is the most accurate model of the benchmark so far (+2.7 pts test
mAP50-95 over YOLO26n), with one seed.

## Not deployable on the Jetson Nano

RF-DETR uses deformable attention (`GridSample`), which TensorRT 8.2 (JetPack 4.6, the Nano's last release) does
not support, and the ONNX export hung. Like D-FINE, it is compared on the Kaggle GPU only. The embedded pick stays
YOLO26n (see `../summary/jetson_speed.md`).
