# yolo12n.pt results

| arm | optimiser | seed | epochs | cut by time | val mAP50-95 | val mAP50 | test mAP50-95 | test mAP50 | test recall | held-out distortions val mAP50-95 | clean val mAP50-95 | clean test mAP50-95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | default | 0 | 50 | False | 0.6219 | 0.8807 | 0.5654 | 0.8090 | 0.7633 | 0.2286 | 0.6016 | 0.5386 |
| D | default | 0 | 50 | False | 0.6066 | 0.8666 | 0.5737 | 0.8166 | 0.7793 | 0.3559 | 0.5853 | 0.5466 |
| A | default | 1 | 50 | False | 0.6170 | 0.8726 | 0.5708 | 0.8056 | 0.7882 | 0.2052 | 0.5940 | 0.5452 |
| D | default | 1 | 50 | False | 0.6070 | 0.8609 | 0.5783 | 0.8294 | 0.7820 | 0.3587 | 0.5861 | 0.5552 |
| B | default | 0 | 50 | False | 0.6174 | 0.8781 | 0.5780 | 0.8329 | 0.7918 | 0.2439 | 0.5979 | 0.5563 |
| C | default | 0 | 50 | False | 0.6210 | 0.8763 | 0.5787 | 0.8241 | 0.7833 | 0.2550 | 0.6030 | 0.5484 |
| D | adamw_cos | 0 | 50 | False | 0.6001 | 0.8614 | 0.5609 | 0.8019 | 0.7465 | 0.3378 | 0.5796 | 0.5361 |

## Ablation (mean ± std over seeds; runs cut by the time limit are left out)

| arm | optimiser | seeds | val mAP50-95 | test mAP50-95 | clean val mAP50-95 | clean test mAP50-95 |
|---|---|---|---|---|---|---|
| A | default | 2 | 0.6194 ± 0.0035 | 0.5681 ± 0.0038 | 0.5978 ± 0.0054 | 0.5419 ± 0.0047 |
| B | default | 1 | 0.6174 (1 seed, spread unknown) | 0.5780 (1 seed, spread unknown) | 0.5979 (1 seed, spread unknown) | 0.5563 (1 seed, spread unknown) |
| C | default | 1 | 0.6210 (1 seed, spread unknown) | 0.5787 (1 seed, spread unknown) | 0.6030 (1 seed, spread unknown) | 0.5484 (1 seed, spread unknown) |
| D | adamw_cos | 1 | 0.6001 (1 seed, spread unknown) | 0.5609 (1 seed, spread unknown) | 0.5796 (1 seed, spread unknown) | 0.5361 (1 seed, spread unknown) |
| D | default | 2 | 0.6068 ± 0.0003 | 0.5760 ± 0.0033 | 0.5857 ± 0.0006 | 0.5509 ± 0.0061 |

Submission ids: Roboflow COCO export