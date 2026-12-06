| Model | Abl. | Technique | Seeds | val mAP50-95 | mAP50-95 | mAP50 | Recall | Unseen mAP50-95 | Δ val | Δ mAP50-95 | Δ mAP50 | Δ Recall | Δ Unseen | Nano p95 (ms) | Flag (drop > 1 pt vs A0) | Classes moved > 1 pt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo26n | A0 | base | 0 | 0.625 | 0.620 | 0.882 | 0.692 | 0.607 | ref | ref | ref | ref | ref | 59.1 | ok | - |
| yolo26n | A1 | UW-Enh | 0 | 0.598 | 0.609 | 0.857 | 0.692 | 0.594 | -2.7 | -1.1 | -2.5 | -0.0 | -1.3 | - | DROP -2.5 pt | animal_fish -5.9, can_metal -3.2, animal_shells -2.2, animal_etc -2.0, animal_sponge -1.4, net_plastic -1.2, rope_fiber +1.7 |
| yolo26n | A2 | UW-Aug | 0 | 0.599 | 0.606 | 0.861 | 0.688 | 0.598 | -2.5 | -1.4 | -2.0 | -0.4 | -0.9 | 59.1 | DROP -2.0 pt | animal_fish -5.1, can_metal -3.7, bottle_glass -2.1, animal_etc -1.7, bag_plastic -1.4 |
| yolo26n | A3 | UW-Aug + UW-Enh | - | - | - | - | - | - | - | - | - | - | - | - | not run in the 50-epoch protocol; see notebook 04 augenh_s0: val 0.578 / test 0.589 (25 epochs) | - |

Ablation, common evaluator; mean ± std over seeds when > 1. Δ = config minus A0 of the same model, in mAP points (x100). Choose on VAL; the test columns are reported only.
A0 base (dataset A, default Ultralytics augmentation), A1 + UW-Enh (red compensation + gray-world + CLAHE, common/underwater.py, on every train/val/test image and on the board), A2 + UW-Aug (physics-based underwater degradation + blur / low contrast on training images, common/uw_aug.py, from teammate's notebook 04), A3 UW-Aug + UW-Enh, noext = A0 trained without the Seaclear (external) images, nocp = A0 trained without the copy-paste images.
Not run yet: yolo26n noext, yolo26n nocp.
