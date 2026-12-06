| Model | Abl. | Technique | Seeds | val mAP50-95 | mAP50-95 | mAP50 | Recall | Unseen mAP50-95 | Δ val | Δ mAP50-95 | Δ mAP50 | Δ Recall | Δ Unseen | Nano p95 (ms) | Flag (drop > 1 pt vs A0) | Classes moved > 1 pt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo26n | A0 | base | 0,1,2 | 0.621 ± 0.003 | 0.621 ± 0.002 | 0.876 ± 0.006 | 0.696 ± 0.005 | 0.608 ± 0.002 | ref | ref | ref | ref | ref | 59.1 | ok | - |
| yolo26n | A1 | UW-Enh | 0 | 0.598 | 0.609 | 0.857 | 0.692 | 0.594 | -2.3 | -1.3 | -1.9 | -0.4 | -1.5 | - | DROP -1.9 pt | animal_fish -6.9, animal_shells -2.8, can_metal -1.9, animal_sponge -1.7, animal_etc -1.7 |
| yolo26n | A2 | UW-Aug | 0 | 0.599 | 0.606 | 0.861 | 0.688 | 0.598 | -2.2 | -1.5 | -1.5 | -0.9 | -1.0 | 59.1 | DROP -1.5 pt | animal_fish -6.2, bottle_glass -2.4, can_metal -2.4, rope_fiber -2.1, bag_plastic -1.8, animal_etc -1.4, animal_urchin -1.2, tire_rubber -1.0, net_plastic +1.6 |
| yolo26n | A3 | UW-Aug + UW-Enh | - | - | - | - | - | - | - | - | - | - | - | - | not run in the 50-epoch protocol; see notebook 04 augenh_s0: val 0.578 / test 0.589 (25 epochs) | - |

Ablation, common evaluator; mean ± std over seeds when > 1. Δ = config minus A0 of the same model, in mAP points (x100). Choose on VAL; the test columns are reported only. Nano p95: the row's own engine on the board, else the base engine of the same architecture and pre-processing.
A0 base (dataset A, default Ultralytics augmentation), A1 + UW-Enh (red compensation + gray-world + CLAHE, common/underwater.py, on every train/val/test image and on the board), A2 + UW-Aug (physics-based underwater degradation + blur / low contrast on training images, common/uw_aug.py, from teammate's notebook 04), A3 UW-Aug + UW-Enh, noext = A0 trained without the Seaclear (external) images, nocp = A0 trained without the copy-paste images.
Not run yet: yolo26n noext, yolo26n nocp.
