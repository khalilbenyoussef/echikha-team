# FINAL (A2: UW-Aug) vs base (A0), yolo26n

Seeds: base [0], final [0].

| Metric | base mean | final mean | gain (pts) | Welch p |
|---|---|---|---|---|
| val mAP50-95 (choice) | 0.6249 | 0.5994 | -2.5 | needs >= 2 seeds on both sides |
| test mAP50-95 | 0.6195 | 0.6060 | -1.4 | needs >= 2 seeds on both sides |
| test mAP50 | 0.8818 | 0.8614 | -2.0 | needs >= 2 seeds on both sides |
| test recall | 0.6920 | 0.6876 | -0.4 | needs >= 2 seeds on both sides |

Per-class AP50-95 change (pts, test; unchanged classes omitted, all in final_vs_base.json): animal_fish -5.1, can_metal -3.7, bottle_glass -2.1, animal_etc -1.7, bag_plastic -1.4, bottle_plastic -0.7, animal_urchin -0.6, rope_fiber -0.5, animal_sponge -0.4, animal_shells -0.1, tire_rubber -0.1, net_plastic +0.1
WARNING: test mAP50 degraded by more than 1 pt.
