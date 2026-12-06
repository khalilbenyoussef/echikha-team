# FINAL (A2: UW-Aug) vs base (A0), yolo26n

Seeds: base [0, 1, 2], final [0].

| Metric | base mean | final mean | gain (pts) | Welch p |
|---|---|---|---|---|
| val mAP50-95 (choice) | 0.6212 | 0.5994 | -2.2 | needs >= 2 seeds on both sides |
| test mAP50-95 | 0.6213 | 0.6060 | -1.5 | needs >= 2 seeds on both sides |
| test mAP50 | 0.8764 | 0.8614 | -1.5 | needs >= 2 seeds on both sides |
| test recall | 0.6962 | 0.6876 | -0.9 | needs >= 2 seeds on both sides |

Per-class AP50-95 change (pts, test; unchanged classes omitted, all in final_vs_base.json): animal_fish -6.2, bottle_glass -2.4, can_metal -2.4, rope_fiber -2.1, bag_plastic -1.8, animal_etc -1.4, animal_urchin -1.2, tire_rubber -1.0, animal_sponge -0.8, animal_shells -0.6, bottle_plastic -0.2, net_plastic +1.6
WARNING: test mAP50 degraded by more than 1 pt.
