# FINAL (A1: UW-Enh) vs base (A0), yolo26n

Seeds: base [0], final [0].

| Metric | base mean | final mean | gain (pts) | Welch p |
|---|---|---|---|---|
| val mAP50-95 (choice) | 0.6249 | 0.5984 | -2.6 | needs >= 2 seeds on both sides |
| test mAP50-95 | 0.6195 | 0.6085 | -1.1 | needs >= 2 seeds on both sides |
| test mAP50 | 0.8818 | 0.8569 | -2.5 | needs >= 2 seeds on both sides |
| test recall | 0.6920 | 0.6918 | -0.0 | needs >= 2 seeds on both sides |

Per-class AP50-95 change (pts, test; unchanged classes omitted, all in final_vs_base.json): animal_fish -5.9, can_metal -3.2, animal_shells -2.2, animal_etc -2.0, animal_sponge -1.4, net_plastic -1.2, animal_urchin -0.3, bottle_plastic -0.2, bag_plastic +0.6, tire_rubber +0.9, rope_fiber +1.7
WARNING: test mAP50 degraded by more than 1 pt.
