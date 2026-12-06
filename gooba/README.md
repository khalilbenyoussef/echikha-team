# SmallTrash-Net underwater: YOLO12n pipeline, agent, mission platform and report

Everything is in this folder; nothing else in the repo was touched. State on **2026-12-06, about 02:45**.

## Read first: we have two pipelines
`underwater/` at the repo root is a separate benchmark. This folder is a second, independent one. **Only the last
submission counts**, so agree who uploads `<Team>_predictions.json`, and use **one** model in the report, on the boards
and in the pitch.

## Results (YOLO12n, mAP50-95)
| Variant | Seeds | val | test | test without near-copies |
|---|---|---|---|---|
| A: balanced baseline | 2 | 0.619 | 0.568 | 0.542 |
| B: + water colour cast | 1 | 0.617 | 0.578 | 0.556 |
| **C: + contrast and blur (chosen)** | 1 | 0.621 | 0.579 | 0.548 |
| D: + noise | 2 | 0.607 | 0.576 | 0.551 |
| D with AdamW + cosine | 1 | 0.600 | 0.561 | 0.536 |

- C was chosen on validation without near-copies. The gain over A is about 1 point and rests on one seed.
- D is much more robust on a synthetic distortion (0.357 against 0.217 for A).
- Video frames leak between splits (448/1065 val and 235/532 test have a near-twin in train), so full scores are optimistic.
- 2.59 M parameters, 7.54 GFLOPs, ONNX 10.6 MB. Chosen model: `data_local/kaggle_run1/out/weights/yolo12n_C_default_s0.onnx`.
- `data_local/kaggle_run1/out/TEAM_predictions.json`: predictions of C on test (482 of 532 images; the others are
  expected to be empty background). Image ids come from the Roboflow COCO export; **not yet scored against it**.

## Folders
| Folder | What | Run |
|---|---|---|
| `underwater/` | training notebook, extra-seed notebook, related work, board benchmark | notebooks on Kaggle (secret `ROBOFLOW_API_KEY`) |
| `underwater/board/` | speed, RAM, temperature, stress test, energy for Pi 5 and Jetson Nano B01 | see its README |
| `mission_app/` | buyer and admin web platform, simulated drones running the model | `python server.py`, accounts appear in `data/accounts.txt` |
| `agent/` | experiment agent (Python and Rust): ablation, Pareto, workflow diagram | see its README; needs the full dataset |
| `report/` | French report builder and deliverables packaging | `COMMANDS.md` |
| `data_local/` | our weights, results, and the test frames the platform uses (CC BY 4.0) | |

The platform needs `numpy`, `opencv-python` and `onnxruntime`, plus internet for map, water depth and 3D view.
`python test_server.py` runs its end-to-end test. All prices and vehicle costs in `config.json` are **our assumptions**.

## Verified, and not
- Verified on a laptop: board decoder on the full test set (0.573 against 0.579 on Kaggle); platform tests.
- The chosen model (C) and the baseline (A, seed 0) weights are here; the other ablation weights are not uploaded yet.
- Agent run on A and C: `agent/out_real/report.md` (laptop timings).
- **Never run on a board:** both the Jetson TensorRT path and the Raspberry Pi path. No board number exists yet.
- Paths to the full dataset (`data_local/underwater/`) are not included: download it from Roboflow if a script needs it.
- `report/package.py` and `build_report.py` expect Windows with Chrome.

## Still to do
1. Board measurements (Pi first), USB wattmeter reading, FP16 accuracy check.
2. Extra seeds: `underwater/underwater_seeds.ipynb` (A seed 2, C seeds 1-2, D seed 2, about 3.6 h).
3. Rebuild the report after the board measurements (`report/boards/`).
4. `report/team.json`: team name, members, school. The report PDF still has blanks.
5. Pitch (5 minutes) and a backup video of the demo.
