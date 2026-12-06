# archive/: earlier drone version (not part of the submitted pipeline)

Our first SmallTrash-Net entry targeted a **beach-cleaning drone**: aerial tiles, 7 litter classes, a Jetson Nano on
board and a web mission platform. We then moved to the underwater track, and **the submitted work is in
`underwater/`** (see the root `README.md`). This folder keeps the drone version for reference only. Nothing in
`underwater/` or `gooba/` depends on it.

## `drone_version/`

| Path | What it is |
|---|---|
| `SmallTrash_Net_Kaggle.ipynb` | Kaggle training notebook of the drone version (YOLO26, tiling, sequence-level re-split, SAHI on stitched 4K frames, ONNX export) |
| `SmallTrash_Net_Kaggle.orig.ipynb` | the first version of that notebook |
| `make_smoketest.py` | builds `smoketest.ipynb` (60 images, 2 epochs) and `localtrain.ipynb` (full data) from the Kaggle notebook with local overrides |
| `smoketest.ipynb`, `localtrain.ipynb` | those local copies (the smoke test was executed on the laptop) |
| `predict_presence.py` | image-level "trash present?" scoring with the ONNX model |
| `yolo26n.pt` | Ultralytics YOLO26n pretrained weights used as the starting point |
| `out/` | smoke-test outputs: `REPORT.md` (dataset audit: the provided split leaks, 88 % of valid shares frames with train), `best.pt` / `best.onnx`, training curves, SAHI examples |
| `firmware/esp32_gps_bridge/` | ESP32 firmware of the hand-held prototype rig (NEO-7M GPS, battery voltage, compass, buzzer and LED, JSON lines to the Jetson over USB) |

**`out/best.pt` is a 2-epoch smoke-test model**, not a trained detector: it labels almost everything "Plastic".

## Mission platform of the drone version

`smalltrash-platform/` (the FastAPI + MQTT + React mission control and the drone / Jetson agent) belongs to this
version too. It is still at the repository root because Windows kept its folder locked during the move. Its model
paths (`docker-compose.yml`, `drone_agent/agent/config.py`) now point to `../archive/drone_version/out/`. Its
secrets (`.env`, `drone_agent/jetson.env`) are git-ignored and were never committed.

The teammate's underwater mission platform (simulation bonus) is a separate project in `gooba/mission_app/`.
