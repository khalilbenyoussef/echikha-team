# Mission platform (demo)

    cd experiments\greenathon\mission_app
    ..\data_local\venv\Scripts\python.exe server.py

Open http://127.0.0.1:8080. The two accounts (`buyer`, `admin`) and their random passwords are written to
`data\accounts.txt` on first start. Delete `data\` to start over. Use two different browsers (or one normal and one
private window) to stay signed in as both.

## Demo script (about 90 s)
1. Buyer: click 4 corners at sea, choose 2 drones, "Get estimate", "Request this mission".
2. Admin: open the request, "Approve", then "Send coordinates and dispatch".
3. Admin: cameras show the model working; confirm or reject a doubtful detection.
4. Buyer: sees the findings report. Then show the Vehicle and (admin) Business tabs.

## Before the pitch
- `config.json` -> `model` points at our trained model (`yolo12n_C`). Change it only if another model is chosen.
- Internet is needed for the map, the 3D library and the water depth. Without depth data the quote says ASSUMED.
- TomTom map: create `config.local.json` containing `{"tomtom_key": "..."}`. It is not committed. The key is
  visible to signed-in users in the browser, so restrict it in the TomTom console. Without it: OpenStreetMap.

## Learning from the operator (admin, "Learning" tab)
Not RLHF: human-verified continual learning (`feedback.py` states the four rules). Judge every box of a frame, then say
whether an object is missing. "Export training set" writes only fully checked frames to `data/feedback_set/`.
**The demo frames are test images and are never exported.** For real footage, point `frames` at it and set
`frames_are_new_footage` to true. Retraining is not automatic: a person runs `python retrain.py --weights best.pt --train-dir <original balanced train> --val-dir <frozen clean val> --device 0`
(needs at least 30 verified frames; refuses any frame identical to a validation image; mixes the original set back in; freezes the backbone;
scores the current and the new weights on the frozen clean validation set; applies the gate; replaces nothing by itself).
Only the plumbing has been tested (tiny CPU run: the gate rejected a worse candidate). **No real retraining has been run**; do it on a GPU with real footage.

## Real and simulated
Real: the detector and its boxes, the underwater test frames (those with no near-copy in training), the water depth
estimate. Simulated: drones, positions, battery, radio link; frames are not from the mapped place. Prices, speeds and
costs are assumptions in `config.json`.

## Limits
Local demo. Plain HTTP: with `--host 0.0.0.0` passwords cross the network unencrypted, so use only a private network.
Sessions are lost on restart. Not for controlling real vehicles.

## Tests
    python test_planner.py
    python test_feedback.py
    ..\data_local\venv\Scripts\python.exe test_server.py
