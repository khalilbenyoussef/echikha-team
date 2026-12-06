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
- `config.json` -> `model`: put your trained `.onnx` (640, YOLO12/11). The stand-in model finds nothing at the
  normal threshold of 0.25, so the demo is empty until you do this.
- Internet is needed for the map, the 3D library and the water depth. Without depth data the quote says ASSUMED.
- TomTom map: create `config.local.json` containing `{"tomtom_key": "..."}`. It is not committed. The key is
  visible to signed-in users in the browser, so restrict it in the TomTom console. Without it: OpenStreetMap.

## Real and simulated
Real: the detector and its boxes, the underwater test frames (those with no near-copy in training), the water depth
estimate. Simulated: drones, positions, battery, radio link; frames are not from the mapped place. Prices, speeds and
costs are assumptions in `config.json`.

## Limits
Local demo. Plain HTTP: with `--host 0.0.0.0` passwords cross the network unencrypted, so use only a private network.
Sessions are lost on restart. Not for controlling real vehicles.

## Tests
    python test_planner.py
    ..\data_local\venv\Scripts\python.exe test_server.py

## Hardware prototype layer
`server.py` also accepts live telemetry and detections from the prototype (ESP32 + Jetson bridge, or the simulator)
when started with the environment variable `DEVICE_KEY` set; the map then shows a "Prototype" layer and panel.
Commands, wiring and the device API: `../prototype/README.md`.
