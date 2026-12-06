# Drone agent (`drone_agent/`)

This is the program that runs on the drone. With the default settings it is a **realistic simulator**:

- it flies with simple kinematics
- it captures real drone tiles from the dataset
- it runs your YOLO model on them

On the Jetson Nano, the same code drives real hardware. Only environment variables change:

- **`FLIGHT=rig` — the jury prototype.** An ESP32 + u-blox NEO-7M GPS + battery divider
  ([firmware](../../archive/drone_version/firmware/esp32_gps_bridge/README.md)) is plugged into the Jetson over USB, with a USB webcam.
  An operator carries the rig along the planned lines and the agent tells them where to walk.
- **`FLIGHT=mavsdk` — the future drone.** The Jetson talks to an ArduPilot flight controller.

The backend sees no difference, because every mode speaks the [MQTT contract](../docs/mqtt.md).

```
agent/
  core.py         main loop: mission → ack → fly → capture → detect → outbox
  link.py         MQTT (paho v2): persistent session, keepalive 15 s, Last Will, reconnect with backoff
  outbox.py       SQLite outbox: detections + telemetry, PUBACK-gated "sent" flag, gap-free seq
  sender.py       publishes the outbox in order; offline telemetry goes out as one gzip "track" batch
  uploader.py     presigned-URL image upload (asks the backend, then PUTs straight to MinIO/S3)
  camera.py       DatasetCamera (simulator) | OpenCVCamera (USB webcam over V4L2, or a GStreamer pipeline)
  detector.py     TensorRT best.engine → best.pt → onnxruntime best.onnx → ground-truth labels (automatic fallback)
  battery.py      pack voltage → state of charge (LiPo curve per cell, or the drone model's own curve)
  esp32.py        ESP32 GPS bridge: JSON-line parser, fix tracking, serial link with auto-reconnect
  geo.py          GSD, bounding box → GPS, geofence
  failsafe.py     link lost → continue · battery < 20 % → RTL · geofence breach (polygon + 50 m) → RTL
  mission.py      mission validation + on-board mission store (survives reboot)
  flight/base.py  FlightController interface
  flight/sim.py   SimFlight: kinematics, battery model, RTL/landing
  flight/rig.py   RigFlight: operator-guided mission from the ESP32 stream (FLIGHT=rig)
  flight/mavsdk_flight.py  MavsdkFlight: ArduPilot via MAVSDK-Python (stub, see below)
  tools/fake_esp32.py      a fake ESP32 bridge on a TCP port, to run and test the rig without hardware
```

**The flight never depends on the link.**
- The mission is stored on board before the drone sends its ack.
- The flight loop never waits on MQTT.
- Every detection and telemetry point is written to SQLite first, then sent when the link allows.

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `DRONE_ID` | `drone-01` | drone id, MQTT client id and username (the broker ACL relies on it) |
| `MQTT_HOST` / `MQTT_PORT` | `localhost` / `1883` | broker address |
| `MQTT_USERNAME` | = `DRONE_ID` | |
| `MQTT_PASSWORD` | | the drone's broker password (`DRONE_MQTT_PASSWORD` in `.env`) |
| `MQTT_TLS` / `MQTT_CA_CERT` | `false` / | TLS on 8883, CA certificate path (see [broker/certs](../broker/certs/README.md)) |
| `MQTT_KEEPALIVE` | `15` | seconds |
| `API_URL` | `http://localhost:8000` | backend base URL, used only to get presigned upload URLs |
| `DRONE_TOKEN` | | bearer token for `/api/drones/{id}/uploads` (`DRONE_HTTP_TOKEN` in `.env`) |
| `S3_UPLOAD_BASE` | | set it when MinIO is reachable only through the UI proxy, e.g. `http://server:8080/s3` |
| `DATA_DIR` | `./agent_data` | SQLite outbox, mission store, queued image crops |
| `SIMULATED` | `true` | `true` accepts the `sim_network_loss` demo command. **Set `false` on a real drone** |
| `DEMO_KILL_SWITCH` | `false` | also accept `sim_network_loss` when `SIMULATED=false` (jury demo on the rig only) |
| `FLIGHT` | `sim` | `sim`, `rig` (ESP32 + operator) or `mavsdk` (ArduPilot) |
| `MAVSDK_ADDRESS` | `serial:///dev/ttyTHS1:921600` | MAVSDK connection string (SITL: `udp://:14540`) |
| `SERIAL_PORT` / `SERIAL_BAUD` | `/dev/ttyUSB0` / `115200` | rig: the ESP32's USB serial port (`COM5` on Windows, `socket://127.0.0.1:7777` for the fake bridge) |
| `ARRIVE_RADIUS_M` | `4` | rig: a waypoint counts as reached within this distance (consumer GPS is ±2–3 m) |
| `BATTERY_CELLS` | `3` | rig: cells in series, for voltage → %. A drone model sent with the mission overrides it |
| `RIG_MOCK_FOLLOW` | `false` | rig: make the ESP32's `MOCK` walker follow the mission (indoor demo, no sky view) |
| `RIG_WALK_SPEED` | `1.4` | rig: speed of the mock walker, m/s |
| `CAMERA` | `dataset` | `dataset` (simulator) or `opencv` |
| `CAMERA_SOURCE` | `0` | `opencv`: `/dev/video0`, a device index, or a GStreamer pipeline |
| `CAMERA_WIDTH` / `CAMERA_HEIGHT` | `1280` / `720` | `opencv`: frame size asked from a V4L2 webcam |
| `CAMERA_HFOV_DEG` | `0` | horizontal field of view; when set, it replaces `SENSOR_WIDTH_MM` / `FOCAL_MM` |
| `CAMERA_HEIGHT_M` | `1.5` | rig: camera height above the ground (the drone uses its altitude instead) |
| `DATASET_DIR` | `../data/Data/valid` | folder with `images/` (and `labels/` for the ground-truth fallback) |
| `MODEL_PATH` / `ONNX_PATH` | `../archive/drone_version/out/best.pt` / `../archive/drone_version/out/best.onnx` | detector weights. A `.engine` path falls back to the `.pt` next to it |
| `DETECTOR` | `auto` | `auto` (ultralytics → onnx → ground truth), `ultralytics`, `onnx` or `gt` |
| `CONF_THRESHOLD` | `0.25` | |
| `CAPTURE_EVERY_M` | `15` | one frame every N metres along the survey lines |
| `CAPTURE_EVERY_S` | `0` | also one frame every N seconds while surveying (`0` = off); whichever comes first |
| `SENSOR_WIDTH_MM` / `FOCAL_MM` | `6.17` / `4.5` | camera geometry for GSD and box → GPS |
| `FRAME_WIDTH_PX` / `FRAME_HEIGHT_PX` | `3840` / `2160` | virtual frame of the simulator (a real camera uses its actual frame size) |
| `TELEMETRY_HZ` | `2` | |
| `HOME_LAT` / `HOME_LON` | Mahdia beach | simulator take-off point. The simulator moves home next to the mission when the mission is more than 2 km away |
| `BATTERY_RTL_PCT` | `20` | return-to-launch threshold |
| `GEOFENCE_BUFFER_M` | `50` | geofence = mission polygon + buffer |
| `SIM_SPEEDUP` | `1` | simulator only: run the flight faster than real time |
| `SIM_BATTERY_START` | `100` | simulator only: charge of the pack fitted before each take-off. Try `30` to watch the battery failsafe |
| `SIM_DUPLICATE_ON_RECONNECT` | `0` | simulator only: re-send the last N detections after a reconnection to show the backend's de-duplication |
| `LOG_LEVEL` | `INFO` | |

## Run the simulator outside Docker (PC)

The broker allows **one connection per drone id**, so stop the containerised simulator first:

```bash
docker compose stop drone-sim
```

Then run the agent from the **platform root**, so the default paths `../data/Data/valid` and
`../archive/drone_version/out/best.pt` resolve to the hackathon folder:

```bash
python -m venv .venv-agent && . .venv-agent/bin/activate    # Windows: .venv-agent\Scripts\activate
pip install -r drone_agent/requirements.txt onnxruntime      # or: ultralytics (best.pt, uses the GPU when available)

export PYTHONPATH=drone_agent
export MQTT_HOST=127.0.0.1 MQTT_PORT=1883 MQTT_PASSWORD=<DRONE_MQTT_PASSWORD>
export API_URL=http://127.0.0.1:8000 DRONE_TOKEN=<DRONE_HTTP_TOKEN>
export S3_UPLOAD_BASE=http://127.0.0.1:8080/s3                # the presigned host "minio:9000" only resolves inside Docker
export SIM_DUPLICATE_ON_RECONNECT=3
python -m agent
```

In PowerShell, set each variable with `$env:NAME="value"`. Use the ports from your `.env` if you changed
`MQTT_HOST_PORT`, `API_HOST_PORT` or `UI_PORT`.

When you are done, restart the containerised simulator with `docker compose start drone-sim`.

### Tests

```bash
cd drone_agent && pip install pytest && pytest -q
```

The 52 tests cover:
- outbox ordering
- PUBACK-gated delivery
- replay after reconnection
- offline track batches
- box → GPS geometry
- failsafes
- simulator kinematics and the battery swap before each take-off
- the rig: voltage → state of charge, the ESP32 line parser (including garbage), fix loss and expiry,
  serial reconnection after an unplug, path projection, waypoint arrival, pause/resume/return/abort,
  operator instructions, and a full mission walked by the fake bridge's mock GPS over a real socket

### Test a link outage without the UI button

The UI button "Simulate connection loss 30 s" sends `sim_network_loss`. Only a simulator obeys it.
To cut the link for real, stop the broker:

```bash
docker compose stop broker      # the drone keeps flying and fills its outbox (late=true)
docker compose start broker     # it reconnects, sends the offline track batch, then the queued detections in order
```

When you stop the broker cleanly, the broker cannot publish the Last Will, so the UI shows the drone as
offline because no telemetry arrives ("last seen X s ago").

## Prototype rig: ESP32 GPS bridge + Jetson Nano + USB webcam (`FLIGHT=rig`)

For the jury, the "drone" is a rig carried by an operator. It has the same brain as the real drone:

```
NEO-7M GPS ──UART──► ESP32 ──USB serial, JSON lines──► Jetson Nano ◄──USB── webcam
battery ──divider──►   │  ◄──BEEP / LED / MOCK commands──    │
                    buzzer, LED                              └──Wi-Fi──► laptop: broker 1884, UI 8088
```

- **Wiring, parts, flashing and the serial protocol** are in the
  [firmware README](../../archive/drone_version/firmware/esp32_gps_bridge/README.md).
- **Position.** It comes from the ESP32's `gps` lines (5 Hz). Lines without a 2D/3D fix never move the
  position, but the fix type, satellite count and HDOP are still reported in telemetry. When the bridge goes
  silent for more than 5 s, the agent reports "no fix" and keeps reconnecting.
- **Heading.** It comes from the compass when one is fitted. Otherwise it is the course over ground when
  walking faster than 0.5 m/s, else unknown (`null`).
- **Battery.** The ESP32 measures the pack voltage. The agent converts it to % with the LiPo curve for
  `BATTERY_CELLS` cells, or with the drone model's own curve when the mission carries one. Below
  `BATTERY_RTL_PCT`, the operator is told to return to the start.
- **Mission.** Progress is the operator's position projected onto the planned path, and it never decreases.
  A waypoint counts as reached within `ARRIVE_RADIUS_M`, or when the operator walks past the end of a line
  while staying close to it. The agent never skips a waypoint.
- **Operator instructions.** The agent sends text such as "survey line 2: walk to its end - 32 m, bearing 270° (W)"
  in telemetry (`instruction`). The Live page shows it in a banner with an arrow. Pause, resume and RTL from
  the UI become "Paused - stay where you are" and "return to start - ...".
- **Captures.** One frame every `CAPTURE_EVERY_M` metres or `CAPTURE_EVERY_S` seconds while on a survey
  line, only with a GPS fix.
- **Detections.** Each detection makes the ESP32 beep for 150 ms and blink its LED. The trash is geotagged
  from the camera height (`CAMERA_HEIGHT_M`) and field of view (`CAMERA_HFOV_DEG`). When the heading is
  unknown, the box cannot be rotated into the world, so the trash is geotagged at the rig's position.

### Try it on a PC without hardware (fake bridge)

`agent.tools.fake_esp32` speaks the same protocol as the firmware on a TCP port. pyserial opens it as
`socket://`. Its `MOCK` walker follows the mission, just like the real ESP32's mock mode. Run it from the
platform root:

```bash
docker compose stop drone-sim                         # one connection per drone id
export PYTHONPATH=drone_agent
python -m agent.tools.fake_esp32 --port 7777 &        # --fix: a standing 3D fix at --lat/--lon (default: Mahdia beach)

export FLIGHT=rig SERIAL_PORT=socket://127.0.0.1:7777 RIG_MOCK_FOLLOW=true RIG_WALK_SPEED=8
export CAMERA=dataset DETECTOR=gt SIMULATED=false DEMO_KILL_SWITCH=true
export MQTT_HOST=127.0.0.1 MQTT_PORT=1884 MQTT_PASSWORD=<DRONE_MQTT_PASSWORD>   # the LAN listener, as the Jetson uses it
export API_URL=http://127.0.0.1:8000 DRONE_TOKEN=<DRONE_HTTP_TOKEN> S3_UPLOAD_BASE=http://127.0.0.1:8088/s3
python -m agent
```

Plan a small mission in the UI and send it. The Live page shows the operator banner, the GPS chip and
"MOCK GPS". The fake walker walks the lines at 8 m/s, and the mission ends with `done`.

### Run on the Jetson Nano

The agent targets **JetPack 4.6.x (L4T r32.7, Ubuntu 18.04)**. The system Python there is 3.6, so the
agent runs in Ultralytics' JetPack 4 image, which provides:
- **Python 3.8**
- CUDA-enabled PyTorch and TensorRT
- ultralytics
- OpenCV with V4L2 and GStreamer

The code is kept Python 3.8 compatible (`from __future__ import annotations`, no `match`, no 3.9+ APIs).

**1. Build the image on the Jetson.**

```bash
cd drone_agent
docker build -f Dockerfile.jetson -t smalltrash-agent:jetson .
```

The image defaults are the rig: `SIMULATED=false`, `FLIGHT=rig`, `SERIAL_PORT=/dev/ttyUSB0`, `CAMERA=opencv`,
`CAMERA_SOURCE=/dev/video0` at 1280×720, `CAMERA_HFOV_DEG=60`, `CAMERA_HEIGHT_M=1.5`, `DETECTOR=auto`,
`MODEL_PATH=/models/best.engine`, `CAPTURE_EVERY_M=3`, `CAPTURE_EVERY_S=2` and `DATA_DIR=/data`.

**2. Copy the model, then export the TensorRT engine on the Nano.** An engine only runs on the GPU and
TensorRT version it was built with, so build it on the Jetson itself. It takes about 10 minutes.

```bash
sudo mkdir -p /opt/smalltrash/{data,models}
sudo cp best.pt /opt/smalltrash/models/            # the YOLO26 weights from training
docker run --rm --runtime nvidia -v /opt/smalltrash/models:/models -w /models \
  smalltrash-agent:jetson yolo export model=best.pt format=engine half=True imgsz=640 opset=12
ls /opt/smalltrash/models                          # best.pt  best.onnx  best.engine
```

If the engine is missing or fails to load, `DETECTOR=auto` falls back to `best.pt` and then to `best.onnx`.
The log says which one is used.

**3. Find the ports.** Plug in the ESP32 and the webcam:

```bash
ls /dev/ttyUSB* /dev/ttyACM*       # CP2102/CH340 boards: /dev/ttyUSB0; native-USB boards: /dev/ttyACM0
v4l2-ctl --list-devices            # the webcam: /dev/video0
```

**4. Connect to the laptop over Wi-Fi or a phone hotspot.** Put the Jetson and the laptop on the same network.

- **Laptop IP.** On the laptop, run `ipconfig` and read the Wi-Fi adapter's IPv4 address, e.g. `192.168.43.10`.
- **Broker.** It listens for the LAN on port **1884** (`MQTT_LAN_PORT` in `.env`), with a password. The
  plain port 1883 stays on `127.0.0.1`.
- **API and images.** They go through the UI port **8088** (`UI_PORT`): nginx proxies `/api` and `/s3`.
- **Windows firewall.** Allow both ports once, from an administrator PowerShell:
  ```powershell
  New-NetFirewallRule -DisplayName "SmallTrash MQTT LAN" -Direction Inbound -Protocol TCP -LocalPort 1884 -Action Allow -Profile Private
  New-NetFirewallRule -DisplayName "SmallTrash UI" -Direction Inbound -Protocol TCP -LocalPort 8088 -Action Allow -Profile Private
  ```
  Set the Wi-Fi network to *Private* in Windows settings, or add `Public` to `-Profile`.
- **Check from the Jetson:** `nc -zv 192.168.43.10 1884 && curl -s http://192.168.43.10:8088/api/health`.

**5. Run it.**

```bash
cp jetson.env.example jetson.env      # fill in DRONE_ID, MQTT_PASSWORD, DRONE_TOKEN and the laptop IP
docker run -d --name smalltrash-agent --restart unless-stopped \
  --runtime nvidia --network host \
  --device /dev/ttyUSB0 --device /dev/video0 \
  --env-file jetson.env \
  -v /opt/smalltrash/data:/data \
  -v /opt/smalltrash/models:/models:ro \
  smalltrash-agent:jetson
docker logs -f smalltrash-agent
```

The log shows the ESP32 connection and boot line, the detector that was loaded, and the MQTT connection.

- **The data volume must persist.** `/opt/smalltrash/data` holds the outbox and the mission store. After a
  reboot mid-mission, unsent detections are still there, and the mission comes back *paused* so the operator
  can resume it.
- **Indoor demo.** Without a sky view, set `RIG_MOCK_FOLLOW=true` in `jetson.env`. The ESP32's mock walker
  then walks the planned lines at `RIG_WALK_SPEED`, and the lines carry `mock:true`, which the Live page shows
  as "MOCK GPS". You can also start it by hand on the bridge with `MOCK ON <lat> <lon>`.
- **Camera geometry.** `CAMERA_HFOV_DEG` is about 60° for a Logitech C270 and 70° for a C920. Hold the
  camera `CAMERA_HEIGHT_M` above the ground, looking straight down. Wrong values give wrong trash positions.
- **A different TLS setup.** For a server on the internet, use `MQTT_PORT=8883 MQTT_TLS=true
  MQTT_CA_CERT=/certs/ca.crt` and mount the CA with `-v /opt/smalltrash/certs:/certs:ro` (see
  [broker/certs](../broker/certs/README.md)).

### Later: the real drone (CSI camera + flight controller)

The same image flies the drone with `FLIGHT=mavsdk` (see below). Replace the rig settings with:

```bash
  --device /dev/ttyTHS1 -v /tmp/argus_socket:/tmp/argus_socket \
  -e FLIGHT=mavsdk -e CAMERA_HFOV_DEG=0 -e SENSOR_WIDTH_MM=3.68 -e FOCAL_MM=3.04 \
  -e CAMERA_SOURCE='nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM),width=3280,height=2464,framerate=10/1 ! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink drop=1 max-buffers=1'
```

The example values are for an IMX219 CSI camera. Set `DEMO_KILL_SWITCH=false` on a real drone.

### Without Docker (bare JetPack)

Install a Python 3.8 environment, for example with `deadsnakes` or `conda`. Then add the Jetson PyTorch
wheel from NVIDIA, `pip install ultralytics`, and `pip install -r requirements.txt -r requirements-jetson.txt`.
Run `python3 -m agent` with the same variables. A systemd unit with `Restart=always` keeps it running.
Add your user to the `dialout` and `video` groups so the agent can open `/dev/ttyUSB0` and `/dev/video0`.

## ArduPilot over MAVSDK-Python

`FLIGHT=mavsdk` selects `agent/flight/mavsdk_flight.py`. It has the same interface as `SimFlight`, so the
rest of the agent (outbox, failsafe, MQTT) is unchanged:

| Agent call | MAVSDK |
|---|---|
| `start()` | connect, wait for GPS + home position, start the telemetry watchers |
| `upload_mission(waypoints, altitude_m, speed_ms)` | `mission.upload_mission(MissionPlan([...MissionItem...]))` |
| `start_mission()` | `action.arm()` + `mission.start_mission()` |
| `pause()` / `resume()` | `mission.pause_mission()` / `mission.start_mission()` |
| `return_home()` | `action.return_to_launch()` |
| `land()` (abort) | `action.land()` |
| `state()` | cached `telemetry.position/heading/velocity_ned/battery/flight_mode/in_air` + `mission.mission_progress` |

**Wiring:** connect the Jetson UART `/dev/ttyTHS1` (pins 8/10) to the flight controller's TELEM2. On the
flight controller, set `SERIAL2_PROTOCOL=2` (MAVLink2) and `SERIAL2_BAUD=921`. The default connection string
is `serial:///dev/ttyTHS1:921600`. The `mavsdk` pip package ships `mavsdk_server` for aarch64.

**Status: stub.** It is written against the MAVSDK-Python API but not yet flown. Before the first real
flight, test it in **ArduPilot SITL**:

```bash
sim_vehicle.py -v ArduCopter --console --map -l 35.50795,11.05905,0,0 --out=udp:127.0.0.1:14540
FLIGHT=mavsdk MAVSDK_ADDRESS=udp://:14540 SIMULATED=true python -m agent
```

Safety on the real vehicle:
- **Configure ArduPilot's own failsafes as well:** battery (`BATT_FS_*`), RC loss, and the fence
  (`FENCE_ENABLE`, `FENCE_TYPE`, `FENCE_RADIUS`). The agent's failsafes are a second layer, not a replacement.
- **Keep a pilot with an RC transmitter able to take over** at all times.
