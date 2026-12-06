# Hardware prototype: live position, attitude and detections on the platform map

    ESP32-S3 (NEO-6M GPS + MPU6050) --USB serial, JSON 5 Hz--> Jetson Nano (webcam + YOLO26n TensorRT)
        --HTTP 1 Hz telemetry + each detection--> platform (mission_app) --> map, "Prototype" layer

The simulator (`sim_device.py`) replaces the ESP32 and the webcam on the laptop: same JSON, same endpoint, marked
**SIM** on the map. Real hardware is marked **HARDWARE**; without a GPS fix the map says **NO FIX** (never faked).

## Pitch commands

**a) Laptop demo (no hardware).** PowerShell. The server window prints the LAN URL for the Jetson. Port 8090,
because 8080 is taken on this laptop. If Windows Firewall asks, allow Python on private networks.

```powershell
cd C:\Users\benyo\Downloads\hachathon\gooba
$env:DEVICE_KEY = ..\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(18))"
"DEVICE_KEY for the Jetson: $env:DEVICE_KEY"
Start-Process ..\.venv\Scripts\python.exe -ArgumentList "mission_app\server.py","--host","0.0.0.0","--port","8090"
Start-Sleep 4; Get-Content mission_app\data\accounts.txt; Start-Process "http://127.0.0.1:8090"
..\.venv\Scripts\python.exe prototype\sim_device.py --server http://127.0.0.1:8090
```

Sign in with an account from `accounts.txt`. The map jumps to the demo site near Bizerte. Click a coloured dot for
the class, confidence and thumbnail. Ctrl+C stops the simulator; the server keeps running in its own window.

**b) Jetson + webcam (+ ESP32 if plugged in).** Keep the laptop server from (a) running (stop only the simulator).
`run_bridge.sh` finds the ESP32 and the webcam itself; without the ESP32 it uses simulated GPS/IMU (SIM badge).

```bash
# 1) laptop PowerShell, once:  ssh <user>@<jetson-ip> mkdir -p smalltrash/prototype
#    scp gooba\prototype\jetson_bridge.py gooba\prototype\devicelink.py gooba\prototype\run_bridge.sh <user>@<jetson-ip>:smalltrash/prototype/
# 2) on the Jetson:
export DEVICE_KEY='<the DEVICE_KEY printed on the laptop>'
export SERVER='http://<laptop LAN IP printed by the server>:8090'
bash ~/smalltrash/prototype/run_bridge.sh
```

**c) Flash the ESP32-S3.** Laptop PowerShell, board on USB. Keep it still for 2 s after reset (gyro calibration).

```powershell
cd C:\Users\benyo\Downloads\hachathon\gooba\prototype\esp32_telemetry
& "$env:USERPROFILE\.platformio\penv\Scripts\pio.exe" run -t upload
& "$env:USERPROFILE\.platformio\penv\Scripts\pio.exe" device monitor
```

Wiring and the serial test are in `esp32_telemetry/README.md`.

## If something goes wrong
| Symptom | Cause |
|---|---|
| `HTTP 401` / `403` in the simulator or bridge | `DEVICE_KEY` differs from the server's (or is empty) |
| `HTTP 404 Device input is off` | the server was started without `DEVICE_KEY` in its environment |
| Jetson: `NOT reachable` / timed out | wrong laptop IP, different Wi-Fi, or Windows Firewall blocked Python |
| `403 Unknown host` | server not started with `--host 0.0.0.0` |
| NO FIX on the map | normal indoors: the NEO-6M needs open sky; the position shown is the demo site |
| `gps_rx` stays 0 in the serial monitor | GPS TX/RX swapped or not powered |

## Device API (for reference)
`POST /api/device/telemetry` and `POST /api/device/detection`, headers `X-Device-Key: <DEVICE_KEY>`, `X-App: 1`,
`Content-Type: application/json`; body at most 100 kB. Unknown fields are dropped; numbers are clamped.

- telemetry: `device_id, t, lat, lon, fix, sats, hdop, speed_ms, heading_deg, roll_deg, pitch_deg, yaw_deg, temp_c,
  fps, source ("sim" | "hw"), camera ("webcam" | "frames" | "none", optional)`
- detection: `device_id, t, lat, lon, cls (one of the 12 classes), conf, bbox [x, y, w, h] in frame pixels,
  heading_deg?, fix?, image_jpeg_b64? (JPEG <= 60 kB)`

Signed-in users read `GET /api/device/state` (latest telemetry, track of the last 500 fixes, last 200 detections per
device) and `GET /image/device/<id>` (thumbnails). Everything is in memory and is lost when the server restarts.

## What was checked
- Laptop: `mission_app/test_server.py` (key missing/wrong/off, bad payloads, state); the simulator end to end against
  a local server with `yolo26n_seed0.onnx`; the bridge with the `.pt` through Ultralytics, frames mode, simulated GPS
  and a missing serial port (NO FIX path).
- Firmware: compiles with PlatformIO in both modes (serial only, and Wi-Fi with a placeholder `secrets.h`).
- **Not yet run on real hardware:** the bridge on the Nano (engine, webcam, serial) and the firmware with the sensors.
