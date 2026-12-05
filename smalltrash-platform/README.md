# SmallTrash-Net: drone mission control

**GREENATHON 1.0 · ENSIT, challenge "SmallTrash-Net"**

A web platform to plan, fly and monitor a beach-cleaning drone. The drone scans a zone with a lawnmower
pattern, detects small trash with our YOLO model (7 classes), and puts every item on a map with its photo,
class, size and GPS position.

**The flight never depends on the network.** When the 4G link drops, the drone keeps flying and buffers
everything on board. When the link comes back, it delivers every detection **exactly once**.

The repo includes a **drone simulator** that behaves like the future Jetson Nano agent. It is the same
program in simulator mode, and it speaks the same [MQTT contract](docs/mqtt.md). The real drone replaces it
without any change to the backend.

![Live mission after a connection loss: the amber dashed track was recorded offline and the amber-ringed markers arrived late](docs/screenshots/04-reconnected-late-data.png)

## Architecture

```mermaid
flowchart LR
    subgraph browser["Browser"]
        UI["React + Leaflet UI<br/>plan · live · detections · history"]
    end

    subgraph stack["docker compose up"]
        NGX["frontend<br/>nginx :8080"]
        API["backend<br/>FastAPI + MQTT service"]
        DB[("PostgreSQL 16<br/>+ PostGIS")]
        S3[("MinIO<br/>detection images")]
        MQ{{"Mosquitto 2<br/>per-client auth + ACL"}}
        SIM["drone-sim<br/>drone_agent, SIMULATED=true"]
    end

    JET["Jetson Nano<br/>drone_agent + ArduPilot + camera"]

    UI -->|"REST /api · WebSocket /ws"| NGX
    UI -->|"photos /s3"| NGX
    NGX --> API
    NGX --> S3
    API <-->|SQL| DB
    API -->|presigned URLs| S3
    API <-->|MQTT| MQ
    MQ <-->|MQTT| SIM
    SIM -->|"PUT image (presigned)"| S3
    JET -.->|"MQTT over TLS :8883<br/>(replaces drone-sim)"| MQ
```

| Topic | Direction | QoS | Purpose |
|---|---|---|---|
| `drones/{id}/mission` | cloud → drone | 1, retained | polygon + waypoints + altitude/speed/overlap |
| `drones/{id}/cmd` | cloud → drone | 1 | start / pause / resume / return_home / abort |
| `drones/{id}/telemetry` | drone → cloud | 0, 2 Hz | position, heading, battery, progress, mode |
| `drones/{id}/detections` | drone → cloud | 1 | one trash item: class, confidence, GPS, size, image key, `late` |
| `drones/{id}/status` | drone → cloud | 1, retained, **Last Will** | online / offline / flying / done |
| `drones/{id}/ack` | drone → cloud | 1 | answers to missions and commands |
| `drones/{id}/track` | drone → cloud | 1 | telemetry recorded offline (gzip + base64 batch) |

The full payload reference is in [docs/mqtt.md](docs/mqtt.md).

## Quick start

**You need:**
- Docker Desktop (Compose v2)
- about 6 GB of free disk space for the images
- the hackathon folder layout below. The simulator mounts the dataset and the model from the parent folder:

```
hachathon/
├── data/Data/valid/images, labels    real drone tiles (the simulated camera)
├── out/best.pt, best.onnx            YOLO weights
└── smalltrash-platform/              this repository
```

```bash
cd smalltrash-platform
cp .env.example .env          # then change every "change-me" secret
docker compose up --build     # first build ≈ 5 min
```

Open **http://localhost:8080**. The demo mission "Mahdia beach - demo" is already seeded, and `drone-01`
(the simulator) shows **ONLINE** in the sidebar.

| Service | URL / port (defaults; override in `.env`) | Published on |
|---|---|---|
| Web UI (nginx: SPA + `/api` + `/ws` + `/s3` proxy) | http://localhost:8080 (`UI_PORT`) | all interfaces |
| REST API + Swagger UI | http://localhost:8000/api/docs (`API_HOST_PORT`) | 127.0.0.1 |
| MQTT (plain, dev) | `localhost:1883` (`MQTT_HOST_PORT`) | 127.0.0.1 |
| MQTT over TLS | `:8883` (`MQTTS_HOST_PORT`), only once [certificates](broker/certs/README.md) exist | all interfaces |
| PostgreSQL + PostGIS | `localhost:55432` (`POSTGRES_HOST_PORT`) | 127.0.0.1 |
| MinIO S3 API / console | http://localhost:9000, http://localhost:9001 | 127.0.0.1 |

If a port is already taken, for example by a local Postgres, an Oracle listener on 8080 or a local
Mosquitto, set another one in `.env`, e.g. `UI_PORT=8088`.

### Detector

The simulator's camera returns real drone tiles from `data/Data/valid/images`. With `DETECTOR=auto`, it
tries these in order and uses the first one that works:
1. ultralytics `best.pt` (GPU if available)
2. onnxruntime `best.onnx` (CPU, the default in the simulator image)
3. the dataset's **ground-truth labels**

`out/best.pt` is currently the 2-epoch smoke-test model, and it labels almost everything "Plastic".
**Until the fully trained model replaces it, set `DETECTOR=gt` in `.env`** so the demo shows realistic
classes and positions. The screenshots below were taken that way, so their confidence shows 100 %.

Two other options:
- To run `best.pt` itself in the container, set `WITH_ULTRALYTICS=true`. It adds about 1.5 GB of torch CPU.
- To use the GPU, run the agent on the host instead; see [drone_agent/README.md](drone_agent/README.md).

## What you can do

| Page | Features |
|---|---|
| **Plan mission** | Draw a polygon or rectangle on an OSM or Esri satellite map, or load the Mahdia demo zone. Set altitude (10–60 m), speed and side overlap. **Plan mission** computes the lawnmower path and shows distance, time, area and battery. **Send to drone** |
| **Live mission** | Drone icon with its heading, flown track (dashed amber where recorded offline), progress bar, battery, mode, altitude. Connection badge: *ONLINE* / *OFFLINE – drone continuing mission · last seen X s ago*. Start / Pause / Resume / Return home / Abort, with confirmation. **Simulate connection loss 30 s**. Trash markers colored by class: click one for its photo, class, confidence, size, GPS, time and the *received late (offline)* tag. Heatmap layer. Per-class counts and the duplicates-ignored counter |
| **Detections** | Filter by mission, class, minimum confidence or "late only". Map and sortable table with photos. **CSV** and **GeoJSON** export (the current filters apply) |
| **Mission history** | One card per mission: zone thumbnail, duration, distance flown, area covered (% of the zone), trash per class, late items and duplicates |

### Screenshots (taken during a real simulated mission, `scripts/screenshots.py`)

| | |
|---|---|
| ![plan](docs/screenshots/01-plan-mission.png) Plan: Mahdia beach, 4 lines, 1.25 km, 3 min, 12 % battery | ![live](docs/screenshots/02-live-mission.png) Live: trash appears while the drone flies |
| ![offline](docs/screenshots/03-connection-lost.png) Link lost: the Last Will turns the badge red, and the drone continues | ![late](docs/screenshots/04-reconnected-late-data.png) Reconnected: offline track + late detections arrive, 3 duplicates ignored |
| ![popup](docs/screenshots/05-detection-popup.png) Detection popup with photo and "received late" | ![heat](docs/screenshots/06-heatmap.png) Heatmap |
| ![done](docs/screenshots/07-mission-done.png) Mission done: duration, distance flown, 100 % coverage | ![history](docs/screenshots/08-history.png) Mission history |
| ![table](docs/screenshots/09-detections-table.png) Detections table, filters and export | |

## How it works

### Coverage planner ([backend/app/planner.py](backend/app/planner.py))

1. Project the polygon to its local **UTM zone** with pyproj. All geometry is done in metres.
2. Rotate it so the sweep lines run **parallel to its longest edge**. This gives fewer turns on a long, thin beach.
3. Compute the camera footprint and the line spacing:
   - footprint = `2 · alt · tan(HFOV/2)` (HFOV 68.9°)
   - spacing = `footprint · (1 − overlap)`
4. Centre `n = ⌈height / spacing⌉` lines on the polygon. Each line covers the part of its strip that lies inside the polygon. This also handles concave shapes.
5. Alternate the line directions (boustrophedon), rotate back, and convert to WGS84.
6. Estimate distance, time and battery with the same energy model as the drone. A warning appears above 80 % battery.

### Offline robustness (end to end)

```
capture → SQLite outbox (seq, id, payload, sent=0) → sender thread → MQTT QoS1 → broker → backend
                                         ↑ sent=1 only on PUBACK           INSERT … ON CONFLICT (id) DO NOTHING
```

- **The drone never needs the cloud to fly.** The mission is stored on board before the ack. The flight
  loop never waits on the network. If the link is lost, the drone continues the mission.
- **Every detection has a UUID made on board and a gap-free `seq`.** On a disconnection, unacknowledged rows
  are sent again in order. The backend ignores duplicates by `id` and counts them, so the result is
  *at least once* from the drone and **exactly once** in the database.
- **The broker's Last Will marks the drone offline at once.** The UI keeps the last known position and shows
  "last seen X s ago".
- **Telemetry recorded offline goes back as one gzip `track` batch** and is drawn as a dashed amber line.
  Detections created offline carry `late=true`.
- **Images are queued on board** and uploaded via a presigned URL before their detection is published.
- **Failsafes:**
  - link lost → continue
  - battery < 20 % → return to launch
  - geofence (zone + 50 m) breached → return to launch

### Two ways to test an outage

1. **UI button "Simulate connection loss 30 s"**, or `POST /api/drones/drone-01/simulate/network-loss`.
   The simulator drops its TCP connection without saying goodbye, so the broker fires the Last Will. It
   refuses to reconnect for 30 s. A real drone (`SIMULATED=false`) refuses this command.
2. **Stop the broker:** `docker compose stop broker`, wait, then `docker compose start broker`.

## Tests

```bash
# backend: planner, idempotent insert on a real PostGIS, rig telemetry fields, Alembic migrations (24 tests)
docker compose run --rm --no-deps backend pytest -q

# drone agent: outbox, PUBACK-gated delivery, replay, geometry, failsafes, sim, ESP32 rig (52 tests)
cd drone_agent && pip install -r requirements.txt pytest && pytest -q

# end to end against the running stack (needs Python + requests + the docker CLI), ≈ 3 min
pip install pytest requests
pytest tests/e2e -s
```

The **e2e test** flies a real mission on the simulator:
1. plan → send → wait for the ack → start
2. kill the network for 20 s in the middle of the survey
3. check that the drone went offline through its Last Will and kept flying (progress increased while offline)
4. after the reconnection and the end of the mission, check that **every detection is in the database
   exactly once**: unique ids, contiguous `seq`, the same `seq` set as the drone's on-board outbox, and the
   `late` flags matching the detections created offline
5. check that the offline track batch arrived and coverage is above 90 %

Latest run (default detector chain, onnxruntime):

```
mission 4bf9766d-…: 3 lines, 554.1 m, est 80.1 s
offline after 0.6 s (Last Will), progress 0.13, 1 detections so far
back online after 20.7 s, progress 0.13 -> 0.40
backend: 5 detections (2 late), 1 duplicates ignored, 10 track points recovered from the offline batch, coverage 100.0%
drone outbox: {'n': 5, 'sent': 5, 'offline': 2}
1 passed in 126.27s
```

### Screenshots

The screenshot script needs the stack running and Edge or Chrome installed. It flies a whole mission, about 4 minutes:

```bash
pip install playwright
python scripts/screenshots.py --url http://127.0.0.1:8080 --channel msedge
```

## 3-minute jury demo

Before you start:
- `docker compose up -d`
- open http://localhost:8080
- `DETECTOR=gt` in `.env`
- optional: `SIM_SPEEDUP=1.5` so the flight fits comfortably in the slot

| Time | Do | Say |
|---|---|---|
| 0:00 | **Plan mission** → *Load demo zone: Mahdia beach*. Move the altitude slider | "An operator draws the beach. The backend computes a lawnmower path in metres, parallel to the shoreline. Spacing comes from altitude, camera field of view and overlap." |
| 0:25 | **Plan mission**, then show distance / time / battery. **Send to drone** | "The mission goes to the drone over MQTT, retained, so the drone gets it even if it connects later. The drone stores it on board and acknowledges." |
| 0:45 | **Start**. Trash markers appear. Click one | "Every 15 m the drone takes a frame and runs YOLO. It converts the bounding box into GPS using altitude, heading and the camera model. The photo goes to S3 through a presigned URL." |
| 1:15 | **Simulate connection loss 30 s** | "4G on a beach is unreliable. The broker's Last Will flags the drone offline at once. Look: OFFLINE, drone continuing mission, last seen 8 s ago. The drone keeps flying and buffers everything in SQLite." |
| 1:50 | Reconnection: amber dashed track, amber-ringed markers, event log, *duplicates ignored* | "The link is back. Everything recorded offline arrives, in order, flagged late. The drone resent a few messages it wasn't sure about. The backend ignored them, because every detection has a unique id. Exactly once, and our e2e test proves it." |
| 2:15 | **Heatmap**, then **Detections**: filter on Plastic, export GeoJSON | "Cleanup teams get a heatmap and an export they can load into any GIS." |
| 2:35 | Mission **done** summary, then **Mission history** | "Per-mission summary: trash per class, area covered, duration." |
| 2:50 | Show the `drone_agent/` folder | "The simulator *is* the Jetson agent. On the drone we only switch to MAVSDK for ArduPilot and to the real camera. The backend doesn't change." |

## Run the drone agent outside Docker / on the Jetson

See **[drone_agent/README.md](drone_agent/README.md)** for:
- running on a PC with the GPU
- the full list of environment variables
- Jetson Nano: JetPack 4, Python 3.8 Docker image, CSI camera, MAVSDK-Python + ArduPilot over serial, TensorRT

Short version, from the platform root, with the containerised simulator stopped:

```bash
docker compose stop drone-sim
PYTHONPATH=drone_agent MQTT_HOST=127.0.0.1 MQTT_PASSWORD=<DRONE_MQTT_PASSWORD> \
  API_URL=http://127.0.0.1:8000 DRONE_TOKEN=<DRONE_HTTP_TOKEN> S3_UPLOAD_BASE=http://127.0.0.1:8080/s3 \
  python -m agent
```

## Security

- **MQTT:**
  - Anonymous access is disabled. Each client has its own username and password; the password file is
    hashed by the broker at start-up from `.env`.
  - The ACL restricts each drone to `drones/<its id>/...`. For example, drone-01 can only read its own
    `mission` and `cmd` and write its own telemetry, detections, status, ack and track.
  - Port 1883 is bound to localhost. Remote drones use **TLS on 8883**; see [broker/certs/README.md](broker/certs/README.md).
- **Images:**
  - Drones upload through short-lived presigned PUT URLs. They first authenticate to the backend with a
    per-drone bearer token, and the object key must start with their id.
  - Browsers read images through presigned GET URLs, served via the same-origin `/s3` proxy.
- **Secrets:**
  - All secrets live in `.env`, which is gitignored. `.env.example` contains only placeholders.
  - `docker-compose.yml` has *dev-only* fallback values so that `docker compose up` works without a `.env`.
    **Always set real values before you expose the platform.**
- **Not done yet:** the REST API and UI have no user login. Put the platform behind a VPN or a reverse proxy
  with authentication when it leaves the hackathon network.

### Adding drones

- In `docker-compose.yml`, extend the `x-mqtt-drones` list (`drone-01:pass1,drone-02:pass2`) and `DRONE_TOKENS`
  (`drone-01:tok1,drone-02:tok2`).
- Then run `docker compose up -d broker backend`. New drones appear in the UI immediately.
- The ACL needs no change, because it uses `%u` patterns.

## Repository layout

```
broker/        mosquitto.conf, ACL, entrypoint (password hashing, optional TLS), certs/README.md
backend/       FastAPI: planner, MQTT ingest (idempotent), REST, WebSocket, PostGIS models, MinIO, seed, tests
drone_agent/   simulator = Jetson agent: MQTT link, SQLite outbox, sender, detector chain, sim/MAVSDK flight, tests
frontend/      React + Vite + TypeScript + Tailwind + react-leaflet (+ leaflet-draw, leaflet.heat), nginx
tests/e2e/     end-to-end outage test
scripts/       screenshots.py (Playwright)
docs/          mqtt.md (contract), screenshots/
```

## Notes and limitations

- **MinIO image:** the `minio/minio` images are no longer published on Docker Hub or quay.io, so the stack
  uses `cgr.dev/chainguard/minio` (upstream MinIO server, non-root). Any S3-compatible store works:
  set `S3_ENDPOINT` and the keys.
- **MAVSDK is a stub.** `MavsdkFlight` follows the MAVSDK-Python API but has not flown yet. Validate it in
  ArduPilot SITL first (command in the agent README). A ready-made SITL compose profile (optional bonus) is
  **not** included.
- **Small objects:** the model sees each dataset tile at 640 px. On a real 4K frame, use tiled inference
  (SAHI) or a TensorRT model at a higher `imgsz`, otherwise small trash will be missed.
- **Battery model:** the battery estimate (1,500 s endurance, climb, descent and turn penalties) is shared
  by the planner and the simulator. Calibrate it with real flight logs.
