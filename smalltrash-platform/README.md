# SmallTrash-Net: drone mission control

**GREENATHON 1.0 · ENSIT, challenge "SmallTrash-Net"**

A web platform to plan, fly and monitor a beach-cleaning drone. The drone scans a zone with a lawnmower
pattern, detects small trash with our YOLO model (7 classes), and puts every item on a map with its photo,
class, size and GPS position.

**The flight never depends on the network.** When the 4G link drops, the drone keeps flying and buffers
everything on board. When the link comes back, it delivers every detection **exactly once**.

**Before a flight, the platform checks the battery.** Each drone type has an energy model; the plan page says
live whether the zone fits the drone's current charge (green / orange / red), how much of it fits, and how to
split it into sorties. Missions can be **scheduled** (once, daily, weekly) and the model **calibrates itself**
from the voltages of every finished flight.

**Accounts and fleets.** Customers sign in, claim their drones with a serial number + claim code and only ever
see their own drones, missions and detections. Admins manage users, drone models and the whole fleet; each
drone gets its own MQTT account, created live in the broker.

One program, [`drone_agent/`](drone_agent/README.md), runs in three modes and speaks the same
[MQTT contract](docs/mqtt.md):
- **simulator** (in Docker): a simulated multirotor with the drone model's battery,
- **jury prototype rig**: ESP32 + GPS + battery sensing → Jetson Nano + USB webcam, carried by an operator,
- **real drone**: Jetson Nano + ArduPilot (MAVSDK) + camera.

Swapping one for another needs no change to the backend.

![Live mission after a connection loss: the amber dashed track was recorded offline and the amber-ringed markers arrived late](docs/screenshots/04-reconnected-late-data.png)

## Architecture

```mermaid
flowchart LR
    subgraph browser["Browser (signed in: customer or admin)"]
        UI["React + Leaflet UI<br/>plan + battery check · agenda · live · detections<br/>my drones · admin: users, models, fleet"]
    end

    subgraph stack["docker compose up"]
        NGX["frontend<br/>nginx :8080"]
        API["backend<br/>FastAPI + MQTT service<br/>auth · scheduler · energy model"]
        DB[("PostgreSQL 16<br/>+ PostGIS")]
        S3[("MinIO<br/>detection images")]
        MQ{{"Mosquitto 2<br/>per-drone accounts + ACL<br/>(dynamic security)"}}
        SIM["drone-sim<br/>drone_agent, SIMULATED=true"]
    end

    subgraph rig["Jury prototype rig (FLIGHT=rig)"]
        ESP["ESP32 + NEO-7M GPS<br/>battery divider, buzzer, LED"]
        JN["Jetson Nano<br/>drone_agent + YOLO"]
        CAM["USB webcam"]
        ESP -->|"USB serial, JSON lines 5 Hz"| JN
        CAM -->|V4L2| JN
    end

    JET["Real drone<br/>Jetson + ArduPilot (MAVSDK) + camera"]

    UI -->|"REST /api · WebSocket /ws"| NGX
    UI -->|"photos /s3"| NGX
    NGX --> API
    NGX --> S3
    API <-->|SQL| DB
    API -->|presigned URLs| S3
    API <-->|MQTT| MQ
    MQ <-->|MQTT| SIM
    SIM -->|"PUT image (presigned)"| S3
    JN -->|"MQTT (Wi-Fi / 4G hotspot)"| MQ
    JN -->|"PUT image (presigned)"| S3
    JET -.->|"MQTT over TLS :8883"| MQ
```

| Topic | Direction | QoS | Purpose |
|---|---|---|---|
| `drones/{id}/mission` | cloud → drone | 1, retained | polygon + waypoints + altitude/speed/overlap (+ optional `drone_model` energy block) |
| `drones/{id}/cmd` | cloud → drone | 1 | start / pause / resume / return_home / abort |
| `drones/{id}/telemetry` | drone → cloud | 0, 2 Hz | position, heading, battery, progress, mode (+ optional voltage, GPS fix, operator instruction) |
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

Open **http://localhost:8080** and sign in with `ADMIN_EMAIL` / `ADMIN_PASSWORD` from `.env` (the admin is
created at the first start; a demo customer too when `DEMO_CUSTOMER_EMAIL` is set). The demo mission
"Mahdia beach - demo" is seeded, and `drone-01` (the simulator) shows **ONLINE** in the sidebar.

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
| **Sign in** | E-mail + password. Customers see only their own fleet; admins see everything and get an *Administration* section |
| **Plan mission** | Draw a polygon or rectangle on an OSM or Esri satellite map, or load the Mahdia demo zone. Pick the drone, set altitude (10–60 m), speed and side overlap. A live **battery panel** (green / orange < 15 % margin / red) shows margin, battery at landing, duration and the largest area this charge can cover; when red, the % of the zone it covers, the split into sorties (waypoint ranges) and suggestions (fresh battery, higher altitude, less overlap, best speed). **Plan mission** computes the lawnmower path. **Send now** or **Schedule** (date, time, once / daily / weekly, until) |
| **Agenda** | Scheduled missions grouped by day, per-drone filter, upcoming / past, cancel. A missed flight shows its reason; the bell in the sidebar lists notifications (sent / missed) |
| **Live mission** | Drone icon with its heading, flown track (dashed amber where recorded offline), progress bar, battery, mode, altitude. Connection badge: *ONLINE* / *OFFLINE – drone continuing mission · last seen X s ago*. Start / Pause / Resume / Return home / Abort, with confirmation. **Simulate connection loss 30 s**. Trash markers colored by class: click one for its photo, class, confidence, size, GPS, time and the *received late (offline)* tag. Heatmap layer. Per-class counts and the duplicates-ignored counter |
| **Detections** | Filter by mission, class, minimum confidence or "late only". Map and sortable table with photos. **CSV** and **GeoJSON** export (the current filters apply) |
| **Mission history** | One card per mission: zone thumbnail, duration, distance flown, area covered (% of the zone), trash per class, late items and duplicates |
| **My drones** | Claim a drone (serial number + claim code from the admin), rename it, release it. Live status, battery, model |
| **Administration** | *Users* (create, role, disable, reset password) · *Drone models* (battery, power table, voltage curve, **energy calibration** list + reset) · *All drones* (register a drone: its MQTT account and claim code are created on the spot; assign owner, model, rotate credentials, disable) · *Fleet map* |

### Screenshots (taken during a real simulated mission, `scripts/screenshots.py`)

| | |
|---|---|
| ![plan](docs/screenshots/01-plan-mission.png) Plan: Mahdia beach, 4 lines, 1.25 km, 3 min, 12 % battery | ![live](docs/screenshots/02-live-mission.png) Live: trash appears while the drone flies |
| ![offline](docs/screenshots/03-connection-lost.png) Link lost: the Last Will turns the badge red, and the drone continues | ![late](docs/screenshots/04-reconnected-late-data.png) Reconnected: offline track + late detections arrive, 3 duplicates ignored |
| ![popup](docs/screenshots/05-detection-popup.png) Detection popup with photo and "received late" | ![heat](docs/screenshots/06-heatmap.png) Heatmap |
| ![done](docs/screenshots/07-mission-done.png) Mission done: duration, distance flown, 100 % coverage | ![history](docs/screenshots/08-history.png) Mission history |
| ![table](docs/screenshots/09-detections-table.png) Detections table, filters and export | |

Accounts, battery and scheduling (`scripts/screenshots.py --only-new`):

| | |
|---|---|
| ![login](docs/screenshots/10-login.png) Sign-in | ![my drones](docs/screenshots/11-my-drones.png) My drones |
| ![feasibility](docs/screenshots/12-plan-feasibility-schedule.png) Live battery check before sending, and the Schedule option | ![agenda](docs/screenshots/13-agenda.png) Agenda: a daily sweep |
| ![models](docs/screenshots/14-admin-models-calibration.png) Drone model + energy calibration (simulated S1 flight: predicted 6.3 Wh, measured 6.7 Wh) | ![admin drones](docs/screenshots/15-admin-drones.png) Fleet administration |

## How it works

### Coverage planner ([backend/app/planner.py](backend/app/planner.py))

1. Project the polygon to its local **UTM zone** with pyproj. All geometry is done in metres.
2. Rotate it so the sweep lines run **parallel to its longest edge**. This gives fewer turns on a long, thin beach.
3. Compute the camera footprint and the line spacing:
   - footprint = `2 · alt · tan(HFOV/2)` (HFOV 68.9°)
   - spacing = `footprint · (1 − overlap)`
4. Centre `n = ⌈height / spacing⌉` lines on the polygon. Each line covers the part of its strip that lies inside the polygon. This also handles concave shapes.
5. Alternate the line directions (boustrophedon), rotate back, and convert to WGS84.
6. Estimate distance, time and a rough battery %. The drone model's feasibility check (below) is the real battery answer.

### Battery feasibility ([backend/app/energy.py](backend/app/energy.py))

`POST /api/missions/feasibility {polygon, altitude_m, speed_ms, overlap, drone_id, battery: "current" | "full"}`

```
energy_needed    = take-off/climb + transit home → first waypoint + survey distance / speed × P_cruise(speed)
                   + turns × turn_s × hover power + transit back + landing           (all × correction factor)
energy_available = capacity_Ah × nominal_V × SoC × usable% − capacity_Ah × nominal_V × reserve%
```

- **SoC** comes from the drone's live pack voltage through the model's per-cell curve (else its reported %),
  or 100 % for "fresh battery". Home = the drone's position when it is within 5 km of the zone.
- **Answer:** feasible, margin %, battery % at landing, duration, max area coverable on this charge.
- **When it doesn't fit:** % of the zone the current charge covers, a greedy **split into sorties** at waypoints
  (each one take-off → transit → survey part → transit back → landing; the first on the current charge, the
  next on fresh packs), and suggestions recomputed with the real planner (higher altitude, less overlap,
  fresh battery, the speed with the lowest energy per metre).
- The **rig** model has no climb or landing cost and walks at 1.4 m/s: its need is the electronics' power
  (Jetson + webcam + ESP32) over the walking time.

### Scheduling ([backend/app/scheduler.py](backend/app/scheduler.py))

- A scheduled mission is a row with `status = scheduled`, `scheduled_at`, `repeat` (none / daily / weekly) and
  `repeat_until`. It survives restarts; the loop claims due rows with `SELECT … FOR UPDATE SKIP LOCKED`, so
  several backend instances are safe.
- **Booking** is refused when it overlaps another booking of the same drone (estimated duration + 10 min,
  repeats included) or when one fresh battery can't fly it.
- **At the time** the drone must be online, enabled, still yours, not busy, and the mission feasible on its
  current battery. Then the mission is published and `start` follows the drone's ack. Otherwise the occurrence
  is **missed** with the reason (e.g. "drone offline", "not enough battery: 10 Wh needed, 2 Wh available"),
  and the owner gets a notification (WebSocket toast + bell). A repeating mission books its next occurrence.

### Energy calibration ([backend/app/calibration.py](backend/app/calibration.py))

After every mission that ends `done`, the energy **measured** from the first and last airborne pack voltages
(through the model's curve) is stored next to the energy the model **predicted** for that mission. The model's
correction factor becomes the **median ratio of its last 10 flights**; admins see the list and can reset it.
The simulator draws exactly the model's power (take-off, cruise table at the current speed, hover, landing) and
reports a matching voltage, so calibration also works on simulated flights: acceleration and braking make the
simulated S1 draw about 7 % more than the straight-line prediction.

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
# backend: planner, idempotent insert on a real PostGIS, rig telemetry, migrations, accounts + ownership,
# battery feasibility, scheduling, energy calibration (40 tests)
docker compose run --rm --no-deps backend pytest -q

# drone agent: outbox, PUBACK-gated delivery, replay, geometry, failsafes, sim (model battery), ESP32 rig (53 tests)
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

The screenshot script needs the stack running and Edge or Chrome installed. It signs in with `ADMIN_EMAIL` /
`ADMIN_PASSWORD` (from `.env`), captures the account / battery / agenda pages, then flies a whole mission
(about 4 minutes; `--only-new` skips the flight):

```bash
pip install playwright
python scripts/screenshots.py --url http://127.0.0.1:8080 --channel msedge
```

## 4-minute jury demo

Before you start:
- `docker compose up -d`, open http://localhost:8080, signed out
- `DETECTOR=gt` in `.env`; optional `SIM_SPEEDUP=1.5`
- a second browser window signed in as the demo customer (optional)
- the rig (ESP32 + Jetson + webcam) on the table, powered, if you show it

| Time | Do | Say |
|---|---|---|
| 0:00 | **Sign in** as the admin. Show *Administration → All drones → New drone*: `ST-S1-0042` | "Every customer has an account. Registering a drone creates its own MQTT account in the broker, live, and a one-time claim code. A drone can only talk on its own topics." |
| 0:30 | Customer window: **My drones → Add drone** with the serial + claim code | "The customer claims it. From now on they see only their drones, their missions, their detections. Anything else is a 404." |
| 0:50 | Back as admin: **Plan mission** → *Load demo zone*. Pick drone-01. Move altitude and overlap | "The backend computes a lawnmower path in metres, parallel to the shoreline. And before anything flies, it checks the battery." |
| 1:10 | Point at the **battery panel** (green). Switch *Current / Fresh*. Draw a much bigger zone → it turns **red** | "Energy needed from the drone model: take-off, transit, survey at the cruise power for this speed, turns, landing. Available: the live voltage through the model's curve, minus the reserve. Too big: it tells us what this charge covers, how to split it into sorties at which waypoints, and what to change." |
| 1:45 | Back to the demo zone. **Schedule** in 1 minute, daily → **Agenda** | "Missions can be booked. Overlaps on one drone are refused. At the time, the platform re-checks the drone is online, free and charged, sends the mission and starts it after the ack. Otherwise: missed, with the reason, and a notification." |
| 2:15 | The scheduled mission starts by itself (toast). **Live mission**: trash markers appear, click one | "Every 15 m the drone runs YOLO and turns the box into GPS. Photo to S3 through a presigned URL." |
| 2:45 | **Simulate connection loss 30 s**, then the reconnection | "The Last Will flags it offline at once; the drone keeps flying and buffers in SQLite. Back online: offline track in amber, late detections, duplicates ignored. Exactly once, proven by our e2e test." |
| 3:20 | **Drone models → SmallTrash S1 → Energy calibration** | "After each flight we compare predicted and measured energy from the voltages. The correction factor is the median of the last ten flights, so the battery check follows the real airframe." |
| 3:40 | Show the **rig**: ESP32 + GPS → Jetson + webcam. Optionally *Jury rig* online in the sidebar | "Same agent on the Jetson. The ESP32 streams GPS and battery voltage; the operator walks the lines with guidance; each detection beeps. On the real drone only the flight back-end changes to ArduPilot." |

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
- **Accounts:**
  - Passwords hashed with **argon2id** (≥ 10 characters, 2 character classes). Login rate-limited per e-mail + IP
    and per IP (`429` + `Retry-After`); claim codes too.
  - Short-lived **JWT access token** (15 min, kept in memory, never in localStorage) + opaque **refresh token** in an
    `httpOnly`, `SameSite=Strict` cookie scoped to `/api/auth`, rotated on every use; reusing an old one revokes
    the whole session family. A password change voids existing tokens.
  - **Roles:** `admin` sees and manages everything; `customer` only their own drones (`owner_id`) and missions.
    Other users' objects answer **404**, admin routes **403**. The WebSocket authenticates with its first message
    and only carries events of the user's own drones and missions.
  - Set `JWT_SECRET` and `COOKIE_SECURE=true` (behind HTTPS) before exposing the platform.

### Adding drones

- **Fleet drones (recommended):** *Administration → All drones → New drone*. The backend creates the drone's MQTT
  account in the broker's dynamic-security plugin (no restart) and shows the MQTT password, the HTTP upload
  token and a claim code **once**. Put the first two in the drone's env file; give the claim code to the customer.
- **Static drones** (`drone-01`, the simulator): `x-mqtt-drones` and `DRONE_TOKENS` in `docker-compose.yml`, then
  `docker compose up -d broker backend`. The ACL uses `%u` patterns.

## Repository layout

```
broker/        mosquitto.conf, ACL, entrypoint (password hashing, optional TLS), certs/README.md
backend/       FastAPI: planner, MQTT ingest (idempotent), REST, WebSocket, PostGIS models, MinIO, seed, tests
drone_agent/   simulator = Jetson agent: MQTT link, SQLite outbox, sender, detector chain, sim / ESP32 rig / MAVSDK flight, tests
../archive/drone_version/firmware/   ESP32 GPS bridge (PlatformIO): NEO-7M GPS, battery voltage, buzzer + LED, JSON lines over USB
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
- **Battery model:** the seeded S1 / rig models are reasonable placeholders, not measured airframes. Real
  flights calibrate the correction factor automatically; the power table itself should come from a bench test.
  Voltage is read under load, which slightly overstates the energy used (the median absorbs part of it).
