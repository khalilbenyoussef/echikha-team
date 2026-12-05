# MQTT contract: cloud ↔ drone

This contract is the only interface between the backend and a drone. Three flight back-ends of
`drone_agent` implement it in exactly the same way:
- the simulator (`FLIGHT=sim`)
- the ESP32 + Jetson prototype rig carried by an operator (`FLIGHT=rig`)
- the real drone (`FLIGHT=mavsdk`)

You can swap one for another without touching the backend.

**Compatibility rule:** fields and topics are only ever *added*. Every field marked *optional* below may be absent,
and receivers must ignore fields they don't know.

- **Broker:** Eclipse Mosquitto 2. Every client has its own username and password.
  - The ACL lets drone `drone-01` use only `drones/drone-01/...`: it can read `mission` and `cmd`, and write the other topics.
  - The MQTT username of a drone is its drone id.
  - Two kinds of drone accounts, with the same rights:
    - **static**: drones listed in `.env` (`drone-01`), in the broker's password file + ACL file;
    - **fleet**: drones an admin registers in the UI (*Administration → All drones*). The backend creates them live
      in Mosquitto's **dynamic-security** plugin over `$CONTROL/dynamic-security/v1` (no broker restart): one client
      per drone plus a role `drone-<id>` that may only publish `drones/<id>/{telemetry,detections,status,ack,track}`
      and subscribe to `drones/<id>/{mission,cmd}`. Rotating the password or disabling the drone kicks its session.
- **Encoding:** UTF-8 JSON, except `track.data`, which is gzip and then base64.
- **Timestamps (`ts`):** Unix epoch seconds (float, UTC).
- **Coordinates:** WGS84 decimal degrees. GeoJSON uses `[lon, lat]`.

| Topic | Direction | QoS | Retained | Rate |
|---|---|---|---|---|
| `drones/{id}/mission` | cloud → drone | 1 | **yes** | once per mission |
| `drones/{id}/cmd` | cloud → drone | 1 | no | on demand |
| `drones/{id}/telemetry` | drone → cloud | 0 | no | 2 Hz |
| `drones/{id}/detections` | drone → cloud | 1 | no | per detected object |
| `drones/{id}/status` | drone → cloud | 1 | **yes** + Last Will | on change |
| `drones/{id}/ack` | drone → cloud | 1 | no | per mission / command |
| `drones/{id}/track` | drone → cloud | 1 | no | after each reconnection |

## Session and connection rules (drone side)

| Setting | Value | Why |
|---|---|---|
| client id | `drone-01` (the drone id) | gives a stable persistent session |
| `clean_session` | `False` | the broker keeps the subscriptions and queues QoS1 `cmd` messages while the drone is offline |
| keepalive | 15 s | the broker notices a dead link within about 22 s (1.5 × keepalive) |
| Last Will | `drones/{id}/status`, `{"state":"offline","mission_id":…}`, QoS1, retained | the broker publishes it when the link dies without a DISCONNECT |
| Reconnect | exponential backoff 1 s → 30 s, ±25 % jitter | avoids hammering the broker over 4G |
| Ports | 1883 localhost only (containers, dev) · **1884 LAN listener** for real devices on the Wi-Fi / phone hotspot (password required) · 8883 TLS (see `broker/certs/README.md`) | |

The backend uses client id `smalltrash-backend` with `clean_session=False` and subscribes to
`drones/+/{telemetry,detections,status,ack,track}` at QoS1. While the backend is down, the broker
queues detections for it (up to `max_queued_messages 20000`).

---

## `drones/{id}/mission`: cloud → drone, QoS1, retained

The mission is retained, so the drone gets it even if it was offline when you clicked "Send".
The drone stores it in its on-board SQLite before acknowledging, so the flight never depends on the link.

```json
{
  "mission_id": "2c68f23b-ac5d-438b-8238-bf104bac3d7f",
  "polygon": {"type": "Polygon", "coordinates": [[[11.0589, 35.5082], [11.0617, 35.5068], [11.062046, 35.50726], [11.059246, 35.50866], [11.0589, 35.5082]]]},
  "waypoints": [{"lat": 35.5081925, "lon": 11.0589411, "alt": 20.0}, {"lat": 35.5067889, "lon": 11.0617429, "alt": 20.0}],
  "altitude_m": 20.0,
  "speed_ms": 8.0,
  "overlap": 0.3,
  "drone_model": {
    "name": "SmallTrash S1", "chemistry": "LiPo", "cells": 4, "capacity_mah": 5000, "nominal_v": 14.8,
    "soc_curve": [[3.27, 0], [3.61, 5], [3.84, 50], [4.20, 100]],
    "usable_pct": 90, "reserve_pct": 20, "hover_power_w": 180,
    "cruise_power": [[0, 180], [4, 168], [6, 160], [8, 162], [10, 175], [12, 205], [15, 290]],
    "takeoff_climb_wh": 1.2, "landing_wh": 0.6, "turn_s": 4, "correction_factor": 1.066
  }
}
```

- `waypoints` is the lawnmower path computed by the backend, in flight order. `alt` is in metres above the take-off point.
- The drone uses `polygon` to build its geofence: the polygon plus a 50 m buffer.
- An empty retained payload clears the mission; the backend sends one when a mission that was sent but never flown is deleted.
- The retained copy is redelivered on every reconnection. The drone ignores a `mission_id` it already holds or has already finished.

*Optional:* `drone_model` (added in Phase 4) is the energy model of the drone's type, as the admin defined it
(*Administration → Drone models*). Absent when the drone has no model.

| Field | Unit | Used by |
|---|---|---|
| `cells`, `soc_curve` | count, `[[volts per cell, %], …]` ascending | the drone: pack voltage → `battery` %. Empty / invalid curve = default LiPo curve |
| `capacity_mah`, `nominal_v`, `usable_pct`, `reserve_pct` | mAh, V, % | pack energy = mAh / 1000 × V; `usable_pct` of it maps to 0–100 % |
| `hover_power_w`, `cruise_power` | W, `[[m/s, W], …]` | power while hovering / at a ground speed (interpolated) |
| `takeoff_climb_wh`, `landing_wh`, `turn_s` | Wh, Wh, s | fixed costs; a lawnmower turn costs `turn_s` at hover power |
| `correction_factor` | × | measured / predicted energy learned by the backend (informative for the drone) |

The simulator (`FLIGHT=sim`) draws exactly this power, so its `battery` and `battery_v` behave like the real
model. The rig uses `cells` and `soc_curve` for its ESP32 voltage. A drone that ignores the block keeps working.

**Scheduled missions** use the same message: the backend publishes it at the scheduled time (only if the drone is
online, free and the battery is sufficient) and sends `cmd: start` as soon as the drone acks it. Nothing changes
on the drone side.

The drone answers on `ack` with `ref = mission_id`. `ok=false` means one of these:
- the payload is invalid
- the altitude is outside 2–120 m
- the drone is busy flying another mission

## `drones/{id}/cmd`: cloud → drone, QoS1

```json
{"cmd": "start", "mission_id": "2c68f23b-ac5d-438b-8238-bf104bac3d7f", "cmd_id": "3f640a6a-e616-4699-a7cf-74951332cb16"}
```

| `cmd` | Effect on the drone |
|---|---|
| `start` | arm, take off to `altitude_m`, fly the waypoints (or resume when in HOLD) |
| `pause` | HOLD at the current position |
| `resume` | continue the mission from where it stopped |
| `return_home` | RTL: fly back to the take-off point and land. The mission ends as `incomplete` |
| `abort` | stop and **land in place**. The mission ends as `aborted`. On the ground, it cancels the loaded mission |
| `sim_network_loss` | **Simulator only.** Extra field: `seconds`. The agent closes its TCP socket without DISCONNECT (so the broker fires the Last Will) and refuses to reconnect, or to upload images, for `seconds`. A real agent (`SIMULATED=false`) answers `ok=false` |

`cmd_id` is optional; the backend always sends one. The drone echoes it as `ack.ref` (or the `cmd` name
when there is no `cmd_id`). Because the session is persistent, a command sent during an outage is
delivered when the link comes back.

## `drones/{id}/telemetry`: drone → cloud, QoS0, 2 Hz

```json
{"ts": 1796456427.81, "lat": 35.5078213, "lon": 11.0595871, "alt": 20.0, "heading": 121.4,
 "speed": 8.0, "battery": 97.3, "progress": 0.1619, "mode": "AUTO"}
```

- `alt`: metres above the take-off point.
- `heading`: degrees clockwise from North.
- `speed`: ground speed in m/s.
- `battery`: % remaining.
- `progress`: 0–1, the fraction of the survey path flown.
- `mode`: `LANDED | TAKEOFF | AUTO | HOLD | RTL | LAND` (ArduPilot names).

**Optional fields.** A flight controller sends these only when it knows them; the rig sends all of them:

| Field | Type | Meaning |
|---|---|---|
| `battery_v` | float | pack voltage (V). `battery` is then the SoC from the drone model's voltage → SoC curve. The backend's energy calibration reads it: first and last airborne sample (`mode` TAKEOFF/AUTO/HOLD/RTL/LAND) of a mission that ends `done` |
| `gps_fix` | int | 0 none, 2 = 2D, 3 = 3D |
| `sats` | int | satellites used |
| `hdop` | float | horizontal dilution of precision |
| `mock` | bool | position comes from the ESP32 MOCK walker (indoor demo) |
| `instruction` | string | operator guidance in rig mode, e.g. `"survey line 2: walk to its end - 12 m, bearing 302° (NW)"`. Absent means no instruction |

The backend clears an optional field on the drone when a telemetry message no longer carries it (the controller
changed, e.g. rig → simulator), so a stale `battery_v` never feeds the battery check.

Two required fields can be `null`:
- `heading`: unknown (rig without compass, standing still).
- `battery`: unknown voltage.

QoS0 is fine because telemetry is fresh state, not a record. Points recorded while offline are not lost:
they come back in a `track` batch.

## `drones/{id}/detections`: drone → cloud, QoS1

```json
{
  "id": "3ba199ed-f98c-4c84-970b-614414c15ae5",
  "seq": 7,
  "mission_id": "2c68f23b-ac5d-438b-8238-bf104bac3d7f",
  "ts": 1796456470.523,
  "class": "Plastic",
  "confidence": 0.912,
  "lat": 35.5078624,
  "lon": 11.0594341,
  "size_m": 0.84,
  "drone": {"lat": 35.5078401, "lon": 11.0594871, "alt": 20.0, "heading": 121.4},
  "image_key": "drone-01/2c68f23b-ac5d-438b-8238-bf104bac3d7f/3ba199ed-f98c-4c84-970b-614414c15ae5.jpg",
  "late": false
}
```

| Field | Meaning |
|---|---|
| `id` | UUID made on board. **This is the idempotency key**: the backend runs `INSERT … ON CONFLICT (id) DO NOTHING` and counts duplicates in `missions.duplicates_ignored` |
| `seq` | gap-free counter per drone that survives reboots. The cloud can check that nothing is missing: the e2e test compares it with the on-board outbox |
| `class` | one of the model classes `Cardboar`, `Fabrics`, `Glass`, `Metal`, `Other`, `Plastic`, `Wood` (the dataset's `Cardboar` spelling is kept as the key) |
| `lat`, `lon` | position of the object, not of the drone. See below |
| `size_m` | longest side of the bounding box × GSD |
| `drone` | drone pose when the frame was captured. `drone.heading` may be `null`: then `lat`/`lon` are the camera position (no image-offset projection) |
| `image_key` | object key in the bucket. The image is uploaded **before** the detection is published. `null` if the upload failed 5 times |
| `late` | `true` if the detection was created while the link was down |

**Box → GPS:**
1. `GSD = alt × sensor_width / (focal × image_width)` (default camera: 6.17 mm sensor, 4.5 mm lens, 3840 px).
2. Pixel offset from the image centre × GSD gives (right, forward) in metres.
3. Rotate by the heading to get (east, north).
4. Add that offset to the drone's lat/lon.

## `drones/{id}/status`: drone → cloud, QoS1, retained, Last Will

```json
{"state": "flying", "mission_id": "2c68f23b-ac5d-438b-8238-bf104bac3d7f"}
```

| `state` | When |
|---|---|
| `online` | connected and on the ground (with or without a loaded mission) |
| `flying` | in the air (any mode) |
| `done` | landed after finishing, aborting or returning from its mission |
| `offline` | **Last Will**, published by the broker when the link dies |

*Optional:* with `state: "done"` the drone adds `"result": "done" | "incomplete" | "aborted"`. The backend uses it
in preference to its own heuristic (progress ≥ 99 % → done). This matters for the rig, which stops right at the
last waypoint while its final telemetry point may still be queued.

The drone republishes its real state on every reconnection, which overwrites the retained Last Will.

## `drones/{id}/ack`: drone → cloud, QoS1

```json
{"ref": "3f640a6a-e616-4699-a7cf-74951332cb16", "ok": true, "msg": "taking off to 20 m"}
```

`ref` is the `mission_id` for mission messages, or the `cmd_id` (or the `cmd` name) for commands.

## `drones/{id}/track`: drone → cloud, QoS1

Sent after a reconnection. It carries every telemetry point recorded while offline, plus live points
that went stale (older than 5 s) before they could be sent.

```json
{
  "mission_id": "2c68f23b-ac5d-438b-8238-bf104bac3d7f",
  "count": 40,
  "encoding": "gzip+base64",
  "from_ts": 1796456496.37,
  "to_ts": 1796456515.88,
  "data": "H4sIAAAAAAAC/63WS2..."
}
```

`data` is `base64(gzip(JSON array of telemetry objects))`, oldest first, with the same fields as `telemetry`.
A batch holds at most 3,000 points; more are sent as several batches. The backend stores one point every 2 s
with `source='track'`, and the UI draws that stretch of the flight as a dashed amber line.

---

## Image upload (HTTP side channel)

The MQTT payload carries only the object key. The image itself goes straight to MinIO/S3:

1. `POST /api/drones/{id}/uploads` with header `Authorization: Bearer <DRONE_TOKEN>` and body
   `{"key": "drone-01/<mission>/<detection>.jpg"}`. The key must start with the drone id.
2. The response contains `url` (signed for the MinIO host on the server network) and `path`.
   A drone outside that network uses `S3_UPLOAD_BASE + path`, for example `http://server:8080/s3/...`
   through the nginx proxy.
3. `PUT` the JPEG to that URL with `Content-Type: image/jpeg`. The URL is valid for 15 minutes.

## Delivery guarantees (offline outbox)

Every detection and telemetry point is first written to the on-board SQLite outbox
(`seq, id, topic, payload, sent=0`). One sender thread does the publishing:

- **Detections** go out in `seq` order, with at most 10 in flight. A row gets `sent=1` only when its
  **PUBACK** arrives (paho `on_publish(mid)`).
- **On a link drop**, every in-flight row stays `sent=0` and is published again after reconnection, in order.
  So the drone delivers *at least once*.
- **The backend is idempotent** on `id`, so end to end each detection is stored *exactly once*.
- **Offline telemetry** goes out as one `track` batch per reconnection.
- **Queued images** are uploaded before their detection is published. Order is preserved, and each upload is retried up to 5 times.

`SIM_DUPLICATE_ON_RECONNECT=N` (simulator only) re-sends the last N acknowledged detections after each
reconnection, so the de-duplication is visible during a demo.
