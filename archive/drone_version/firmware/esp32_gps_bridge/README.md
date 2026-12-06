# ESP32 GPS bridge (SmallTrash-Net prototype rig)

This firmware runs on an **ESP32 DevKit v1** that sits between the sensors and the **Jetson Nano**.
It reads:
- the **u-blox NEO-7M** GPS
- the **battery voltage**
- an optional **compass**

It streams them to the Jetson over USB as **JSON lines**, and it drives a buzzer and an LED so the operator gets feedback.

On the Jetson, the drone agent reads this stream in rig mode (`FLIGHT=rig`), using the same MQTT contract as
the drone (see [drone_agent/README.md](../../../../smalltrash-platform/drone_agent/README.md)). In the pitch, this rig is
the drone's "brain": later it is mounted on the real airframe and the flight comes from ArduPilot through MAVSDK.

```mermaid
flowchart LR
    GPS["u-blox NEO-7M<br/>(+ QMC5883L compass)"] -- "UART2 38400 · NMEA 5 Hz" --> ESP["ESP32 DevKit v1<br/>this firmware"]
    COMP["compass I²C"] -.-> ESP
    BAT["3S LiPo<br/>divider 30k/7.5k"] -- "GPIO34 (ADC1)" --> ESP
    ESP -- "USB serial 115200<br/>JSON lines" --> JET["Jetson Nano<br/>drone_agent FLIGHT=rig"]
    JET -- "BEEP / LED / MOCK" --> ESP
    CAM["USB webcam"] --> JET
    JET -- "MQTT (Wi-Fi)" --> LAPTOP["laptop: broker + platform"]
```

## Parts

| Qty | Part | Notes |
|---|---|---|
| 1 | ESP32 DevKit v1 (ESP-WROOM-32, 30 pins) | any ESP32 board works; adjust the pins in `config.h` |
| 1 | u-blox NEO-7M GPS module | "GY-GPS6MV2" style, or a drone GPS puck (NEO-7M + QMC5883L) |
| 0–1 | QMC5883L or HMC5883L compass | often inside the GPS puck; auto-detected |
| 1 | resistor 30 kΩ (R1) + resistor 7.5 kΩ (R2), 1 % | battery divider for 3S (12.6 V max → 2.52 V at the pin) |
| 1 | 100 nF ceramic capacitor | across R2, filters the ADC input (recommended) |
| 1 | active buzzer 3.3 V (or 5 V + NPN transistor 2N2222 + 1 kΩ) | detection beep |
| 1 | 3S LiPo + XT60 pigtail, 5 V UBEC | the UBEC powers the Jetson; the divider senses the pack |
| 1 | USB cable ESP32 ↔ Jetson | data + power for the ESP32 |
| 1 | USB webcam (e.g. Logitech C270/C920) | on the Jetson |

## Wiring

```
                 ESP32 DevKit v1
               ┌─────────────────┐
  NEO-7M VCC ──┤ 3V3 (or VIN 5V) │   most NEO-7M boards have a regulator: VCC 3.3–5 V
  NEO-7M GND ──┤ GND             │
  NEO-7M TX  ──┤ GPIO16 (RX2)    │   GPS → ESP32
  NEO-7M RX  ──┤ GPIO17 (TX2)    │   ESP32 → GPS (UBX configuration)
               │                 │
  Compass SDA ─┤ GPIO21          │   optional QMC5883L / HMC5883L (3.3 V)
  Compass SCL ─┤ GPIO22          │
               │                 │
  Divider mid ─┤ GPIO34 (ADC1)   │   input only, ADC1 (ADC2 is unusable while Wi-Fi is on)
               │                 │
  Buzzer +   ──┤ GPIO25          │   active buzzer, − to GND (transistor for 5 V buzzers)
  LED          │ GPIO2 (on-board)│   slow blink = no fix · solid = fix · fast blink = detection
               │             USB ├──── Jetson Nano (/dev/ttyUSB0, 115200)
               └─────────────────┘

  Battery divider (3S LiPo, 12.6 V max):

  VBAT+ ──[ R1 30 kΩ ]──┬──[ R2 7.5 kΩ ]── GND (common with the ESP32)
                        ├──[ 100 nF ]───── GND
                        └── GPIO34          V_pin = VBAT × 7.5 / 37.5 = VBAT / 5  (12.6 V → 2.52 V)
```

- **Keep GPIO34 below about 2.9 V.** For a 4S pack (16.8 V), use R1 = 39 kΩ and R2 = 7.5 kΩ (2.71 V at the pin),
  then send `DIV 39000 7500`.
- **Ground:** the battery ground and the ESP32 ground must be common. On the Jetson the UBEC already makes it common.
- **Antenna:** keep the GPS antenna facing the sky, away from the Jetson and its Wi-Fi antennas.

## Build and flash

### PlatformIO (recommended)

```bash
cd firmware/esp32_gps_bridge
pio run                      # build (downloads the ESP32 toolchain the first time)
pio run -t upload            # flash: hold BOOT if the upload does not start
pio device monitor           # JSON lines at 115200
```

The only library, TinyGPSPlus, is installed automatically (`lib_deps`).

To build without installing PlatformIO on the PC (CI style, this is how the firmware was checked):

```bash
docker run --rm -v "$PWD:/fw:ro" -v pio-cache:/root/.platformio python:3.12-slim \
  sh -c "pip install -q platformio && cp -r /fw /tmp/src && cd /tmp/src && pio run"
```

### Arduino IDE 2.x

1. **File → Preferences → Additional boards manager URLs:**
   `https://espressif.github.io/arduino-esp32/package_esp32_index.json`
2. **Boards Manager:** install **esp32 by Espressif** (2.0.x or 3.x both work).
3. **Library Manager:** install **TinyGPSPlus** by Mikal Hart.
4. Open `esp32_gps_bridge/esp32_gps_bridge.ino`. The other `.cpp`/`.h` files in the folder open as tabs.
5. Select **Tools → Board → ESP32 Dev Module** and the COM port, then **Upload**.

## Serial protocol (USB, 115200 8N1, one JSON object per line)

**Output: `gps`.** One line per navigation solution (5 Hz) while there is a fix, or continuously in MOCK mode:

```json
{"type":"gps","ms":123456,"fix":3,"sats":8,"hdop":1.1,"lat":35.5071200,"lon":11.0602100,"alt":12.4,
 "speed":0.80,"course":92.0,"heading":90.5,"hdg_src":"compass","vbat":11.87,"vbat_raw_mv":2374}
```

| Field | Meaning |
|---|---|
| `fix` | 0 none, 2 = 2D, 3 = 3D (from GSA; from GGA + satellite count at 9600 baud) |
| `speed` | m/s over ground |
| `course` | course over ground, ° |
| `heading` | compass heading if a compass is present, else `course` when `speed` > 0.5 m/s, else `null` |
| `hdg_src` | `"compass"`, `"cog"` or `null` |
| `vbat` | volts after divider ratio × calibration; `null` when the divider reads < 50 mV (unplugged) |
| `mock` | `true` only while MOCK is on (`walk_done` tells when a `MOCK GO` walk has reached its last point) |

**Output: `hb`.** Every second, fix or not:

```json
{"type":"hb","ms":124000,"fw":"1.0.0","fix":0,"sats":3,"vbat":11.90,"vbat_raw_mv":2380,"gps_baud":38400,
 "rate_hz":5,"nmea_ok":5120,"nmea_fail":0,"compass":"QMC5883L","mag_heading":181.2,"led":"auto","mock":false}
```

**Other outputs:**
- `boot`: once at start-up.
- `ack`: the answer to every command, e.g. `{"type":"ack","cmd":"BEEP","ok":true,"msg":"beep 150 ms"}`.
- `info`: the answer to `INFO`.

**Commands** (end each with a newline; case does not matter):

| Command | Effect |
|---|---|
| `BEEP <ms>` | buzzer on for `ms` (max 2000). The Jetson sends `BEEP 150` on each detection |
| `LED <auto\|on\|off\|slow\|fast\|blink>` | `auto` = slow blink without fix, solid with fix; `blink` = fast blink for 1.5 s (detection) |
| `MOCK ON <lat> <lon>` | indoor demo: walk a 30 m × 12 m loop from that point at 1.2 m/s with realistic noise (≈0.6 m correlated wander, speed and course jitter). `vbat` starts at the real value and drops about 0.1 V/min |
| `MOCK CLEAR`, `MOCK WP <lat> <lon>` (×≤64), `MOCK GO [m/s]` | walk once along uploaded waypoints. The agent uploads the **planned survey lines** when `RIG_MOCK_FOLLOW=true`, so the mission progresses indoors |
| `MOCK PAUSE`, `MOCK RESUME` | stop / continue the mock walk (the agent sends them when the operator pauses or resumes the mission) |
| `MOCK OFF` | back to the real receiver |
| `CAL <volts>` | measure the pack with a multimeter and send the real value. The factor is stored in NVS (`CAL RESET` to undo) |
| `DIV <r1_ohm> <r2_ohm>` | divider ratio, stored in NVS (default 30000 7500 → ×5) |
| `DECL <deg>` | magnetic declination, east positive (Mahdia ≈ +3.5) |
| `HDGOFS <deg>` | compass mounting offset |
| `MAGCAL [s]` | hard/soft-iron calibration: rotate the rig slowly through a full circle, level, during `s` seconds (default 20) |
| `GPS REINIT` | run the baud-rate detection and UBX configuration again |
| `INFO`, `HELP` | settings / command list |

## GPS configuration (UBX)

The NEO-7M starts at **9600 baud, 1 Hz** with all NMEA sentences. At boot the firmware does the following:

1. **Listens at 38400.** If the receiver is already there (it keeps its configuration while the backup battery holds), it goes straight to step 3.
2. **Otherwise listens at 9600** and sends **UBX-CFG-PRT** to move UART1 to **38400** (8N1, in UBX+NMEA, out UBX+NMEA).
   If no valid NMEA arrives at 38400 afterwards (bad wiring, long cable), it **falls back to 9600**.
3. **Turns off GLL, GSV and VTG** with UBX-CFG-MSG. GSA stays on only at 38400. 5 Hz at 9600 only fits RMC + GGA: about 145 bytes × 5 per second, under the 960 bytes/s the link carries.
4. **Sets the 5 Hz rate** with **UBX-CFG-RATE** (measRate 200 ms, navRate 1, GPS time) and checks for the **UBX-ACK-ACK**.
   The `hb` line reports the result in `gps_baud` and `rate_hz`.

If no NMEA arrives for 10 s, for example because the GPS was unplugged, detection runs again.

The configuration is not saved to the receiver's flash, so a factory module always starts the same way.

## Test with a serial monitor

1. Flash the ESP32, then open `pio device monitor` (or the Arduino Serial Monitor at 115200, "Newline").
2. Within about 3 s you should see `{"type":"boot",...,"gps_baud":38400,"rate_5hz":true,...}`, then one `hb` per second.
3. **Indoors (no fix):**
   - `hb` shows `"fix":0`, and `nmea_ok` keeps increasing, which proves the wiring.
   - Type `MOCK ON 35.50795 11.05905`: `gps` lines with `"mock":true` arrive 5 times per second. `MOCK OFF` stops them.
4. **Outdoors:** after a cold start (≈30–60 s), `gps` lines arrive at 5 Hz with `"fix":3`, and the LED goes solid.
5. Type `BEEP 300` and `LED blink` to check the buzzer and the LED.
6. **Battery:** measure the pack with a multimeter, type `CAL 11.92`, and check that `vbat` now matches.

From the Jetson without the agent:

```bash
python3 -m serial.tools.miniterm /dev/ttyUSB0 115200     # pip install pyserial
```

**Troubleshooting:**

| Symptom | Fix |
|---|---|
| `gps_baud` 0 and `nmea_ok` stays 0 | TX and RX are swapped, or GPS VCC/GND is missing |
| `rate_hz` 1 | the CFG-RATE ACK was not received: the receiver runs at 1 Hz but the data is still valid |
| `vbat` null | the divider is not connected to GPIO34, or the grounds are not common |
| heading wrong by a fixed angle | `HDGOFS`; heading drifts while turning → `MAGCAL` away from metal |

On Linux, opening the port resets the ESP32 (DTR line). The agent waits for the first line, so this is harmless.
