# ESP32-S3 telemetry firmware (NEO-6M GPS + MPU6050)

One JSON line every 200 ms (5 Hz) on USB serial at 115200, read by `../jetson_bridge.py`:

    {"device_id":"esp32-01","t":1765012345.20,"lat":37.2700000,"lon":9.8800000,"fix":false,"sats":0,"hdop":null,
     "speed_ms":null,"heading_deg":null,"roll_deg":1.2,"pitch_deg":-0.4,"yaw_deg":3.1,"temp_c":29.8,"fps":null,
     "source":"hw","gps_rx":5321,"imu":true}

- `fix` is true only when TinyGPSPlus has a valid position younger than 3 s. Without a fix, `lat`/`lon` are the demo
  site (37.27, 9.88) and `fix` is false: the map shows NO FIX. Indoors the NEO-6M usually gets no fix.
- `gps_rx` counts the characters received from the GPS. If it stays at 0, the GPS wiring is wrong (swap TX/RX).
- `t` is UTC from the GPS clock once it has one, before that seconds since boot. The bridge adds its own time.
- Lines starting with `#` are status messages (calibration, IMU missing). The bridge ignores them.
- Yaw is integrated gyro Z. With no magnetometer it is **relative to the direction at power-on and it drifts**
  (a few degrees per minute). Roll and pitch use a complementary filter (alpha 0.98) and do not drift.

## Wiring

| Module | Module pin | ESP32-S3 pin | Note |
|---|---|---|---|
| NEO-6M | VCC | 3V3 or 5V | per the module: most breakout boards have a regulator and accept 5 V |
| NEO-6M | GND | GND | |
| NEO-6M | TX | GPIO18 | ESP32 RX (UART1), 9600 baud |
| NEO-6M | RX | GPIO17 | ESP32 TX (UART1); optional, the firmware only reads |
| MPU6050 | VCC | 3V3 | |
| MPU6050 | GND | GND | |
| MPU6050 | SDA | GPIO8 | I2C, 400 kHz |
| MPU6050 | SCL | GPIO9 | |
| MPU6050 | AD0 | GND or open | address 0x68 |

Plug the board into the Jetson (or the laptop) through the **USB** port (native USB, `/dev/ttyACM0` on Linux). The
same lines are also sent on the **UART** port (`/dev/ttyUSB0` or a COM port), so either port works.

## Flash and test

    cd gooba/prototype/esp32_telemetry
    pio run -t upload          # hold BOOT and tap RESET if the upload does not start
    pio device monitor         # 115200; Ctrl+C to quit

At boot keep the board **still for 2 s** (gyro calibration). In the monitor, tilt the board: `roll_deg` and
`pitch_deg` follow; turn it flat: `yaw_deg` changes. Outdoors with a clear sky, `fix` becomes true after 30 s to a few
minutes (cold start) and `sats` rises.

## Wi-Fi mode (optional)

Copy `include/secrets.example.h` to `include/secrets.h` and fill it in (Wi-Fi name, password, the laptop LAN URL
printed by `server.py --host 0.0.0.0`, and the same `DEVICE_KEY` as the server). Then flash again. The board also POSTs
its telemetry once a second to `/api/device/telemetry` as device `esp32-01`; `wifi_http` in the serial line shows the
last HTTP status (200 = OK, 401/403 = key, negative = connection). `secrets.h` is git-ignored: never commit it.

Built and checked with PlatformIO (espressif32 5.2.0, Arduino core 2.0.5): both modes compile. Not yet run on the
board with the sensors attached.
