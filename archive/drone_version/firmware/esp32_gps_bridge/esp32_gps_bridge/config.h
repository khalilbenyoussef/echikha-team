// SmallTrash-Net GPS bridge: ESP32 DevKit v1 + u-blox NEO-7M (+ optional QMC5883L/HMC5883L compass).
// Pin map and defaults. Everything that depends on the wiring lives here.
#pragma once

#define FW_VERSION "1.0.0"

// USB serial to the Jetson Nano: one JSON object per line
#define USB_BAUD 115200

// u-blox NEO-7M on UART2
#define GPS_RX_PIN 16          // ESP32 RX2  <-  GPS TX
#define GPS_TX_PIN 17          // ESP32 TX2  ->  GPS RX
#define GPS_FAST_BAUD 38400    // set at boot with UBX-CFG-PRT
#define GPS_DEFAULT_BAUD 9600  // NEO-7M factory default (fallback)
#define GPS_RATE_MS 200        // UBX-CFG-RATE: 200 ms = 5 Hz
#define GPS_FIX_MAX_AGE_MS 2000
#define GPS_RETRY_MS 10000     // re-run the baud detection while no NMEA arrives

// Battery voltage divider on an ADC1 pin (ADC2 cannot be read while Wi-Fi is on)
//   VBAT+ --[ R1 ]--+--[ R2 ]-- GND
//                   +-- GPIO34
#define VBAT_PIN 34
#define VBAT_SAMPLES 32
#define VBAT_PERIOD_MS 200
#define DEFAULT_R1_OHM 30000.0f  // 3S LiPo (12.6 V max) -> 2.52 V at the pin
#define DEFAULT_R2_OHM 7500.0f
#define VBAT_MIN_VALID_MV 50     // below this the divider is considered unplugged -> "vbat": null

// Optional magnetometer (many NEO-7M "drone GPS" pucks carry one)
#define I2C_SDA 21
#define I2C_SCL 22
#define COMPASS_PERIOD_MS 100
#define COG_MIN_SPEED_MS 0.5f    // below this the GPS course is noise -> heading null

// Feedback for the operator
#define BUZZER_PIN 25            // active buzzer (use a transistor for a 5 V buzzer)
#define BUZZER_MAX_MS 2000
#define LED_PIN 2                // on-board blue LED of the DevKit v1

#define HEARTBEAT_MS 1000
#define CMD_MAX_LEN 160
