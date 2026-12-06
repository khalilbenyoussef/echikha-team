// ESP32-S3 telemetry for the prototype: NEO-6M GPS (UART1) + MPU6050 IMU (I2C) -> one JSON line every 200 ms on
// USB serial (115200), read by jetson_bridge.py. Lines starting with '#' are status messages (the bridge skips them).
// Optional Wi-Fi mode (include/secrets.h present): also POSTs the telemetry once a second straight to the platform.
//
// Wiring: GPS TX -> GPIO18, GPS RX -> GPIO17, MPU6050 SDA -> GPIO8, SCL -> GPIO9 (see README.md).
// Yaw is integrated gyro Z (no magnetometer): it is relative to the power-on direction and drifts.
#include <Arduino.h>
#include <TinyGPSPlus.h>
#include <Wire.h>
#include <math.h>

#if __has_include("secrets.h")
#include "secrets.h"
#include <HTTPClient.h>
#include <WiFi.h>
#define WIFI_MODE 1
#else
#define WIFI_MODE 0
#endif

#ifndef DEVICE_ID
#define DEVICE_ID "esp32-01"
#endif
#ifndef FALLBACK_LAT                     // position sent with fix=false until the GPS has a fix (the demo site)
#define FALLBACK_LAT 37.27
#define FALLBACK_LON 9.88
#endif

static const int GPS_RX_PIN = 18, GPS_TX_PIN = 17, I2C_SDA = 8, I2C_SCL = 9;
static const uint8_t MPU_ADDR = 0x68;
static const float ALPHA = 0.98f;        // complementary filter: gyro weight
static const uint32_t OUT_MS = 200;      // 5 Hz

HardwareSerial gpsSerial(1);
TinyGPSPlus gps;

static bool imuOk = false;
static uint32_t imuFails = 0, lastImuUs = 0, lastOutMs = 0;
static float gyroBias[3] = {0, 0, 0};
static float roll = 0, pitch = 0, yaw = 0, tempC = NAN;
static char line[512];

#if WIFI_MODE
static char wifiBody[512];
static volatile int wifiHttp = 0;        // last HTTP status (0 = not sent yet, <0 = connection error)
static SemaphoreHandle_t wifiLock;
#endif

static void say(const char *s) {         // the same line on the native USB port and on the UART port
  Serial.println(s);
  Serial0.println(s);
}

static bool mpuWrite(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(val);
  return Wire.endTransmission() == 0;
}

static bool mpuRead(int16_t *v) {        // ax ay az temp gx gy gz
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((uint16_t)MPU_ADDR, (size_t)14, true) != 14) return false;
  for (int i = 0; i < 7; i++) {
    int hi = Wire.read();
    int lo = Wire.read();
    v[i] = (int16_t)((hi << 8) | lo);
  }
  return true;
}

static bool setupImu() {
  Wire.begin(I2C_SDA, I2C_SCL, 400000);
  if (!mpuWrite(0x6B, 0x01)) return false;   // wake up, clock from the X gyro
  mpuWrite(0x1A, 0x03);                      // low-pass filter about 44 Hz
  mpuWrite(0x1B, 0x00);                      // gyro +-250 deg/s: 131 LSB per deg/s
  mpuWrite(0x1C, 0x00);                      // accel +-2 g: 16384 LSB per g
  delay(100);
  say("# calibrating gyro: keep the board still for 2 s");
  double sum[3] = {0, 0, 0};
  int n = 0;
  int16_t v[7];
  uint32_t t0 = millis();
  while (millis() - t0 < 2000) {
    if (mpuRead(v)) {
      for (int i = 0; i < 3; i++) sum[i] += v[4 + i] / 131.0;
      n++;
    }
    delay(5);
  }
  if (n < 50) return false;
  for (int i = 0; i < 3; i++) gyroBias[i] = sum[i] / n;
  if (mpuRead(v)) {                          // start roll/pitch from gravity
    float ax = v[0] / 16384.0f, ay = v[1] / 16384.0f, az = v[2] / 16384.0f;
    roll = atan2f(ay, az) * RAD_TO_DEG;
    pitch = atan2f(-ax, sqrtf(ay * ay + az * az)) * RAD_TO_DEG;
  }
  lastImuUs = micros();
  return true;
}

static void updateImu() {
  int16_t v[7];
  if (!mpuRead(v)) {
    if (++imuFails > 50) imuOk = false;      // unplugged: report null from now on
    return;
  }
  imuFails = 0;
  uint32_t now = micros();
  float dt = (now - lastImuUs) * 1e-6f;
  lastImuUs = now;
  if (dt <= 0 || dt > 0.5f) dt = 0.005f;
  float ax = v[0] / 16384.0f, ay = v[1] / 16384.0f, az = v[2] / 16384.0f;
  float gx = v[4] / 131.0f - gyroBias[0], gy = v[5] / 131.0f - gyroBias[1], gz = v[6] / 131.0f - gyroBias[2];
  tempC = v[3] / 340.0f + 36.53f;
  float accRoll = atan2f(ay, az) * RAD_TO_DEG;
  float accPitch = atan2f(-ax, sqrtf(ay * ay + az * az)) * RAD_TO_DEG;
  roll = ALPHA * (roll + gx * dt) + (1 - ALPHA) * accRoll;
  pitch = ALPHA * (pitch + gy * dt) + (1 - ALPHA) * accPitch;
  yaw = fmodf(yaw - gz * dt + 360.0f, 360.0f);   // clockwise seen from above, like a compass heading
}

static void num(char *out, size_t n, bool ok, double v, int digits) {
  if (ok && isfinite(v)) snprintf(out, n, "%.*f", digits, v);
  else snprintf(out, n, "null");
}

static double gpsEpoch() {                   // UTC seconds from the GPS clock, or -1
  if (!gps.date.isValid() || !gps.time.isValid() || gps.date.year() < 2020) return -1;
  int y = gps.date.year(), m = gps.date.month(), d = gps.date.day();
  y -= m <= 2;
  long era = y / 400;
  unsigned yoe = (unsigned)(y - era * 400);
  unsigned doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
  unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
  long days = era * 146097L + (long)doe - 719468L;
  return days * 86400.0 + gps.time.hour() * 3600.0 + gps.time.minute() * 60.0 + gps.time.second() +
         gps.time.centisecond() / 100.0 + gps.time.age() / 1000.0;
}

static void buildLine() {
  bool fix = gps.location.isValid() && gps.location.age() < 3000;
  double lat = fix ? gps.location.lat() : FALLBACK_LAT, lon = fix ? gps.location.lng() : FALLBACK_LON;
  double speed = gps.speed.isValid() ? gps.speed.mps() : NAN;
  char t[24], hdop[12], spd[12], head[12], r[12], p[12], yw[12], tc[12], extra[32] = "";
  double epoch = gpsEpoch();
  snprintf(t, sizeof t, "%.2f", epoch > 0 ? epoch : millis() / 1000.0);   // uptime until the GPS has the time
  num(hdop, sizeof hdop, gps.hdop.isValid(), gps.hdop.hdop(), 2);
  num(spd, sizeof spd, fix && gps.speed.isValid(), speed, 2);
  num(head, sizeof head, fix && gps.course.isValid() && speed > 0.3, gps.course.deg(), 1);   // course only when moving
  num(r, sizeof r, imuOk, roll, 1);
  num(p, sizeof p, imuOk, pitch, 1);
  num(yw, sizeof yw, imuOk, yaw, 1);
  num(tc, sizeof tc, imuOk, tempC, 1);
#if WIFI_MODE
  snprintf(extra, sizeof extra, ",\"wifi_http\":%d", wifiHttp);
#endif
  snprintf(line, sizeof line,
           "{\"device_id\":\"%s\",\"t\":%s,\"lat\":%.7f,\"lon\":%.7f,\"fix\":%s,\"sats\":%u,\"hdop\":%s,"
           "\"speed_ms\":%s,\"heading_deg\":%s,\"roll_deg\":%s,\"pitch_deg\":%s,\"yaw_deg\":%s,\"temp_c\":%s,"
           "\"fps\":null,\"source\":\"hw\",\"gps_rx\":%lu,\"imu\":%s%s}",
           DEVICE_ID, t, lat, lon, fix ? "true" : "false",
           gps.satellites.isValid() ? (unsigned)gps.satellites.value() : 0u, hdop, spd, head, r, p, yw, tc,
           (unsigned long)gps.charsProcessed(), imuOk ? "true" : "false", extra);
}

#if WIFI_MODE
static void wifiTask(void *) {               // posts the latest line once a second; never blocks the 5 Hz output
  static char body[512];
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  for (;;) {
    vTaskDelay(pdMS_TO_TICKS(1000));
    if (WiFi.status() != WL_CONNECTED) {
      wifiHttp = -100;
      continue;
    }
    xSemaphoreTake(wifiLock, portMAX_DELAY);
    strncpy(body, wifiBody, sizeof body);
    xSemaphoreGive(wifiLock);
    if (!body[0]) continue;
    HTTPClient http;
    http.setTimeout(2000);
    if (!http.begin(String(SERVER_URL) + "/api/device/telemetry")) {
      wifiHttp = -1;
      continue;
    }
    http.addHeader("Content-Type", "application/json");
    http.addHeader("X-App", "1");
    http.addHeader("X-Device-Key", DEVICE_KEY);
    wifiHttp = http.POST((uint8_t *)body, strlen(body));
    http.end();
  }
}
#endif

void setup() {
  Serial.begin(115200);
  Serial.setTxTimeoutMs(0);                  // never stall when no one reads the USB port
  Serial0.begin(115200);
  gpsSerial.begin(9600, SERIAL_8N1, GPS_RX_PIN, GPS_TX_PIN);
  delay(300);
  imuOk = setupImu();
  say(imuOk ? "# MPU6050 ok, gyro calibrated" : "# MPU6050 not found on SDA 8 / SCL 9: roll/pitch/yaw are null");
#if WIFI_MODE
  wifiLock = xSemaphoreCreateMutex();
  wifiBody[0] = 0;
  xTaskCreatePinnedToCore(wifiTask, "wifi", 8192, nullptr, 1, nullptr, 0);
  say("# Wi-Fi mode: posting to " SERVER_URL);
#endif
  lastOutMs = millis();
}

void loop() {
  while (gpsSerial.available()) gps.encode(gpsSerial.read());
  if (imuOk && micros() - lastImuUs >= 5000) updateImu();   // about 200 Hz
  if (millis() - lastOutMs >= OUT_MS) {
    lastOutMs += OUT_MS;
    if (millis() - lastOutMs > OUT_MS) lastOutMs = millis();  // fell behind: do not burst
    buildLine();
    say(line);
#if WIFI_MODE
    xSemaphoreTake(wifiLock, portMAX_DELAY);
    strncpy(wifiBody, line, sizeof wifiBody);
    xSemaphoreGive(wifiLock);
#endif
  }
}
