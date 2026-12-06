// SmallTrash-Net GPS bridge (ESP32 DevKit v1)
//   u-blox NEO-7M (UART2) + battery divider (GPIO34) + optional compass (I2C)  ->  JSON lines on USB serial
//   for the Jetson Nano agent (drone_agent, FLIGHT=rig). Protocol: see README.md.
//
// Output (115200 baud, one JSON object per line):
//   {"type":"gps",...}  every GPS solution (5 Hz) while there is a fix, or while MOCK is on
//   {"type":"hb",...}   every second, fix or not (receiver status, battery, compass, counters)
//   {"type":"ack",...}  answer to each command
// Commands (one per line, case-insensitive): HELP, INFO, BEEP <ms>, LED <auto|on|off|slow|fast|blink>,
//   MOCK ON <lat> <lon> | MOCK OFF | MOCK CLEAR | MOCK WP <lat> <lon> | MOCK GO [speed_ms] | MOCK PAUSE|RESUME,
//   CAL <real_volts> | CAL RESET, DIV <r1_ohm> <r2_ohm>, DECL <deg>, HDGOFS <deg>, MAGCAL [s], GPS REINIT

#include <Arduino.h>
#include <Preferences.h>
#include <TinyGPSPlus.h>
#include <Wire.h>
#include <math.h>

#include "compass.h"
#include "config.h"
#include "mock_gps.h"
#include "ubx.h"

// ------------------------------------------------------------------------------------------------ state
TinyGPSPlus gps;
TinyGPSCustom gsaModeGP(gps, "GPGSA", 2);   // 1 = no fix, 2 = 2D, 3 = 3D
TinyGPSCustom gsaModeGN(gps, "GNGSA", 2);
TinyGPSCustom ggaQualGP(gps, "GPGGA", 6);   // 0 = invalid, 1 = GPS, 2 = DGPS
TinyGPSCustom ggaQualGN(gps, "GNGGA", 6);

Preferences prefs;
UbxAckWatcher ubxAck;
Compass compass;
MockGps mock;

struct Settings {
  float ratio;        // divider ratio (R1 + R2) / R2
  float cal;          // calibration factor from "CAL <volts>"
  float decl;         // magnetic declination, degrees east
  float hdgOfs;       // compass mounting offset, degrees
  float magOfs[3];    // hard-iron offsets
  float magScale[3];  // soft-iron scale (per axis)
} settings;

enum LedMode { LED_AUTO, LED_ON, LED_OFF, LED_SLOW, LED_FAST };
LedMode ledMode = LED_AUTO;
uint32_t ledBlinkUntil = 0;   // temporary fast blink (detections)
uint32_t buzzerUntil = 0;

uint32_t gpsBaud = 0;         // 0 = no NMEA seen yet
bool gpsRateAcked = false;
uint32_t lastGpsTimeValue = 0xFFFFFFFF;
uint32_t lastNmeaCheck = 0, lastNmeaCount = 0, lastGpsRetry = 0;

uint32_t vbatRawMv = 0;
float vbatVolts = NAN;
float magHeading = NAN;

bool magCalActive = false;
uint32_t magCalUntil = 0;
float magMin[3], magMax[3];

char cmdBuf[CMD_MAX_LEN + 1];
size_t cmdLen = 0;

// ------------------------------------------------------------------------------------------------ JSON
// Small fixed-buffer JSON line builder (no heap): NaN -> null.
class JsonLine {
 public:
  explicit JsonLine(const char* type) {
    n_ = snprintf(buf_, sizeof(buf_), "{\"type\":\"%s\"", type);
  }
  JsonLine& i(const char* k, long v) { return raw(k, "%ld", v); }
  JsonLine& u(const char* k, unsigned long v) { return raw(k, "%lu", v); }
  JsonLine& f(const char* k, double v, int dec) {
    if (isnan(v) || isinf(v)) return null(k);
    char fmt[8];
    snprintf(fmt, sizeof(fmt), "%%.%df", dec);
    return raw(k, fmt, v);
  }
  JsonLine& b(const char* k, bool v) { return raw(k, "%s", v ? "true" : "false"); }
  JsonLine& s(const char* k, const char* v) {
    if (!v) return null(k);
    return raw(k, "\"%s\"", v);
  }
  JsonLine& null(const char* k) { return raw(k, "%s", "null"); }
  void send() {
    if (n_ < (int)sizeof(buf_) - 2) {
      buf_[n_++] = '}';
      buf_[n_] = 0;
    }
    Serial.println(buf_);
  }

 private:
  char buf_[400];
  int n_;
  template <typename T>
  JsonLine& raw(const char* k, const char* fmt, T v) {
    if (n_ >= (int)sizeof(buf_) - 8) return *this;
    n_ += snprintf(buf_ + n_, sizeof(buf_) - n_, ",\"%s\":", k);
    if (n_ < (int)sizeof(buf_)) n_ += snprintf(buf_ + n_, sizeof(buf_) - n_, fmt, v);
    if (n_ > (int)sizeof(buf_) - 1) n_ = sizeof(buf_) - 1;
    return *this;
  }
};

void sendAck(const char* cmd, bool ok, const char* msg) {
  JsonLine("ack").s("cmd", cmd).b("ok", ok).s("msg", msg).send();
}

// ------------------------------------------------------------------------------------------------ settings (NVS)
void loadSettings() {
  prefs.begin("stbridge", true);
  settings.ratio = prefs.getFloat("ratio", (DEFAULT_R1_OHM + DEFAULT_R2_OHM) / DEFAULT_R2_OHM);
  settings.cal = prefs.getFloat("cal", 1.0f);
  settings.decl = prefs.getFloat("decl", 0.0f);
  settings.hdgOfs = prefs.getFloat("hdgofs", 0.0f);
  const char* ok[3] = {"mox", "moy", "moz"};
  const char* sk[3] = {"msx", "msy", "msz"};
  for (int a = 0; a < 3; a++) {
    settings.magOfs[a] = prefs.getFloat(ok[a], 0.0f);
    settings.magScale[a] = prefs.getFloat(sk[a], 1.0f);
  }
  prefs.end();
}

void saveFloat(const char* key, float v) {
  prefs.begin("stbridge", false);
  prefs.putFloat(key, v);
  prefs.end();
}

// ------------------------------------------------------------------------------------------------ GPS
void pumpGps() {
  while (Serial2.available()) {
    uint8_t c = Serial2.read();
    ubxAck.feed(c);
    gps.encode(c);
  }
}

void gpsBegin(uint32_t baud) {
  Serial2.end();
  Serial2.setRxBufferSize(2048);
  Serial2.begin(baud, SERIAL_8N1, GPS_RX_PIN, GPS_TX_PIN);
}

// listen at `baud` and report whether checksummed NMEA arrives
bool gpsListen(uint32_t baud, uint32_t ms) {
  gpsBegin(baud);
  uint32_t start = gps.passedChecksum();
  uint32_t t0 = millis();
  while (millis() - t0 < ms) {
    pumpGps();
    if (gps.passedChecksum() >= start + 2) return true;
    delay(2);
  }
  return false;
}

bool gpsWaitAck(uint8_t cls, uint8_t id, uint32_t ms) {
  uint32_t seen = ubxAck.count();
  uint32_t t0 = millis();
  while (millis() - t0 < ms) {
    pumpGps();
    if (ubxAck.count() != seen) {
      seen = ubxAck.count();
      if (ubxAck.lastClass() == cls && ubxAck.lastId() == id) return ubxAck.lastOk();
    }
    delay(1);
  }
  return false;
}

// Find the receiver's baud rate, move it to 38400 + 5 Hz, fall back to 9600 when 38400 does not work.
void gpsSetup() {
  bool fast = gpsListen(GPS_FAST_BAUD, 1200);            // already at 38400 (warm start / saved config)
  if (!fast) {
    if (gpsListen(GPS_DEFAULT_BAUD, 1500)) {
      ubxSetBaud(Serial2, GPS_FAST_BAUD);                // the receiver switches after this frame
      Serial2.flush();
      delay(100);
      fast = gpsListen(GPS_FAST_BAUD, 1500);
      if (!fast) gpsListen(GPS_DEFAULT_BAUD, 300);       // 38400 failed (long wires?) -> stay at 9600
    } else {
      gpsBaud = 0;                                       // nothing at all: check the wiring, retried later
      gpsBegin(GPS_DEFAULT_BAUD);
      return;
    }
  }
  gpsBaud = fast ? GPS_FAST_BAUD : GPS_DEFAULT_BAUD;
  // 5 Hz needs a lean sentence set: RMC + GGA (+ GSA at 38400 for the 2D/3D fix type)
  ubxSetNmeaRate(Serial2, 0x01, 0);                      // GLL off
  ubxSetNmeaRate(Serial2, 0x03, 0);                      // GSV off (the bulk of the traffic)
  ubxSetNmeaRate(Serial2, 0x05, 0);                      // VTG off
  ubxSetNmeaRate(Serial2, 0x02, fast ? 1 : 0);           // GSA only when the link is fast enough
  ubxSetRate(Serial2, GPS_RATE_MS);
  gpsRateAcked = gpsWaitAck(0x06, 0x08, 600);
}

int gpsFixType() {
  if (!gps.location.isValid() || gps.location.age() > GPS_FIX_MAX_AGE_MS) return 0;
  int mode = 0;
  if (gsaModeGP.isValid() && gsaModeGP.age() < GPS_FIX_MAX_AGE_MS) mode = atoi(gsaModeGP.value());
  if (gsaModeGN.isValid() && gsaModeGN.age() < GPS_FIX_MAX_AGE_MS) mode = max(mode, atoi(gsaModeGN.value()));
  if (mode >= 2) return mode;
  int q = 0;
  if (ggaQualGP.isValid()) q = atoi(ggaQualGP.value());
  if (ggaQualGN.isValid()) q = max(q, atoi(ggaQualGN.value()));
  if (q <= 0) return 0;
  return gps.satellites.isValid() && gps.satellites.value() >= 4 ? 3 : 2;
}

// ------------------------------------------------------------------------------------------------ sensors
void readBattery() {
  uint32_t sum = 0;
  for (int i = 0; i < VBAT_SAMPLES; i++) sum += analogReadMilliVolts(VBAT_PIN);
  vbatRawMv = sum / VBAT_SAMPLES;
  vbatVolts = vbatRawMv < VBAT_MIN_VALID_MV ? NAN : vbatRawMv / 1000.0f * settings.ratio * settings.cal;
}

float wrap360(float d) {
  d = fmodf(d, 360.0f);
  return d < 0 ? d + 360.0f : d;
}

void readCompass() {
  float v[3];
  if (!compass.present() || !compass.read(v[0], v[1], v[2])) {
    magHeading = NAN;
    return;
  }
  if (magCalActive) {
    for (int a = 0; a < 3; a++) {
      magMin[a] = min(magMin[a], v[a]);
      magMax[a] = max(magMax[a], v[a]);
    }
  }
  float x = (v[0] - settings.magOfs[0]) * settings.magScale[0];
  float y = (v[1] - settings.magOfs[1]) * settings.magScale[1];
  magHeading = wrap360(atan2f(y, x) * 180.0f / (float)PI + settings.decl + settings.hdgOfs);
}

void finishMagCal() {
  magCalActive = false;
  float range[3], avg = 0;
  for (int a = 0; a < 3; a++) {
    range[a] = (magMax[a] - magMin[a]) / 2.0f;
    avg += range[a] / 3.0f;
  }
  if (range[0] < 10 || range[1] < 10) {
    sendAck("MAGCAL", false, "not enough rotation: turn the rig a full circle, level, then retry");
    return;
  }
  const char* ok[3] = {"mox", "moy", "moz"};
  const char* sk[3] = {"msx", "msy", "msz"};
  for (int a = 0; a < 3; a++) {
    settings.magOfs[a] = (magMax[a] + magMin[a]) / 2.0f;
    settings.magScale[a] = range[a] > 1 ? avg / range[a] : 1.0f;
    saveFloat(ok[a], settings.magOfs[a]);
    saveFloat(sk[a], settings.magScale[a]);
  }
  sendAck("MAGCAL", true, "compass calibrated and saved");
}

// heading: compass if present, else GPS course over ground while moving, else unknown
float currentHeading(float speedMs, float course, bool courseValid, const char** src) {
  if (!isnan(magHeading)) {
    *src = "compass";
    return magHeading;
  }
  if (courseValid && speedMs > COG_MIN_SPEED_MS) {
    *src = "cog";
    return course;
  }
  *src = nullptr;
  return NAN;
}

// ------------------------------------------------------------------------------------------------ output
void sendGps() {
  float speed = gps.speed.isValid() ? gps.speed.mps() : NAN;
  float course = gps.course.isValid() ? gps.course.deg() : NAN;
  const char* src;
  float heading = currentHeading(isnan(speed) ? 0 : speed, course, gps.course.isValid(), &src);
  JsonLine("gps")
      .u("ms", millis())
      .i("fix", gpsFixType())
      .i("sats", gps.satellites.isValid() ? (long)gps.satellites.value() : 0)
      .f("hdop", gps.hdop.isValid() ? gps.hdop.hdop() : NAN, 1)
      .f("lat", gps.location.lat(), 7)
      .f("lon", gps.location.lng(), 7)
      .f("alt", gps.altitude.isValid() ? gps.altitude.meters() : NAN, 1)
      .f("speed", speed, 2)
      .f("course", course, 1)
      .f("heading", heading, 1)
      .s("hdg_src", src)
      .f("vbat", vbatVolts, 2)
      .u("vbat_raw_mv", vbatRawMv)
      .send();
}

void sendMock() {
  const char* src;
  float heading = currentHeading(mock.speed, mock.course, true, &src);
  JsonLine("gps")
      .u("ms", millis())
      .i("fix", 3)
      .i("sats", mock.sats)
      .f("hdop", mock.hdop, 1)
      .f("lat", mock.lat, 7)
      .f("lon", mock.lon, 7)
      .f("alt", mock.alt, 1)
      .f("speed", mock.speed, 2)
      .f("course", mock.course, 1)
      .f("heading", heading, 1)
      .s("hdg_src", src)
      .f("vbat", mock.vbat, 2)
      .u("vbat_raw_mv", vbatRawMv)
      .b("mock", true)
      .b("walk_done", mock.finished())
      .send();
}

const char* ledModeName() {
  switch (ledMode) {
    case LED_ON: return "on";
    case LED_OFF: return "off";
    case LED_SLOW: return "slow";
    case LED_FAST: return "fast";
    default: return "auto";
  }
}

void sendHeartbeat() {
  JsonLine hb("hb");
  hb.u("ms", millis())
      .s("fw", FW_VERSION)
      .i("fix", mock.active() ? 3 : gpsFixType())
      .i("sats", mock.active() ? mock.sats : (gps.satellites.isValid() ? (long)gps.satellites.value() : 0))
      .f("vbat", mock.active() ? mock.vbat : vbatVolts, 2)
      .u("vbat_raw_mv", vbatRawMv)
      .u("gps_baud", gpsBaud)
      .i("rate_hz", gpsRateAcked ? 1000 / GPS_RATE_MS : 1)
      .u("nmea_ok", gps.passedChecksum())
      .u("nmea_fail", gps.failedChecksum())
      .s("compass", compass.name())
      .f("mag_heading", magHeading, 1)
      .s("led", ledModeName())
      .b("mock", mock.active());
  hb.send();
}

// ------------------------------------------------------------------------------------------------ LED + buzzer
void updateOutputs(uint32_t now, bool hasFix) {
  bool on;
  bool fastBlink = now < ledBlinkUntil;
  LedMode m = fastBlink ? LED_FAST : ledMode;
  switch (m) {
    case LED_ON: on = true; break;
    case LED_OFF: on = false; break;
    case LED_SLOW: on = (now / 500) % 2; break;
    case LED_FAST: on = (now / 80) % 2; break;
    default: on = hasFix ? true : (now / 500) % 2;  // auto: solid = fix, slow blink = searching
  }
  digitalWrite(LED_PIN, on ? HIGH : LOW);
  digitalWrite(BUZZER_PIN, now < buzzerUntil ? HIGH : LOW);
}

// ------------------------------------------------------------------------------------------------ commands
// splits `line` in place; returns the number of tokens
int tokenize(char* line, char* tok[], int maxTok) {
  int n = 0;
  char* p = strtok(line, " \t");
  while (p && n < maxTok) {
    tok[n++] = p;
    p = strtok(nullptr, " \t");
  }
  return n;
}

bool parseNum(const char* s, double& out) {
  if (!s) return false;
  char* end;
  out = strtod(s, &end);
  return end != s && *end == 0 && !isnan(out);
}

float mockStartVbat() { return isnan(vbatVolts) ? 12.45f : vbatVolts; }

void handleCommand(char* line) {
  for (char* p = line; *p; p++) *p = toupper(*p);
  char* t[6];
  int n = tokenize(line, t, 6);
  if (n == 0) return;
  char msg[96];
  double a, b;

  if (!strcmp(t[0], "HELP")) {
    sendAck("HELP", true,
            "INFO BEEP LED MOCK(ON/OFF/CLEAR/WP/GO) CAL DIV DECL HDGOFS MAGCAL GPS(REINIT)");
  } else if (!strcmp(t[0], "INFO")) {
    JsonLine("info")
        .s("fw", FW_VERSION)
        .f("ratio", settings.ratio, 4)
        .f("cal", settings.cal, 4)
        .f("decl", settings.decl, 1)
        .f("hdgofs", settings.hdgOfs, 1)
        .s("compass", compass.name())
        .u("gps_baud", gpsBaud)
        .b("rate_5hz", gpsRateAcked)
        .i("mock_wp", mock.waypointCount())
        .send();
  } else if (!strcmp(t[0], "BEEP")) {
    long ms = n > 1 ? atol(t[1]) : 150;
    ms = constrain(ms, 1L, (long)BUZZER_MAX_MS);
    buzzerUntil = millis() + ms;
    snprintf(msg, sizeof(msg), "beep %ld ms", ms);
    sendAck("BEEP", true, msg);
  } else if (!strcmp(t[0], "LED") && n > 1) {
    bool ok = true;
    if (!strcmp(t[1], "AUTO")) ledMode = LED_AUTO;
    else if (!strcmp(t[1], "ON")) ledMode = LED_ON;
    else if (!strcmp(t[1], "OFF")) ledMode = LED_OFF;
    else if (!strcmp(t[1], "SLOW")) ledMode = LED_SLOW;
    else if (!strcmp(t[1], "FAST")) ledMode = LED_FAST;
    else if (!strcmp(t[1], "BLINK")) ledBlinkUntil = millis() + 1500;   // detection: fast blink 1.5 s
    else ok = false;
    sendAck("LED", ok, ok ? t[1] : "modes: auto on off slow fast blink");
  } else if (!strcmp(t[0], "MOCK") && n > 1) {
    if (!strcmp(t[1], "ON") && n >= 4 && parseNum(t[2], a) && parseNum(t[3], b) && fabs(a) <= 90 && fabs(b) <= 180) {
      mock.startLoop(a, b, mockStartVbat());
      sendAck("MOCK", true, "mock walk started (30 x 12 m loop)");
    } else if (!strcmp(t[1], "OFF")) {
      mock.stop();
      sendAck("MOCK", true, "mock off: real GPS");
    } else if (!strcmp(t[1], "PAUSE") || !strcmp(t[1], "RESUME")) {
      bool pause = !strcmp(t[1], "PAUSE");
      mock.setPaused(pause);
      sendAck("MOCK", mock.active(), pause ? "mock walk paused" : "mock walk resumed");
    } else if (!strcmp(t[1], "CLEAR")) {
      mock.clearPath();
      sendAck("MOCK", true, "waypoints cleared");
    } else if (!strcmp(t[1], "WP") && n >= 4 && parseNum(t[2], a) && parseNum(t[3], b) && fabs(a) <= 90 && fabs(b) <= 180) {
      bool ok = mock.addWaypoint(a, b);
      snprintf(msg, sizeof(msg), ok ? "waypoint %d stored" : "max %d waypoints", ok ? mock.waypointCount() : MockGps::MAX_WP);
      sendAck("MOCK", ok, msg);
    } else if (!strcmp(t[1], "GO")) {
      double speed = 1.4;
      if (n > 2) parseNum(t[2], speed);
      bool ok = mock.go((float)speed, mockStartVbat());
      snprintf(msg, sizeof(msg), ok ? "walking %d waypoints at %.1f m/s" : "no waypoints (MOCK WP first)",
               mock.waypointCount(), speed);
      sendAck("MOCK", ok, msg);
    } else {
      sendAck("MOCK", false, "usage: MOCK ON <lat> <lon> | OFF | CLEAR | WP <lat> <lon> | GO [speed] | PAUSE | RESUME");
    }
  } else if (!strcmp(t[0], "CAL") && n > 1) {
    if (!strcmp(t[1], "RESET")) {
      settings.cal = 1.0f;
      saveFloat("cal", 1.0f);
      sendAck("CAL", true, "calibration reset to 1.0");
    } else if (parseNum(t[1], a) && a > 0.5 && vbatRawMv >= VBAT_MIN_VALID_MV) {
      readBattery();
      float measured = vbatRawMv / 1000.0f * settings.ratio;
      settings.cal = constrain((float)a / measured, 0.5f, 1.5f);
      saveFloat("cal", settings.cal);
      snprintf(msg, sizeof(msg), "cal factor %.4f saved", settings.cal);
      sendAck("CAL", true, msg);
    } else {
      sendAck("CAL", false, "usage: CAL <volts measured with a multimeter> (battery connected) | CAL RESET");
    }
  } else if (!strcmp(t[0], "DIV") && n >= 3 && parseNum(t[1], a) && parseNum(t[2], b) && a > 0 && b > 0) {
    settings.ratio = (float)((a + b) / b);
    saveFloat("ratio", settings.ratio);
    snprintf(msg, sizeof(msg), "divider ratio %.4f saved", settings.ratio);
    sendAck("DIV", true, msg);
  } else if (!strcmp(t[0], "DECL") && n > 1 && parseNum(t[1], a)) {
    settings.decl = (float)a;
    saveFloat("decl", settings.decl);
    sendAck("DECL", true, "declination saved");
  } else if (!strcmp(t[0], "HDGOFS") && n > 1 && parseNum(t[1], a)) {
    settings.hdgOfs = (float)a;
    saveFloat("hdgofs", settings.hdgOfs);
    sendAck("HDGOFS", true, "heading offset saved");
  } else if (!strcmp(t[0], "MAGCAL")) {
    if (!compass.present()) {
      sendAck("MAGCAL", false, "no compass detected");
    } else {
      long s = n > 1 ? constrain(atol(t[1]), 5L, 120L) : 20;
      for (int i = 0; i < 3; i++) {
        magMin[i] = 1e9;
        magMax[i] = -1e9;
      }
      magCalActive = true;
      magCalUntil = millis() + s * 1000UL;
      snprintf(msg, sizeof(msg), "rotate the rig slowly through a full circle for %ld s", s);
      sendAck("MAGCAL", true, msg);
    }
  } else if (!strcmp(t[0], "GPS") && n > 1 && !strcmp(t[1], "REINIT")) {
    gpsSetup();
    snprintf(msg, sizeof(msg), "gps at %lu baud, 5 Hz %s", (unsigned long)gpsBaud, gpsRateAcked ? "acked" : "not acked");
    sendAck("GPS", gpsBaud != 0, msg);
  } else {
    sendAck(t[0], false, "unknown command (HELP)");
  }
}

void pollUsbCommands() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      cmdBuf[cmdLen] = 0;
      if (cmdLen) handleCommand(cmdBuf);
      cmdLen = 0;
    } else if (cmdLen < CMD_MAX_LEN) {
      cmdBuf[cmdLen++] = c;
    } else {
      cmdLen = 0;  // overlong line: drop it
    }
  }
}

// ------------------------------------------------------------------------------------------------ main
void setup() {
  Serial.begin(USB_BAUD);
  pinMode(LED_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(BUZZER_PIN, LOW);
  analogReadResolution(12);
  analogSetPinAttenuation(VBAT_PIN, ADC_11db);   // ~0.15-2.9 V range, calibrated by analogReadMilliVolts

  loadSettings();
  Wire.begin(I2C_SDA, I2C_SCL);
  compass.begin();
  readBattery();
  gpsSetup();

  JsonLine("boot")
      .s("fw", FW_VERSION)
      .u("gps_baud", gpsBaud)
      .b("rate_5hz", gpsRateAcked)
      .s("compass", compass.name())
      .f("vbat", vbatVolts, 2)
      .send();
  lastNmeaCheck = millis();
}

void loop() {
  static uint32_t nextHb = 0, nextVbat = 0, nextMag = 0, nextMock = 0;
  uint32_t now = millis();

  pumpGps();
  pollUsbCommands();

  if (now >= nextVbat) {
    nextVbat = now + VBAT_PERIOD_MS;
    readBattery();
  }
  if (compass.present() && now >= nextMag) {
    nextMag = now + COMPASS_PERIOD_MS;
    readCompass();
  }
  if (magCalActive && now >= magCalUntil) finishMagCal();

  if (mock.active()) {
    if (now >= nextMock) {
      nextMock = now + GPS_RATE_MS;
      mock.update(now);
      sendMock();
    }
  } else if (gps.time.isUpdated() && gps.time.value() != lastGpsTimeValue) {
    lastGpsTimeValue = gps.time.value();   // one line per navigation epoch (RMC and GGA share the time)
    if (gpsFixType() >= 2) sendGps();
  }

  // no NMEA for a while (unplugged receiver, wrong baud): re-detect
  if (now - lastNmeaCheck >= GPS_RETRY_MS) {
    uint32_t count = gps.passedChecksum();
    if (count == lastNmeaCount && now - lastGpsRetry >= GPS_RETRY_MS) {
      lastGpsRetry = now;
      gpsSetup();
    }
    lastNmeaCount = gps.passedChecksum();
    lastNmeaCheck = now;
  }

  if (now >= nextHb) {
    nextHb = now + HEARTBEAT_MS;
    sendHeartbeat();
  }
  updateOutputs(now, mock.active() || gpsFixType() >= 2);
  delay(1);
}
