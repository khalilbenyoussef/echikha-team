#include "mock_gps.h"

#include <math.h>

static const double M_PER_DEG_LAT = 111320.0;

static float gauss() {  // Box-Muller on the ESP32 hardware RNG (Arduino random() uses esp_random)
  float u1 = (float)random(1, 2147483647L) / 2147483647.0f;
  float u2 = (float)random(0, 2147483647L) / 2147483647.0f;
  return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * (float)PI * u2);
}

static float wrap360(float d) {
  d = fmodf(d, 360.0f);
  return d < 0 ? d + 360.0f : d;
}

void MockGps::toLocal(double la, double lo, float& e, float& n) const {
  n = (float)((la - lat0_) * M_PER_DEG_LAT);
  e = (float)((lo - lon0_) * M_PER_DEG_LAT * cos(lat0_ * PI / 180.0));
}

void MockGps::begin(double la0, double lo0, float speedMs, bool loop, float startVbat) {
  lat0_ = la0;
  lon0_ = lo0;
  loop_ = loop;
  speedSet_ = speedMs;
  pathLen_ = 0;
  for (int i = 1; i < nPts_; i++) pathLen_ += hypotf(e_[i] - e_[i - 1], n_[i] - n_[i - 1]);
  s_ = 0;
  noiseE_ = noiseN_ = altNoise_ = 0;
  finished_ = false;
  paused_ = false;
  lastMs_ = 0;
  vbat = startVbat > 5.0f ? startVbat : 12.45f;
  lat = la0;
  lon = lo0;
  active_ = true;
}

void MockGps::startLoop(double la, double lo, float startVbat) {
  const float loopE[5] = {0, 30, 30, 0, 0};
  const float loopN[5] = {0, 0, 12, 12, 0};
  for (int i = 0; i < 5; i++) {
    e_[i] = loopE[i];
    n_[i] = loopN[i];
  }
  nPts_ = 5;
  begin(la, lo, 1.2f, true, startVbat);
}

void MockGps::clearPath() { nWp_ = 0; }

bool MockGps::addWaypoint(double la, double lo) {
  if (nWp_ >= MAX_WP) return false;
  wpLat_[nWp_] = la;
  wpLon_[nWp_] = lo;
  nWp_++;
  return true;
}

bool MockGps::go(float speedMs, float startVbat) {
  if (nWp_ < 1) return false;
  lat0_ = wpLat_[0];
  lon0_ = wpLon_[0];
  for (int i = 0; i < nWp_; i++) toLocal(wpLat_[i], wpLon_[i], e_[i], n_[i]);
  nPts_ = nWp_;
  begin(wpLat_[0], wpLon_[0], constrain(speedMs, 0.2f, 10.0f), false, startVbat);
  return true;
}

void MockGps::stop() { active_ = false; }

void MockGps::pointAt(float s, float& e, float& n, float& segCourse) const {
  e = e_[0];
  n = n_[0];
  segCourse = course;
  float acc = 0;
  for (int i = 1; i < nPts_; i++) {
    float de = e_[i] - e_[i - 1], dn = n_[i] - n_[i - 1];
    float len = hypotf(de, dn);
    if (len < 0.01f) continue;
    segCourse = wrap360(atan2f(de, dn) * 180.0f / (float)PI);
    if (acc + len >= s) {
      float f = (s - acc) / len;
      e = e_[i - 1] + f * de;
      n = n_[i - 1] + f * dn;
      return;
    }
    acc += len;
    e = e_[i];
    n = n_[i];
  }
}

void MockGps::update(uint32_t nowMs) {
  if (!active_) return;
  float dt = lastMs_ ? (nowMs - lastMs_) / 1000.0f : 0.2f;
  lastMs_ = nowMs;
  dt = constrain(dt, 0.0f, 1.0f);

  bool walking = !finished_ && !paused_;
  if (walking && pathLen_ > 0) {
    s_ += speedSet_ * dt;
    if (s_ >= pathLen_) {
      if (loop_) {
        s_ = fmodf(s_, pathLen_);
      } else {
        s_ = pathLen_;
        finished_ = true;
      }
    }
  } else if (pathLen_ <= 0) {
    finished_ = true;
    walking = false;
  }

  float e, n, segCourse;
  pointAt(s_, e, n, segCourse);
  // first-order Gauss-Markov position noise: correlated wander of ~0.6 m like a real receiver
  noiseE_ = 0.9f * noiseE_ + 0.25f * gauss();
  noiseN_ = 0.9f * noiseN_ + 0.25f * gauss();
  altNoise_ = 0.95f * altNoise_ + 0.08f * gauss();
  e += noiseE_;
  n += noiseN_;

  lat = lat0_ + n / M_PER_DEG_LAT;
  lon = lon0_ + e / (M_PER_DEG_LAT * cos(lat0_ * PI / 180.0));
  alt = 12.0f + altNoise_;
  if (!walking) {
    speed = fabsf(0.04f * gauss());
  } else {
    speed = max(0.0f, speedSet_ + 0.08f * gauss());
    course = wrap360(segCourse + 3.0f * gauss());
  }
  hdop = constrain(0.9f + 0.2f * fabsf(gauss()), 0.7f, 2.5f);
  if (random(0, 50) == 0) sats = constrain(sats + (random(0, 2) ? 1 : -1), 7, 11);
  vbat = max(9.0f, vbat - 0.0018f * dt);  // ~0.1 V per minute
}
