// MOCK mode for indoor demos (the NEO-7M gets no fix inside a building).
//   MOCK ON <lat> <lon>       walk a 30 m x 12 m loop starting at lat/lon, forever
//   MOCK CLEAR / MOCK WP <lat> <lon> ... / MOCK GO [speed]
//                             walk once along up to 64 uploaded waypoints (e.g. the planned survey lines)
//   MOCK PAUSE / MOCK RESUME  stop / continue walking (the operator paused the mission)
//   MOCK OFF                  back to the real receiver
// Positions carry realistic, correlated noise (~0.6 m), speed/course jitter and a slowly decreasing battery voltage.
#pragma once
#include <Arduino.h>

class MockGps {
 public:
  static const int MAX_WP = 64;

  void startLoop(double lat, double lon, float startVbat);
  void clearPath();
  bool addWaypoint(double lat, double lon);
  bool go(float speedMs, float startVbat);
  void stop();
  void setPaused(bool p) { paused_ = p; }
  bool paused() const { return paused_; }
  bool active() const { return active_; }
  int waypointCount() const { return nWp_; }
  bool finished() const { return finished_; }

  // advance the walk; call at the output rate
  void update(uint32_t nowMs);

  // current mock fix
  double lat = 0, lon = 0;
  float alt = 12.0f, speed = 0, course = 0, hdop = 1.0f, vbat = 12.4f;
  int sats = 9;

 private:
  bool active_ = false, loop_ = false, finished_ = false, paused_ = false;
  double lat0_ = 0, lon0_ = 0;
  float e_[MAX_WP + 1], n_[MAX_WP + 1];   // path in metres east/north of point 0
  int nPts_ = 0;                          // points of the active path
  double wpLat_[MAX_WP], wpLon_[MAX_WP];
  int nWp_ = 0;
  float pathLen_ = 0, s_ = 0, speedSet_ = 1.2f;
  float noiseE_ = 0, noiseN_ = 0, altNoise_ = 0;
  uint32_t lastMs_ = 0;

  void begin(double lat0, double lon0, float speedMs, bool loop, float startVbat);
  void toLocal(double lat, double lon, float& e, float& n) const;
  void pointAt(float s, float& e, float& n, float& segCourse) const;
};
