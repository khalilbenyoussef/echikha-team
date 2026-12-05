// Optional I2C magnetometer, auto-detected at boot: QMC5883L (0x0D) or HMC5883L (0x1E).
// Hard/soft-iron calibration (MAGCAL) and mounting offsets are applied by the caller.
#pragma once
#include <Arduino.h>

enum CompassType { COMPASS_NONE = 0, COMPASS_QMC5883L, COMPASS_HMC5883L };

class Compass {
 public:
  // probes both chips on the already started Wire bus
  CompassType begin();
  CompassType type() const { return type_; }
  const char* name() const;
  bool present() const { return type_ != COMPASS_NONE; }
  // raw magnetic field (sensor units), X forward / Y left when the module arrow points forward
  bool read(float& x, float& y, float& z);

 private:
  CompassType type_ = COMPASS_NONE;
  bool writeReg(uint8_t addr, uint8_t reg, uint8_t val);
  bool readRegs(uint8_t addr, uint8_t reg, uint8_t* out, uint8_t n);
};
