#include "compass.h"

#include <Wire.h>

static const uint8_t QMC_ADDR = 0x0D;
static const uint8_t HMC_ADDR = 0x1E;

bool Compass::writeReg(uint8_t addr, uint8_t reg, uint8_t val) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  Wire.write(val);
  return Wire.endTransmission() == 0;
}

bool Compass::readRegs(uint8_t addr, uint8_t reg, uint8_t* out, uint8_t n) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((int)addr, (int)n) != n) return false;
  for (uint8_t i = 0; i < n; i++) out[i] = Wire.read();
  return true;
}

CompassType Compass::begin() {
  type_ = COMPASS_NONE;
  uint8_t id[3];
  // QMC5883L: chip id register 0x0D reads 0xFF
  if (readRegs(QMC_ADDR, 0x0D, id, 1) && id[0] == 0xFF) {
    writeReg(QMC_ADDR, 0x0B, 0x01);  // SET/RESET period
    writeReg(QMC_ADDR, 0x09, 0x1D);  // continuous, 200 Hz, 8 G, OSR 512
    type_ = COMPASS_QMC5883L;
    return type_;
  }
  // HMC5883L: identification registers 0x0A..0x0C = "H43"
  if (readRegs(HMC_ADDR, 0x0A, id, 3) && id[0] == 'H' && id[1] == '4' && id[2] == '3') {
    writeReg(HMC_ADDR, 0x00, 0x70);  // 8 samples averaged, 15 Hz
    writeReg(HMC_ADDR, 0x01, 0x20);  // gain 1.3 Ga
    writeReg(HMC_ADDR, 0x02, 0x00);  // continuous measurement
    type_ = COMPASS_HMC5883L;
  }
  return type_;
}

const char* Compass::name() const {
  switch (type_) {
    case COMPASS_QMC5883L: return "QMC5883L";
    case COMPASS_HMC5883L: return "HMC5883L";
    default: return nullptr;
  }
}

bool Compass::read(float& x, float& y, float& z) {
  uint8_t b[6];
  if (type_ == COMPASS_QMC5883L) {
    if (!readRegs(QMC_ADDR, 0x00, b, 6)) return false;      // X, Y, Z little endian
    x = (int16_t)(b[1] << 8 | b[0]);
    y = (int16_t)(b[3] << 8 | b[2]);
    z = (int16_t)(b[5] << 8 | b[4]);
    return true;
  }
  if (type_ == COMPASS_HMC5883L) {
    if (!readRegs(HMC_ADDR, 0x03, b, 6)) return false;      // X, Z, Y big endian
    x = (int16_t)(b[0] << 8 | b[1]);
    z = (int16_t)(b[2] << 8 | b[3]);
    y = (int16_t)(b[4] << 8 | b[5]);
    return true;
  }
  return false;
}
