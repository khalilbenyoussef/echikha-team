// Minimal UBX (u-blox binary protocol) helpers for the NEO-7M: port baud rate, navigation rate, NMEA filtering,
// plus a watcher that recognises UBX-ACK-ACK / UBX-ACK-NAK frames inside the NMEA stream.
#pragma once
#include <Arduino.h>

void ubxSend(Stream& port, uint8_t cls, uint8_t id, const uint8_t* payload, uint16_t len);

// UBX-CFG-PRT: UART1 8N1 at `baud`, input UBX+NMEA+RTCM, output UBX+NMEA
void ubxSetBaud(Stream& port, uint32_t baud);

// UBX-CFG-RATE: measurement period in ms (200 = 5 Hz), 1 navigation solution per measurement, GPS time
void ubxSetRate(Stream& port, uint16_t measMs);

// UBX-CFG-MSG (short form, current port): output rate of a standard NMEA sentence (class 0xF0)
//   0x00 GGA, 0x01 GLL, 0x02 GSA, 0x03 GSV, 0x04 RMC, 0x05 VTG
void ubxSetNmeaRate(Stream& port, uint8_t nmeaId, uint8_t rate);

class UbxAckWatcher {
 public:
  void feed(uint8_t c);
  // number of ACK/NAK frames seen so far (changes when a new one arrives)
  uint32_t count() const { return count_; }
  uint8_t lastClass() const { return cls_; }
  uint8_t lastId() const { return id_; }
  bool lastOk() const { return ok_; }

 private:
  uint8_t buf_[10] = {0};
  uint8_t n_ = 0;
  uint32_t count_ = 0;
  uint8_t cls_ = 0, id_ = 0;
  bool ok_ = false;
};
