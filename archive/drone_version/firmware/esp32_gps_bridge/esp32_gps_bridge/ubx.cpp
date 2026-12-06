#include "ubx.h"

void ubxSend(Stream& port, uint8_t cls, uint8_t id, const uint8_t* payload, uint16_t len) {
  uint8_t head[6] = {0xB5, 0x62, cls, id, (uint8_t)(len & 0xFF), (uint8_t)(len >> 8)};
  uint8_t ckA = 0, ckB = 0;
  for (int i = 2; i < 6; i++) {
    ckA += head[i];
    ckB += ckA;
  }
  for (uint16_t i = 0; i < len; i++) {
    ckA += payload[i];
    ckB += ckA;
  }
  port.write(head, sizeof(head));
  if (len) port.write(payload, len);
  port.write(ckA);
  port.write(ckB);
}

void ubxSetBaud(Stream& port, uint32_t baud) {
  uint8_t p[20] = {0};
  p[0] = 1;                    // portID: UART1
  p[4] = 0xD0;                 // mode: 8 data bits, no parity, 1 stop bit (0x000008D0)
  p[5] = 0x08;
  p[8] = baud & 0xFF;          // baudRate (little endian)
  p[9] = (baud >> 8) & 0xFF;
  p[10] = (baud >> 16) & 0xFF;
  p[11] = (baud >> 24) & 0xFF;
  p[12] = 0x07;                // inProtoMask: UBX | NMEA | RTCM
  p[14] = 0x03;                // outProtoMask: UBX | NMEA
  ubxSend(port, 0x06, 0x00, p, sizeof(p));
}

void ubxSetRate(Stream& port, uint16_t measMs) {
  uint8_t p[6] = {(uint8_t)(measMs & 0xFF), (uint8_t)(measMs >> 8), 1, 0, 1, 0};
  ubxSend(port, 0x06, 0x08, p, sizeof(p));
}

void ubxSetNmeaRate(Stream& port, uint8_t nmeaId, uint8_t rate) {
  uint8_t p[3] = {0xF0, nmeaId, rate};
  ubxSend(port, 0x06, 0x01, p, sizeof(p));
}

// ACK frame: B5 62 05 (01=ACK|00=NAK) 02 00 <cls> <id> CK_A CK_B
void UbxAckWatcher::feed(uint8_t c) {
  switch (n_) {
    case 0:
      if (c == 0xB5) buf_[n_++] = c;
      return;
    case 1:
      if (c == 0x62) buf_[n_++] = c; else n_ = (c == 0xB5) ? 1 : 0;
      return;
    case 2:
      if (c == 0x05) buf_[n_++] = c; else n_ = 0;
      return;
    case 3:
      if (c == 0x00 || c == 0x01) buf_[n_++] = c; else n_ = 0;
      return;
    case 4:
      if (c == 0x02) buf_[n_++] = c; else n_ = 0;
      return;
    case 5:
      if (c == 0x00) buf_[n_++] = c; else n_ = 0;
      return;
    default:
      buf_[n_++] = c;
      if (n_ == 10) {
        uint8_t ckA = 0, ckB = 0;
        for (int i = 2; i < 8; i++) {
          ckA += buf_[i];
          ckB += ckA;
        }
        if (ckA == buf_[8] && ckB == buf_[9]) {
          cls_ = buf_[6];
          id_ = buf_[7];
          ok_ = buf_[3] == 0x01;
          count_++;
        }
        n_ = 0;
      }
  }
}
