#pragma once
/**
 * Bidirectional CCITT CRC-16 framed UART protocol matching Stage2/src/esp32_protocol.py.
 * Frame format: $<PAYLOAD>,<CRC16_HEX_4>\n
 *   Host -> ESP32:
 *     $SORT,<slot_1to5>,<angle_deg>,<flap_ms>,<crc>\n
 *     $HOME,<crc>\n
 *     $FILL,<crc>\n
 *     $STATUS,<crc>\n
 *     $LED,<mode:IDLE|SCAN|SORT|RESCAN|FALLBACK|FULL|ESTOP>,<crc>\n
 *     $ESTOP,<crc>\n
 *   ESP32 -> Host:
 *     $ACK,<cmd_or_slot>,<elapsed_ms>,<crc>\n
 *     $NACK,<error_code>,<crc>\n
 *     $FILL_DATA,<s1>,<s2>,<s3>,<s4>,<s5>,<crc>\n
 *     $STATUS_DATA,<angle_deg>,<homed>,<estop>,<s1>,<s2>,<s3>,<s4>,<s5>,<crc>\n
 *     $IR_EVENT,<state_0or1>,<crc>\n
 */
#include <Arduino.h>

inline uint16_t crc16_ccitt(const char* data, size_t len) {
  uint16_t crc = 0xFFFF;
  for (size_t i = 0; i < len; ++i) {
    crc ^= static_cast<uint16_t>(static_cast<uint8_t>(data[i])) << 8;
    for (int b = 0; b < 8; ++b) {
      if (crc & 0x8000) {
        crc = static_cast<uint16_t>(((crc << 1) ^ 0x1021) & 0xFFFF);
      } else {
        crc = static_cast<uint16_t>((crc << 1) & 0xFFFF);
      }
    }
  }
  return crc;
}

inline String build_crc_frame(const String& payload) {
  uint16_t crc = crc16_ccitt(payload.c_str(), payload.length());
  char buf[8];
  snprintf(buf, sizeof(buf), "%04X", crc);
  return "$" + payload + "," + String(buf) + "\n";
}

inline bool verify_and_extract_payload(const String& rawLine, String& outPayload) {
  String line = rawLine;
  line.trim();
  if (line.length() < 7 || line[0] != '$') return false;
  int lastComma = line.lastIndexOf(',');
  if (lastComma <= 1 || lastComma + 5 != static_cast<int>(line.length())) return false;
  outPayload = line.substring(1, lastComma);
  String rxCrcHex = line.substring(lastComma + 1);
  rxCrcHex.toUpperCase();
  uint16_t expected = crc16_ccitt(outPayload.c_str(), outPayload.length());
  char expBuf[8];
  snprintf(expBuf, sizeof(expBuf), "%04X", expected);
  return rxCrcHex == String(expBuf);
}
