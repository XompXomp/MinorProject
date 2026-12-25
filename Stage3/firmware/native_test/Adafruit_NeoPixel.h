#pragma once
#include <cstdint>

#define NEO_GRB 0
#define NEO_KHZ800 0

class Adafruit_NeoPixel {
 public:
  uint8_t r = 0, g = 0, b = 0;
  Adafruit_NeoPixel(int, int, int) {}
  void begin() {}
  void setBrightness(uint8_t) {}
  uint32_t Color(uint8_t rr, uint8_t gg, uint8_t bb) const {
    return (static_cast<uint32_t>(rr) << 16) | (static_cast<uint32_t>(gg) << 8) | bb;
  }
  void setPixelColor(int, uint32_t c) {
    r = static_cast<uint8_t>((c >> 16) & 0xFF);
    g = static_cast<uint8_t>((c >> 8) & 0xFF);
    b = static_cast<uint8_t>(c & 0xFF);
  }
  void show() {}
};
