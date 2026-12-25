#pragma once
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <string>

#ifndef HIGH
#define HIGH 1
#endif
#ifndef LOW
#define LOW 0
#endif
#ifndef INPUT
#define INPUT 0
#endif
#ifndef OUTPUT
#define OUTPUT 1
#endif
#ifndef SERIAL_8N1
#define SERIAL_8N1 0
#endif

// Minimal Arduino-compatible String wrapper backed by std::string
class String {
 public:
  std::string s;
  String() = default;
  String(const char* c) : s(c ? c : "") {}
  String(const std::string& st) : s(st) {}
  explicit String(int v) : s(std::to_string(v)) {}
  explicit String(long v) : s(std::to_string(v)) {}
  explicit String(unsigned long v) : s(std::to_string(v)) {}
  explicit String(float v, int decimals = 2) {
    char buf[64];
    snprintf(buf, sizeof(buf), "%.*f", decimals, static_cast<double>(v));
    s = buf;
  }

  size_t length() const { return s.size(); }
  const char* c_str() const { return s.c_str(); }
  char operator[](size_t i) const { return s[i]; }
  void trim() {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
  }
  void toUpperCase() {
    for (char& ch : s) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  }
  int indexOf(char c, int from = 0) const {
    auto pos = s.find(c, static_cast<size_t>(from));
    return pos == std::string::npos ? -1 : static_cast<int>(pos);
  }
  int lastIndexOf(char c) const {
    auto pos = s.rfind(c);
    return pos == std::string::npos ? -1 : static_cast<int>(pos);
  }
  String substring(int start) const {
    if (start < 0 || static_cast<size_t>(start) >= s.size()) return String("");
    return String(s.substr(static_cast<size_t>(start)));
  }
  String substring(int start, int end) const {
    if (start < 0 || end <= start || static_cast<size_t>(start) >= s.size()) return String("");
    return String(s.substr(static_cast<size_t>(start), static_cast<size_t>(end - start)));
  }
  int toInt() const { return s.empty() ? 0 : std::atoi(s.c_str()); }
  float toFloat() const { return s.empty() ? 0.0f : static_cast<float>(std::atof(s.c_str())); }
  String& operator+=(char c) { s.push_back(c); return *this; }
  String operator+(const String& o) const { return String(s + o.s); }
  String operator+(const char* o) const { return String(s + (o ? o : "")); }
  friend String operator+(const char* a, const String& b) { return String(std::string(a ? a : "") + b.s); }
  bool operator==(const String& o) const { return s == o.s; }
  bool operator==(const char* o) const { return s == (o ? o : ""); }
  bool operator!=(const String& o) const { return s != o.s; }
};

// Mock hardware state inspected by test_firmware_native.cpp
namespace sim_hw {
inline unsigned long now_ms = 0;
inline std::map<int, int> pin_mode;
inline std::map<int, int> pin_state;
inline int hall_trigger_after_calls = 10;
inline int hall_read_count = 0;
inline bool hall_never_triggers = false;
inline int last_echo_slot = -1;
inline std::map<int, std::deque<unsigned long>> echo_queues_us;
inline unsigned long default_echo_us = 1574;  // ~27.0 cm -> 50.0% fill
inline int trig_count = 0;
}  // namespace sim_hw

template <typename T>
inline T constrain(T x, T lo, T hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}

inline unsigned long millis() { return sim_hw::now_ms; }
inline void delay(unsigned long ms) { sim_hw::now_ms += ms; }
inline void delayMicroseconds(unsigned int) {}

inline void pinMode(int pin, int mode) { sim_hw::pin_mode[pin] = mode; }
inline void digitalWrite(int pin, int val) {
  sim_hw::pin_state[pin] = val;
  if (pin == 25 && val == HIGH) {
    sim_hw::trig_count++;
  }
}
inline int digitalRead(int pin) {
  if (pin == 36) {  // PIN_HALL_HOME (active LOW)
    if (sim_hw::hall_never_triggers) return HIGH;
    sim_hw::hall_read_count++;
    if (sim_hw::hall_read_count >= sim_hw::hall_trigger_after_calls) return LOW;
    return HIGH;
  }
  auto it = sim_hw::pin_state.find(pin);
  return it == sim_hw::pin_state.end() ? HIGH : it->second;
}

inline unsigned long pulseIn(int pin, int, unsigned long) {
  auto it = sim_hw::echo_queues_us.find(pin);
  if (it != sim_hw::echo_queues_us.end() && !it->second.empty()) {
    unsigned long v = it->second.front();
    it->second.pop_front();
    return v;
  }
  return sim_hw::default_echo_us;
}

// Stream / HardwareSerial test double
class Stream {
 public:
  std::deque<char> rx_q;
  std::string tx_log;
  virtual ~Stream() = default;
  virtual void begin(unsigned long, int = SERIAL_8N1, int = -1, int = -1) {}
  int available() const { return static_cast<int>(rx_q.size()); }
  int read() {
    if (rx_q.empty()) return -1;
    char c = rx_q.front();
    rx_q.pop_front();
    return static_cast<unsigned char>(c);
  }
  void print(const String& s) { tx_log += s.s; }
  void print(const char* s) { tx_log += (s ? s : ""); }
  void println(const String& s) { tx_log += s.s + "\n"; }
  void println(const char* s) { tx_log += std::string(s ? s : "") + "\n"; }
  void inject_rx(const std::string& line) {
    for (char c : line) rx_q.push_back(c);
  }
  std::string pop_last_tx_line() {
    if (tx_log.empty()) return "";
    auto pos = tx_log.find('\n');
    if (pos == std::string::npos) return "";
    std::string out = tx_log.substr(0, pos + 1);
    tx_log.erase(0, pos + 1);
    return out;
  }
};

class HardwareSerial : public Stream {};
inline HardwareSerial Serial;
inline HardwareSerial Serial2;
