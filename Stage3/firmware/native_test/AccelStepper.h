#pragma once
#include <cstdlib>
#include "Arduino.h"

class AccelStepper {
 public:
  static constexpr int DRIVER = 1;
  long current_pos = 0;
  long target_pos = 0;
  long last_relative_move = 0;
  float max_speed = 0.0f;
  float accel = 0.0f;

  AccelStepper(int, int, int) {}
  void setMaxSpeed(float s) { max_speed = s; }
  void setAcceleration(float a) { accel = a; }
  void setCurrentPosition(long p) { current_pos = p; target_pos = p; }
  void move(long rel) { last_relative_move = rel; target_pos = current_pos + rel; }
  long distanceToGo() const { return target_pos - current_pos; }
  void stop() { target_pos = current_pos; }
  bool run() {
    if (target_pos == current_pos) return false;
    long step = (target_pos > current_pos) ? 1 : -1;
    // Advance faster in simulation for homing timeout tests
    long jump = std::min<long>(std::labs(target_pos - current_pos), 100);
    current_pos += step * jump;
    sim_hw::now_ms += 1;
    return target_pos != current_pos;
  }
};
