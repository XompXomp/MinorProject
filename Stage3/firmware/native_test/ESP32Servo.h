#pragma once
#include <vector>

class Servo {
 public:
  int last_angle = 0;
  std::vector<int> history;
  void setPeriodHertz(int) {}
  void attach(int, int, int) {}
  void write(int deg) {
    last_angle = deg;
    history.push_back(deg);
  }
};
