/**
 * Native C++17 unit-test harness that directly compiles and verifies the REAL
 * ESP32 firmware source (Stage3/firmware/esp32_smart_bin/src/main.cpp).
 */
#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "../esp32_smart_bin/src/main.cpp"

static int passed = 0;
static int failed = 0;
static std::vector<std::string> test_names;

static void check(bool cond, const std::string& name) {
  if (cond) {
    passed++;
    test_names.push_back(name + ":PASS");
    std::cout << "[PASS] " << name << "\n";
  } else {
    failed++;
    test_names.push_back(name + ":FAIL");
    std::cout << "[FAIL] " << name << "\n";
  }
}

static std::string send_cmd(const std::string& payload) {
  Serial2.tx_log.clear();
  String frame = build_crc_frame(String(payload.c_str()));
  Serial2.inject_rx(frame.s);
  loop();
  return Serial2.pop_last_tx_line();
}

static std::string send_raw(const std::string& raw) {
  Serial2.tx_log.clear();
  Serial2.inject_rx(raw);
  loop();
  return Serial2.pop_last_tx_line();
}

int main(int argc, char** argv) {
  // Optional CLI mode for cross-language CRC-16 parity check
  if (argc >= 3 && std::string(argv[1]) == "--crc") {
    std::string p(argv[2]);
    uint16_t c = crc16_ccitt(p.c_str(), p.size());
    char buf[8];
    snprintf(buf, sizeof(buf), "%04X", c);
    std::cout << buf << "\n";
    return 0;
  }

  // 1. Boot state safety
  setup();
  check(digitalRead(PIN_EN) == HIGH, "boot_stepper_disabled_high");
  check(trapdoor.last_angle == SERVO_CLOSED_DEG, "boot_servo_closed_0deg");
  check(ring.r == 255 && ring.g == 255 && ring.b == 255, "boot_neopixel_idle_white");

  // 2. CRC-16 round-trip framing sanity
  String f1 = build_crc_frame("SORT,2,72,650");
  String extracted;
  check(verify_and_extract_payload(f1, extracted) && extracted == "SORT,2,72,650", "crc16_valid_roundtrip");
  check(!verify_and_extract_payload("$SORT,2,72,650,DEAD\n", extracted), "crc16_rejects_bad_crc");

  // 3. $HOME succeeds on simulated Hall trigger
  sim_hw::hall_never_triggers = false;
  sim_hw::hall_read_count = 0;
  sim_hw::hall_trigger_after_calls = 5;
  std::string rx_home = send_cmd("HOME");
  check(verify_and_extract_payload(rx_home.c_str(), extracted) && extracted.s.rfind("ACK,HOME,", 0) == 0, "home_hall_ack");
  check(isHomed && std::fabs(currentAngleDeg) < 0.01f, "home_sets_angle_zero");

  // 4. $HOME watchdog timeout when Hall sensor never triggers
  sim_hw::hall_never_triggers = true;
  std::string rx_hto = send_cmd("HOME");
  check(verify_and_extract_payload(rx_hto.c_str(), extracted) && extracted == "NACK,HOME_TIMEOUT", "home_timeout_nack");
  sim_hw::hall_never_triggers = false;

  // 5. Shortest-path wrap-around math: 0 -> 288 deg must move -72 deg (-2560 steps!)
  trapdoor.history.clear();
  sim_hw::echo_queues_us[PIN_US_ECHO[4]] = {23323, 1574, 1574, 1574, 23323};  // Two 400cm spikes + three 27cm (~50%)
  std::string rx_s5 = send_cmd("SORT,5,288,650");
  check(verify_and_extract_payload(rx_s5.c_str(), extracted) && extracted.s.rfind("ACK,5,", 0) == 0, "sort_slot5_ack");
  check(stepper.last_relative_move == -2560, "shortest_path_0_to_288_is_neg2560_steps");
  check(trapdoor.history.size() >= 2 && trapdoor.history[0] == SERVO_OPEN_DEG && trapdoor.history.back() == SERVO_CLOSED_DEG, "sort_actuates_flap_open_and_close");
  check(std::fabs(lastFillPct[4] - 50.0f) < 0.6f, "ultrasonic_median5_rejects_outlier_spikes");

  // 6. Shortest-path wrap-around math: 288 -> 72 deg must move +144 deg (+5120 steps!)
  std::string rx_s2 = send_cmd("SORT,2,72,650");
  check(verify_and_extract_payload(rx_s2.c_str(), extracted) && extracted.s.rfind("ACK,2,", 0) == 0, "sort_slot2_ack");
  check(stepper.last_relative_move == 5120, "shortest_path_288_to_72_is_pos5120_steps");

  // 7. Bad CRC / Bad slot / Bad args NACKs
  std::string rx_bc = send_raw("$SORT,1,0,650,BEEF\n");
  check(verify_and_extract_payload(rx_bc.c_str(), extracted) && extracted == "NACK,BAD_CRC", "corrupt_crc_returns_nack");
  std::string rx_bs = send_cmd("SORT,9,0,650");
  check(verify_and_extract_payload(rx_bs.c_str(), extracted) && extracted == "NACK,BAD_SLOT", "bad_slot_returns_nack");
  std::string rx_ba = send_cmd("SORT,1,0");
  check(verify_and_extract_payload(rx_ba.c_str(), extracted) && extracted == "NACK,BAD_ARGS", "bad_args_returns_nack");

  // 8. $FILL and $STATUS framing
  std::string rx_fill = send_cmd("FILL");
  check(verify_and_extract_payload(rx_fill.c_str(), extracted) && extracted.s.rfind("FILL_DATA,", 0) == 0, "fill_data_crc_valid");
  std::string rx_stat = send_cmd("STATUS");
  check(verify_and_extract_payload(rx_stat.c_str(), extracted) && extracted.s.rfind("STATUS_DATA,", 0) == 0, "status_data_crc_valid");

  // 9. $ESTOP disables motor, forces flap closed, turns LED red, blocks SORT, then $HOME recovers
  std::string rx_es = send_cmd("ESTOP");
  check(verify_and_extract_payload(rx_es.c_str(), extracted) && extracted == "ACK,ESTOP,0", "estop_ack");
  check(digitalRead(PIN_EN) == HIGH && ring.r == 255 && ring.g == 0 && ring.b == 0, "estop_disables_coils_red_led");
  std::string rx_blk = send_cmd("SORT,1,0,650");
  check(verify_and_extract_payload(rx_blk.c_str(), extracted) && extracted == "NACK,ESTOP_ACTIVE", "estop_blocks_sort");
  sim_hw::hall_read_count = 0;
  std::string rx_rec = send_cmd("HOME");
  check(verify_and_extract_payload(rx_rec.c_str(), extracted) && extracted.s.rfind("ACK,HOME,", 0) == 0, "home_clears_estop");

  std::cout << "\nSummary: " << passed << " passed, " << failed << " failed\n";

  // Write JSON report
  std::ofstream out("Stage3/reports/firmware_native_test_report.json");
  if (out.is_open()) {
    out << "{\n"
        << "  \"compiler\": \"clang++ -std=c++17 -Wall -Wextra -Werror\",\n"
        << "  \"source_tested\": \"Stage3/firmware/esp32_smart_bin/src/main.cpp\",\n"
        << "  \"passed\": " << passed << ",\n"
        << "  \"failed\": " << failed << ",\n"
        << "  \"all_passed\": " << (failed == 0 ? "true" : "false") << ",\n"
        << "  \"checks\": [\n";
    for (size_t i = 0; i < test_names.size(); ++i) {
      out << "    \"" << test_names[i] << "\"" << (i + 1 < test_names.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
  }
  return failed == 0 ? 0 : 1;
}
