#pragma once
/**
 * Conflict-free ESP32 DevKit v1 pin map matching Stage3/electronics/wiring_spec.json.
 * Avoids boot-strapping pins (GPIO 0, 2, 12, 15) and SPI flash pins (GPIO 6-11).
 * Input-only pins (34, 35, 36, 39) are used strictly as inputs (external 10k pull-ups on 36/39).
 */

// UART2 link to Raspberry Pi 5 (3.3V TTL, 115200 8N1)
constexpr int PIN_UART2_RX = 16;
constexpr int PIN_UART2_TX = 17;

// TMC2209 Stepper Driver (NEMA-17 48mm High-Torque, 4:1 GT2 reduction, 1/16 microstep)
constexpr int PIN_STEP     = 18;
constexpr int PIN_DIR      = 19;
constexpr int PIN_EN       = 21;  // Active LOW (external 10k pull-up keeps disabled on boot)

// MG996R Trapdoor Servo & WS2812B 16-LED NeoPixel Ring (isolated 5.5V buck rail)
constexpr int PIN_SERVO_PWM = 13;
constexpr int PIN_NEOPIXEL  = 27;
constexpr int NEOPIXEL_COUNT = 16;

// Optical / Magnetic Triggers (input-only pins; external 10k pull-ups to 3.3V!)
constexpr int PIN_HALL_HOME = 36;  // Active LOW at 0 deg index lug
constexpr int PIN_IR_BEAM   = 39;  // Active LOW when item breaks intake beam

// 5x HC-SR04 Ultrasonic Fill-Level Array (shared TRIG; 1k/2k 1% dividers on every ECHO!)
constexpr int PIN_US_TRIG = 25;
constexpr int PIN_US_ECHO[5] = {32, 33, 34, 35, 26};  // Slots 1..5

// Mechanical constants matching Stage3/cad/smart_bin_assembly.py & mechatronics_report.json
constexpr long STEPS_PER_MOTOR_REV = 3200;  // 200 full steps x 1/16 microstep
constexpr float GT2_RATIO = 4.0f;           // 20T drive -> 80T driven
constexpr long STEPS_PER_DRUM_REV = 12800;  // 3200 x 4
constexpr long STEPS_PER_SLOT = 2560;       // 12800 / 5 (72 deg exact)

constexpr float US_EMPTY_CM = 43.0f;        // Distance from mid_deck sensor to empty floor
constexpr float US_FULL_CM  = 11.0f;        // Distance corresponding to 100% fill
constexpr int SERVO_CLOSED_DEG = 0;
constexpr int SERVO_OPEN_DEG   = 88;
