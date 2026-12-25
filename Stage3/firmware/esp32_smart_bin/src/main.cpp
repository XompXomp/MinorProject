/**
 * Smart Waste Sorting Bin — ESP32 Real-Time Actuator & Telemetry Firmware
 * Hardware: NEMA-17 (48mm HT) + TMC2209 (4:1 GT2) + MG996R + 5x HC-SR04 + A3144 Hall + IR Beam + NeoPixel
 * Protocol: CCITT CRC-16 UART2 (115200 8N1) synced with Stage2/src/esp32_protocol.py
 */
#include <Arduino.h>
#include <AccelStepper.h>
#include <ESP32Servo.h>
#include <Adafruit_NeoPixel.h>

#include "pins.h"
#include "protocol.h"

AccelStepper stepper(AccelStepper::DRIVER, PIN_STEP, PIN_DIR);
Servo trapdoor;
Adafruit_NeoPixel ring(NEOPIXEL_COUNT, PIN_NEOPIXEL, NEO_GRB + NEO_KHZ800);

static bool isHomed = false;
static bool isEstop = false;
static float currentAngleDeg = 0.0f;
static float lastFillPct[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
static String rxBuffer = "";
static bool lastIrTriggered = false;
static unsigned long lastIrDebounceMs = 0;

static void setRingColor(uint8_t r, uint8_t g, uint8_t b) {
  for (int i = 0; i < NEOPIXEL_COUNT; ++i) {
    ring.setPixelColor(i, ring.Color(r, g, b));
  }
  ring.show();
}

static void applyLedMode(const String& mode) {
  if (mode == "IDLE")          setRingColor(255, 255, 255);  // Diffused white for inspection bay
  else if (mode == "SCAN")     setRingColor(30, 144, 255);   // Blue scanning
  else if (mode == "SORT")     setRingColor(0, 200, 80);     // Green accepted sort
  else if (mode == "RESCAN")   setRingColor(255, 165, 0);    // Amber re-present prompt
  else if (mode == "FALLBACK") setRingColor(255, 120, 0);    // Amber-orange Slot 5 fallback
  else if (mode == "FULL")     setRingColor(220, 20, 60);    // Red overflow alert
  else if (mode == "ESTOP")    setRingColor(255, 0, 0);      // Bright red emergency stop
  else                         setRingColor(255, 255, 255);
}

static float measureSingleEchoCm(int slotIdx) {
  digitalWrite(PIN_US_TRIG, LOW);
  delayMicroseconds(2);
  digitalWrite(PIN_US_TRIG, HIGH);
  delayMicroseconds(10);
  digitalWrite(PIN_US_TRIG, LOW);
  unsigned long dur = pulseIn(PIN_US_ECHO[slotIdx], HIGH, 25000UL);  // ~4.2m timeout
  if (dur == 0) return US_EMPTY_CM;
  return static_cast<float>(dur) * 0.0343f * 0.5f;
}

static float readMedianFillPct(int slotIdx) {
  float samples[5];
  for (int i = 0; i < 5; ++i) {
    samples[i] = measureSingleEchoCm(slotIdx);
    delay(12);
  }
  // Insertion sort 5 readings for median rejection of acoustic spikes
  for (int i = 1; i < 5; ++i) {
    float key = samples[i];
    int j = i - 1;
    while (j >= 0 && samples[j] > key) {
      samples[j + 1] = samples[j];
      --j;
    }
    samples[j + 1] = key;
  }
  float dist = samples[2];
  float pct = (US_EMPTY_CM - dist) / (US_EMPTY_CM - US_FULL_CM) * 100.0f;
  return constrain(pct, 0.0f, 100.0f);
}

static void refreshAllFills() {
  for (int i = 0; i < 5; ++i) {
    lastFillPct[i] = readMedianFillPct(i);
    delay(15);  // Prevent cross-talk between adjacent slots
  }
}

static void sendFrame(const String& payload) {
  String frame = build_crc_frame(payload);
  Serial2.print(frame);
  Serial.print("[TX] " + frame);  // Mirror to USB debug serial
}

static bool homeCarousel() {
  if (isEstop) return false;
  digitalWrite(PIN_EN, LOW);
  stepper.setMaxSpeed(1600.0f);
  stepper.setAcceleration(1200.0f);
  stepper.move(STEPS_PER_DRUM_REV + 640);  // Slightly over 1 full rev watchdog

  unsigned long startMs = millis();
  while (stepper.distanceToGo() != 0) {
    if (isEstop) return false;
    if (digitalRead(PIN_HALL_HOME) == LOW) {
      stepper.stop();
      stepper.setCurrentPosition(0);
      currentAngleDeg = 0.0f;
      isHomed = true;
      return true;
    }
    if (millis() - startMs > 12000UL) {
      stepper.stop();
      return false;
    }
    stepper.run();
  }
  return false;
}

static void moveToAngleShortestPath(float targetAngleDeg) {
  float normTarget = fmodf(targetAngleDeg, 360.0f);
  if (normTarget < 0.0f) normTarget += 360.0f;
  float rawDiff = fmodf(normTarget - currentAngleDeg + 360.0f, 360.0f);
  float shortestDeg = (rawDiff <= 180.0f) ? rawDiff : (rawDiff - 360.0f);
  long deltaSteps = lroundf(shortestDeg / 360.0f * static_cast<float>(STEPS_PER_DRUM_REV));

  // Tuned to Stage3 mechatronics_report.json (smooth 1.60 s max ramp -> FoS 2.70x!)
  stepper.setMaxSpeed(4870.0f);      // ~91.4 motor RPM @ 1/16 microstep
  stepper.setAcceleration(8850.0f);  // 4.35 rad/s^2 drum accel
  stepper.move(deltaSteps);
  while (stepper.distanceToGo() != 0 && !isEstop) {
    stepper.run();
  }
  currentAngleDeg = normTarget;
}

static void actuateFlap(unsigned long openMs) {
  unsigned long safeMs = constrain(openMs, 250UL, 2500UL);
  trapdoor.write(SERVO_OPEN_DEG);
  delay(safeMs);
  trapdoor.write(SERVO_CLOSED_DEG);
  delay(220);
}

static void handleCommand(const String& payload) {
  int firstComma = payload.indexOf(',');
  String cmd = (firstComma < 0) ? payload : payload.substring(0, firstComma);

  if (cmd == "ESTOP") {
    isEstop = true;
    stepper.stop();
    digitalWrite(PIN_EN, HIGH);
    trapdoor.write(SERVO_CLOSED_DEG);
    applyLedMode("ESTOP");
    sendFrame("ACK,ESTOP,0");
    return;
  }

  if (cmd == "HOME") {
    isEstop = false;
    unsigned long t0 = millis();
    bool ok = homeCarousel();
    if (ok) {
      applyLedMode("IDLE");
      sendFrame("ACK,HOME," + String(millis() - t0));
    } else {
      sendFrame("NACK,HOME_TIMEOUT");
    }
    return;
  }

  if (cmd == "FILL") {
    refreshAllFills();
    String p = "FILL_DATA," +
               String(lastFillPct[0], 1) + "," +
               String(lastFillPct[1], 1) + "," +
               String(lastFillPct[2], 1) + "," +
               String(lastFillPct[3], 1) + "," +
               String(lastFillPct[4], 1);
    sendFrame(p);
    return;
  }

  if (cmd == "STATUS") {
    String p = "STATUS_DATA," +
               String(currentAngleDeg, 1) + "," +
               String(isHomed ? 1 : 0) + "," +
               String(isEstop ? 1 : 0) + "," +
               String(lastFillPct[0], 1) + "," +
               String(lastFillPct[1], 1) + "," +
               String(lastFillPct[2], 1) + "," +
               String(lastFillPct[3], 1) + "," +
               String(lastFillPct[4], 1);
    sendFrame(p);
    return;
  }

  if (cmd == "LED") {
    String mode = (firstComma >= 0) ? payload.substring(firstComma + 1) : "IDLE";
    applyLedMode(mode);
    sendFrame("ACK,LED,0");
    return;
  }

  if (cmd == "SORT") {
    if (isEstop) {
      sendFrame("NACK,ESTOP_ACTIVE");
      return;
    }
    int c1 = payload.indexOf(',');
    int c2 = payload.indexOf(',', c1 + 1);
    int c3 = payload.indexOf(',', c2 + 1);
    if (c1 < 0 || c2 < 0 || c3 < 0) {
      sendFrame("NACK,BAD_ARGS");
      return;
    }
    int slot = payload.substring(c1 + 1, c2).toInt();
    float angle = payload.substring(c2 + 1, c3).toFloat();
    unsigned long flapMs = static_cast<unsigned long>(payload.substring(c3 + 1).toInt());
    if (slot < 1 || slot > 5) {
      sendFrame("NACK,BAD_SLOT");
      return;
    }

    unsigned long t0 = millis();
    digitalWrite(PIN_EN, LOW);
    applyLedMode(slot == 5 ? "FALLBACK" : "SORT");
    moveToAngleShortestPath(angle);
    if (isEstop) {
      sendFrame("NACK,ESTOP_ACTIVE");
      return;
    }
    actuateFlap(flapMs);
    lastFillPct[slot - 1] = readMedianFillPct(slot - 1);
    applyLedMode("IDLE");
    sendFrame("ACK," + String(slot) + "," + String(millis() - t0));
    return;
  }

  sendFrame("NACK,UNKNOWN_CMD");
}

void setup() {
  Serial.begin(115200);
  Serial2.begin(115200, SERIAL_8N1, PIN_UART2_RX, PIN_UART2_TX);

  pinMode(PIN_EN, OUTPUT);
  digitalWrite(PIN_EN, HIGH);  // Disabled until homed
  pinMode(PIN_HALL_HOME, INPUT);
  pinMode(PIN_IR_BEAM, INPUT);
  pinMode(PIN_US_TRIG, OUTPUT);
  digitalWrite(PIN_US_TRIG, LOW);
  for (int i = 0; i < 5; ++i) {
    pinMode(PIN_US_ECHO[i], INPUT);
  }

  trapdoor.setPeriodHertz(50);
  trapdoor.attach(PIN_SERVO_PWM, 500, 2400);
  trapdoor.write(SERVO_CLOSED_DEG);

  ring.begin();
  ring.setBrightness(140);
  applyLedMode("IDLE");

  Serial.println("[BOOT] Smart Waste Sorting Bin ESP32 Firmware Ready (Stage 3)");
}

void loop() {
  // Poll debounced IR break-beam sensor
  bool irNow = (digitalRead(PIN_IR_BEAM) == LOW);
  if (irNow != lastIrTriggered && (millis() - lastIrDebounceMs > 120UL)) {
    lastIrDebounceMs = millis();
    lastIrTriggered = irNow;
    sendFrame("IR_EVENT," + String(irNow ? 1 : 0));
  }

  // Read framed UART2 packets (also allow USB Serial injection for bench testing!)
  Stream* inputs[2] = {&Serial2, &Serial};
  for (Stream* s : inputs) {
    while (s->available() > 0) {
      char c = static_cast<char>(s->read());
      if (c == '\r') continue;
      if (c == '\n') {
        if (rxBuffer.length() > 0) {
          String payload;
          if (verify_and_extract_payload(rxBuffer, payload)) {
            handleCommand(payload);
          } else {
            sendFrame("NACK,BAD_CRC");
          }
          rxBuffer = "";
        }
      } else if (rxBuffer.length() < 96) {
        rxBuffer += c;
      }
    }
  }
}
