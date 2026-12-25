# Stage 3 Electrical Architecture, ESP32 Pinout & Wiring Guide

## 1. Conflict-Free ESP32 DevKit v1 Pin Assignment

All assignments strictly avoid ESP32 boot-strapping pins (`GPIO 0, 2, 12, 15`) and internal SPI flash pins (`GPIO 6–11`). Input-only pins (`GPIO 34, 35, 36, 39`) are used **strictly as inputs** with external 10 kΩ pull-ups where needed (they have no internal pull-up resistors).

| Subsystem | Signal | ESP32 GPIO | Direction | Electrical Interface / Protection |
|---|---|---|---|---|
| **RPi 5 ↔ ESP32 UART2** | `RX2` (from RPi TX) | `GPIO16` | Input | Direct 3.3 V UART (`115200 8N1`) |
| **RPi 5 ↔ ESP32 UART2** | `TX2` (to RPi RX) | `GPIO17` | Output | Direct 3.3 V UART (`115200 8N1`) |
| **TMC2209 Stepper Driver** | `STEP` | `GPIO18` | Output | 3.3 V logic (`VIO = 3.3 V`, `VMOT = 12 V`) |
| **TMC2209 Stepper Driver** | `DIR` | `GPIO19` | Output | 3.3 V logic |
| **TMC2209 Stepper Driver** | `EN` (active LOW) | `GPIO21` | Output | 10 kΩ pull-up keeps coils disabled on boot |
| **MG996R Trapdoor Servo** | `PWM` | `GPIO13` | Output | 50 Hz PWM; servo powered from isolated `5.5 V` buck + `1000 µF` cap |
| **NeoPixel Ring (16 LED)** | `DIN` | `GPIO27` | Output | `330 Ω` series resistor; `5.5 V` rail |
| **Hall-Effect 0° Home** | `OUT` | `GPIO36` (VP) | Input-only | Active-LOW; **external 10 kΩ pull-up to 3.3 V** |
| **IR Break-Beam Intake** | `OUT` | `GPIO39` (VN) | Input-only | Active-LOW; **external 10 kΩ pull-up to 3.3 V** |
| **5× HC-SR04 Array** | `TRIG` (shared) | `GPIO25` | Output | Shared pulse line (staggered reads `25 ms` apart) |
| **HC-SR04 Slot 1 (Plastic)** | `ECHO_1` | `GPIO32` | Input | `1 kΩ / 2 kΩ` 1% divider (`5.0 V → 3.33 V`) |
| **HC-SR04 Slot 2 (Paper)** | `ECHO_2` | `GPIO33` | Input | `1 kΩ / 2 kΩ` 1% divider (`5.0 V → 3.33 V`) |
| **HC-SR04 Slot 3 (Metal)** | `ECHO_3` | `GPIO34` | Input-only | `1 kΩ / 2 kΩ` 1% divider (`5.0 V → 3.33 V`) |
| **HC-SR04 Slot 4 (Glass)** | `ECHO_4` | `GPIO35` | Input-only | `1 kΩ / 2 kΩ` 1% divider (`5.0 V → 3.33 V`) |
| **HC-SR04 Slot 5 (Fallback)** | `ECHO_5` | `GPIO26` | Input | `1 kΩ / 2 kΩ` 1% divider (`5.0 V → 3.33 V`) |

## 2. Isolated Power Tree (Prevents Servo Brownout Resets!)

```
12V 10A Regulated PSU (120W)
 ├──► Fuse (8A) ──► TMC2209 VMOT + 100µF/25V Electrolytic (NEMA-17, max ~18W)
 ├──► Buck #1 (12V → 5.5V, 3A+ XL4015) ──► 1000µF Low-ESR Bulk Cap ──► MG996R Servo (stall 2.5A) + NeoPixel Ring
 └──► Buck #2 (12V → 5.1V, 5A XL4015) ──► Raspberry Pi 5 (USB-C/GPIO)
                                      └──► LC Filter (4.7µH + 47µF + RC snubber 188µF/0.32Ω) ──► ESP32 VIN + 5x HC-SR04 VCC
```

**Important Analytical Findings (`gemcad_power_and_spice_calc`):**
- **HC-SR04 Divider (`1 kΩ / 2 kΩ ±1%`):** Outputs `3.327 V` nominal (`3.304–3.349 V` worst case, `0.67%` error), safely below ESP32 `3.6 V` abs-max.
- **ESP32 LC Filter Warning:** Unsnubbed `4.7 µH + 47 µF` resonates with `Q = 3.51` (`+11.00 dB` peaking at `10.71 kHz`). Add a parallel RC damping branch (`C_d = 188 µF`, `R_d = 0.32 Ω`) or keep a low-ESR electrolytic cap in parallel to flatten impedance.
- **Star Ground:** Join all buck `GND` returns, `TMC2209 GND`, `RPi 5 GND`, and `ESP32 GND` at a single heavy-gauge terminal block so stepper PWM return currents do not lift the ESP32/sensor reference.
