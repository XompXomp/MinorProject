# Wokwi ESP32 Simulation Bundle

Import or open this folder (`Stage3/firmware/wokwi/`) in VS Code with the **Wokwi Simulator** extension (or https://wokwi.com).

## Steps
1. Build the firmware using PlatformIO:
   ```bash
   cd Stage3/firmware/esp32_smart_bin
   pio run
   ```
2. Launch Wokwi simulation (reads `diagram.json` + `wokwi.toml`, exposes RFC2217 UART bridge on TCP port `4000`).
3. Test interactively in the Serial Monitor or via Python:
   - Press **HALL 0deg** button during `$HOME` to trigger 0° zeroing.
   - Drag any of the 5 **HC-SR04** distance sliders (`11 cm` = 100% full, `43 cm` = 0% empty) and send `$FILL,<crc>\n` to test live overflow rerouting.
   - Press **IR BEAM** button to emit `$IR_EVENT,1,<crc>\n`.

*Note:* Wokwi uses `wokwi-a4988` as a drop-in STEP/DIR stand-in for the real `TMC2209` driver (pin-compatible logic interface). On physical hardware, ALWAYS include the `1 kΩ / 2 kΩ` voltage dividers on all 5 `HC-SR04 ECHO` pins and the isolated `5.5 V` servo buck rail!
