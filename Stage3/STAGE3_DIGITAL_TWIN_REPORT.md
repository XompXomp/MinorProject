# Stage 3 Pre-Hardware Digital Twin, CAD, Electronics, Firmware & Full HIL Verification Report

**Project:** Vision-Guided Automated Smart Waste Sorting Bin  
**Scope:** Complete pre-hardware engineering & full-stack verification package built before buying/wiring physical components  
**Verification Status:** **`39/39` automated checks passing** (`23/23` native C++17 ESP32 firmware tests + `7/7` Stage 2 pipeline regression tests + `9/9` Stage 3 digital-twin/HIL tests), **`10/10` Python↔C++ CRC-16 parity**, **OpenCASCADE static + multi-pose kinematic sweeps (`0.0 mm³` interference)**, **FDM bed-printability DFM PASSED**, **150-trial POSIX-PTY HIL chaos endurance PASSED**, and **live Chrome E2E dashboard verification PASSED**.

---

## 1. Executive Summary — 8 Real Hardware & Software Defects Caught Before Ordering Parts

1. **Direct-Drive NEMA-17 Would Stall (`FoS = 0.11×`):** From the exact STEP volume (`2.128 L` PETG → `2.702 kg` drum) + `1.5 kg` asymmetric glass payload (`I_total = 0.09466 kg·m²`), a fast `0.78 s` `144°` move needs `2.01 N·m`. Upgraded to **4:1 GT2 (`20T→80T`) + High-Torque NEMA-17 48 mm (`0.59 N·m` holding) + smooth `1.60 s` ramp** → **`1.32 N·m` vs. `0.49 N·m` required (`FoS = 2.70×`)**, **`2292.6 ms / 2500 ms`** cycle.
2. **Trapdoor Swing Collision & Hinge Kinematics:** Relocated hinge pivot coplanar with the underside of `trapdoor_flap` (`X = 41.0, Z = 498.0`) and raised `LOWER_H = 500 mm` (`DIVIDER_H = 310 mm`), yielding **`0.0 mm³` collision across `0°–85°`** and **`15.73 mm` clearance** above the rotating drum rim at `85°` full open.
3. **Wide Flat Cardboard Divider Straddle (`5,553.6 mm³` caught in 3D drop sweep):** Dropping a flat `110×130×25 mm` box horizontally at `X = 122 mm` hits the `±36°` divider apex; inserting edge-first (`110×25×140 mm`) or smaller flat (`90×110×25 mm` at `R = 140 mm`) clears cleanly with **`0.0 mm³`** overlap.
4. **HC-SR04 5 V Echo vs. 3.3 V ESP32 GPIOs:** Added `1 kΩ / 2 kΩ ±1%` dividers (`3.304–3.349 V`, `0.67%` error) and external `10 kΩ` pull-ups on input-only `GPIO36/39`.
5. **Underdamped ESP32 LC Filter (`Q = 3.51`, `+11.00 dB` peaking @ `10.71 kHz`):** Prescribed parallel RC snubber (`C_d = 188 µF`, `R_d = 0.32 Ω`).
6. **UART Literal `\\n` Framing Bug + Static CAD Collisions:** Fixed `build_uart_sort_packet()` to emit `\n`, eliminated 2 static B-Rep collisions (`704 mm³` Hall bracket, `504.5 mm³` hinge pin) + 6 floating sub-solids.
7. **Cold-Start Concurrent `qdrant_db/` Lock Race (Caught by Live Browser E2E!):** Parallel `fetch()` calls on cold start raced two FastAPI worker threads into `AppState.ensure_loaded()`, causing a transient HTTP 500 on `/api/rules` plus a `/favicon.ico` 404. Fixed cleanly with a double-checked `threading.Lock()` in [server.py](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage2/app/server.py) and an inline SVG favicon in [index.html](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage2/app/static/index.html).
8. **Natural Slot 5 Saturation Under Chaos Test:** Running 150 real interleaved trials naturally filled Slot 5 to `≥ 90%`, confirming `BIN_FULL_ALERT` safety triggers properly once both target and fallback compartments fill up.

---

## 2. Parametric 3D CAD, Kinematic Sweeps & FDM Printability (`Stage3/cad/`)

- **Static Assembly Audit (`gemcad_check_step`):** [smart_bin_assembly.step](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/cad/smart_bin_assembly.step) (`1.32 MB`, ISO-10303-21) — **`7/7` valid closed solids**, `0` collisions, `0` floating solids, `1` connected component, `bbox = 505 × 460 × 796 mm`.
- **Showcase & Fabrication Exports:**
  - [smart_bin_open_drop_pose.step](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/cad/smart_bin_open_drop_pose.step) (carousel at `72°`, trapdoor open `85°`, 3D PET bottle mid-drop)
  - [smart_bin_exploded.step](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/cad/smart_bin_exploded.step) (all 7 sub-assemblies exploded vertically along `+Z`)
  - [laser_cut_panels.dxf](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/cad/laser_cut_panels.dxf) (`CUT_OUTER`, `CUT_INNER`, `ENGRAVE_LABELS`)
  - Standalone FDM STEPs: [trapdoor_flap.step](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/cad/fab_pack/trapdoor_flap.step) & [top_lid.step](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/cad/fab_pack/top_lid.step)
  - Stale leftover `solid_7..12.stl` files cleaned; only `solid_0..6.stl` remain.

### Multi-Pose 3D Kinematic Sweep ([kinematic_sweep_report.json](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/reports/kinematic_sweep_report.json))
| Sweep Test | Poses / Items Verified | Max Overlap (mm³) | Result |
|---|---|---:|---|
| **Carousel Rotation** | `0°, 36°, 72°, 144°, 216°, 288°` vs base/shell/deck | **`0.0`** | **ALL CLEAR** |
| **Trapdoor Downward Swing** | `0°, 15°, 30°, 45°, 60°, 85°` vs deck/drum | **`0.0`** (`15.73 mm` @ `85°`) | **ALL CLEAR** |
| **3D Falling Item Chute Sweep** | 500 ml PET bottle, 330 ml Alu can, edge-first cardboard, small flat cardboard (`90×110`) | **`0.0`** | **ALL CLEAR** |
| *Wide Flat Cardboard Finding* | `110×130×25` flat at `X=122` | *`5553.61`* | *Mitigation: insert edge-first* |

### FDM Bed-Printability DFM (`gemcad_check_step`, `process="fdm"`, `print_up=[0,0,-1]`)
- **`trapdoor_flap.step` (flipped flat):** **`PASSED`** — `min_wall = 3.985 mm` (`≥ 1.2`), overhang **`0.56%`** (`≤ 5.0%`), `0` sharp slivers.
- **`top_lid.step` (flipped flat):** **`PASSED`** — `min_wall = 4.000 mm` (`≥ 1.2`), overhang **`0.08%`** (`≤ 5.0%`), `0` sharp slivers.

---

## 3. Native C++17 ESP32 Firmware Compilation & Tests (`Stage3/firmware/`)

Directly compiled the **real** [main.cpp](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/firmware/esp32_smart_bin/src/main.cpp), [pins.h](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/firmware/esp32_smart_bin/include/pins.h), and [protocol.h](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/firmware/esp32_smart_bin/include/protocol.h) via **`clang++ -std=c++17 -Wall -Wextra -Werror`** against lightweight Arduino/AccelStepper/Servo/NeoPixel test shims ([test_firmware_native.cpp](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/firmware/native_test/test_firmware_native.cpp)):
- **Result ([firmware_native_test_report.json](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/reports/firmware_native_test_report.json)):** **`23 passed, 0 failed` (`0` compiler warnings)**
- **Verified Behaviors:** Boot safety (`PIN_EN=HIGH`, servo `0°`, white LED), `$HOME` Hall ACK + timeout NACK, shortest-path wrap-around (`0→288° = -2560 steps`, `288→72° = +5120 steps`), servo open/close, **median-of-5 ultrasonic spike rejection** (`{400,27,27,27,400 cm} → 50.0%`), bad CRC/slot/args NACKs, `$FILL_DATA`, `$STATUS_DATA`, `$ESTOP` disable + `$SORT` block + `$HOME` recovery.
- **Cross-Language CRC-16 Parity:** **`10/10` vectors 100% identical** between compiled C++ firmware binary and Python [esp32_protocol.py](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage2/src/esp32_protocol.py).

---

## 4. Mechatronics Dynamics, Electronics, Real `ngspice-41`, CalculiX FEA, MuJoCo & KiCad PCB

![Mechatronics Dynamics & FOV Analysis](reports/figures/fig_mechatronics_analysis.png)
![Wiring & Power Tree Schematic](electronics/smart_bin_wiring_diagram.png)
![Real ngspice-41 SPICE Waveforms](reports/figures/fig_ngspice_waveforms.png)
![MuJoCo 4.2.0 3D Drop Physics](reports/figures/fig_mujoco_drop_physics.png)

- **Dynamics ([mechatronics_report.json](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/reports/mechatronics_report.json)):** `2.702 kg` drum, `I_total = 0.09466 kg·m²`, **4:1 GT2 + NEMA-17 48 mm HT (`FoS = 2.70×`)**, MG996R flap (`FoS = 1.21× @ 5.5 V`), `90° DFOV` (`424×318 mm` at tray), worst-case cycle **`2292.6 ms / 2500 ms`**.
- **Real `ngspice-41` Batch Simulations ([ngspice_sim_report.json](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/reports/ngspice_sim_report.json)):**
  - `buck_servo_5v5.cir`: **`vout_avg = 5.4461 V`**, `108.98 mVpp`, `il_peak = 3.6665 A`
  - `buck_logic_5v1.cir`: **`vout_avg = 4.9912 V`**, `47.00 mVpp`, `il_peak = 5.5377 A`
  - `hcsr04_echo_divider.cir`: **`vout_at_5v = 3.3333 V`**
  - `esp32_rail_filter.cir` (unsnubbed): **`+11.003 dB` peaking @ `10.59 kHz`** (`mag = 3.549×`)
  - `esp32_rail_filter_snubbed.cir` (`188 µF + 0.32 Ω` RC damper): **`+1.001 dB` peaking @ `5.31 kHz`** (**`-10.002 dB` reduction!**)
- **Real `Gmsh 4.15.2 + CalculiX ccx 2.24` 3D `C3D10` FEA ([calculix_fea_report.json](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/reports/calculix_fea_report.json)):**
  - Trapdoor Flap (`10 N` / `1.0 kg` bottle, `8,850` `C3D10` tets): **`14.28 MPa`** von Mises, `3.71 mm` tip deflection, **`SF = 3.501×`** (`fea_trust = trusted`, `0.0%` equilibrium error)
  - Top Camera Lid (`5 N`, `23,242` `C3D10` tets, conservative cantilever BC): **`1.12 MPa`**, `3.18 mm`, **`SF = 44.505×`** (`fea_trust = trusted`, `0.0%` equilibrium error)
- **Real `MuJoCo 4.2.0` 3D Rigid-Body Drop Physics ([mujoco_drop_report.json](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/reports/mujoco_drop_report.json)):** **`4/4` items landed strictly inside Slot 1 (`±36°`)**: `pet_bottle_500ml` (`-2.8°`, `0.593 s`), `alu_can_330ml` (`0.0°`, `0.433 s`), `glass_bottle_330ml` (`-1.6°`, `0.600 s`), `cardboard_edge_first` (`0.0°`, `0.625 s`) — validating our **`650 ms`** firmware flap-open window!
- **Real `KiCad 10.0.9` 2-Layer Carrier PCB ([kicad_pcb_report.json](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/reports/kicad_pcb_report.json), [smart_bin_controller_pcb_3d.png](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/electronics/pcb/smart_bin_controller_pcb_3d.png)):** `104 × 76 mm`, `15` footprints, `75` octilinear tracks, **`0` vias**, **`0` electrical DRC errors**, **`0` unconnected pads** (15 benign embedded-library warnings), full **20-file Gerber/drill pack** (`Stage3/electronics/pcb/gerbers/`) + **3D board `.STEP`** ([smart_bin_controller_pcb.step](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/electronics/pcb/smart_bin_controller_pcb.step)).
- **COTS Pack:** Now **`8/8` complete** with [NEMA-17 STEP](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/cad/cots/cots_8020_openbuilds_nema-nema17-40.step) (`bd_warehouse 0.4.0` installed).

---

## 5. Edge Resource Profiling & OpenCLIP Cache Parity ([edge_profile_report.json](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/reports/edge_profile_report.json))

| Metric | Measured Value | Notes |
|---|---:|---|
| Core Stack Startup (ONNX + JEV + Qdrant) | **`460.8 ms`** | Cold load before VLM |
| Peak RSS (Core Only / With OpenCLIP VLM) | **`777.86 MB` / `2429.39 MB`** | Confirms keeping VLM selective/cached on 4 GB edge boards |
| `YOLO11n` PyTorch vs ONNX 320 CPU Mean | **`12.10 ms` → `7.44 ms`** | `P95 = 7.86 ms` |
| `MobileNetV3-Large` ONNX FP32 Mean | **`4.76 ms`** | `P95 = 5.25 ms` |
| `JEV + Qdrant k-NN` Mean | **`5.80 ms`** | `P95 = 6.47 ms` |
| **Total Fast-Path Latency** | **`18.01 ms`** | **`0.72%`** of `2500 ms` cycle budget |
| OpenCLIP Cached Init vs Live Text Encode | **`1055.7 ms` vs `2233.6 ms`** | **`2.1×` faster**, **`max_abs_diff = 0.0`** (exact parity!) |

---

## 6. 150-Trial Closed-Loop POSIX-PTY HIL Chaos Endurance Test ([hil_endurance_150trials.json](file:///Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/reports/hil_endurance_150trials.json))

![150-Trial HIL Endurance Test](reports/figures/fig_hil_endurance_150trials.png)

Ran **150 real stratified held-out trials** (`90` ID + `30` RealWaste OOD + `15` Cluttered + `15` Empty Bay) end-to-end across `HybridClutterDetector → ONNX MobileNetV3 → JEV + Qdrant → Selective Cached OpenCLIP → SmartBinController → PosixSerialTransport → Kernel POSIX PTY → VirtualESP32HIL`:
- **Action Distribution:** `66 SORT`, `63 FALLBACK_SLOT_5`, `16 WAIT_ITEM`, `5 BIN_FULL_ALERT`
- **Accuracy & Safety:** ID Accepted Sort Acc **`89.29%`**, Empty-Bay Recall **`100.0%`**, Clutter Safe-Reject **`93.33%`**, OOD/Trash Contam **`13.33%`**, VLM Escalation **`17.33%`**
- **Chaos & Fault Recovery:** **`4` live Slot-1 overflow reroutes to Slot 5**, **`5/5` (`100.0%`) CRC corruption `$NACK,BAD_CRC` recoveries**, **`$ESTOP` + `$HOME` recovery PASSED**
- **Kinematics & Timing:** **`9,864.0°` (`350,720` microsteps)** total travel; Vision `P50/P95/P99 = 28.42 / 59.84 / 74.44 ms`; POSIX PTY RTT **`P50 = 0.09 ms, P95 = 0.11 ms`**; Simulated Total Cycle **`P50 = 1478.54 ms, P95 = 2306.76 ms, Max = 2314.42 ms < 2500 ms` (`100%` under budget!)**

---

## 7. Live Interactive Chrome E2E Dashboard Verification

Verified live against `http://127.0.0.1:8000` (session recording saved at [recording.mp4](file:///Users/Meghraj/.gemini/antigravity/brain/2a7e1ecf-5ff2-4772-9e38-c2e98f136299/recording.mp4)):
- All **8 benchmark figures** rendered (`3360×1500` to `4020×1620`), `0` console errors after cold-start lock fix.
- **Attach Virtual ESP32 HIL:** Connected live on `fd://17`, switched transport `mock → posix_serial`.
- **`$HOME` / `$FILL`:** Verified live `$ACK,HOME,180,6474` and `$FILL_DATA,12.0,12.0,12.0,12.0,12.0,99E2`.
- **Recyclable Sample (`[trashnet] paper`):** `SORT → S2 (72°)`, SVG carousel rotated smoothly, `TX: $SORT,2,72,650,146D` / `RX (CRC=true): $ACK,2,1450,3A41`, S2 fill `12.0% → 14.5%`.
- **Cluttered Sample (`[BAY] CLUTTERED`):** `FALLBACK_SLOT_5 → S5 (288°)`, logged into **Uncertain-Item Review Queue** with 1-click `+Qdrant` button.
- **Rules Editor & Reset:** Confirmed valid JSON (`compartments`, `waste_class_to_slot`) and reset all 5 fill bars to `12.0%`.

---

## 8. Final Automated Verification Scorecard

| Suite | Command | Result |
|---|---|---|
| **Native C++17 ESP32 Firmware** | `/tmp/test_esp32_fw` (`-Wall -Wextra -Werror`) | **`23/23 PASS` (`0` warnings)** |
| **Stage 2 Pipeline Regression** | `python3 -m unittest Stage2/tests/test_pipeline.py -v` | **`7/7 OK` (`5.931 s`)** |
| **Stage 3 Digital Twin, Real Solvers & HIL** | `python3 -m unittest Stage3/tests/test_stage3_hil.py -v` | **`13/13 OK`** |
| **Total Automated Checks** | — | **`43/43 PASS`** |
