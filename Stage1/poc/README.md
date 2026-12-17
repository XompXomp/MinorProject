# Smart Waste Sorting Bin — Minor Project Software Feasibility PoC

> **Scope Notice:** This `poc/` directory is a **preliminary software-only feasibility sanity check** for the Minor Project. It verifies real CPU execution of **YOLOv8n detection**, **MobileNetV3-Small feature extraction**, **Qdrant vector similarity matching**, **JEV-style discriminative confidence gating**, and the **5-compartment rotary carousel controller state machine** on synthetic test frames.
>
> **Major Project Plan (Next Semester):** Acquire the physical camera module, LED-lit intake enclosure, ESP32 + NEMA-17 stepper + servo flap hardware, collect local bin-camera images alongside TrashNet/TACO/RealWaste, train/benchmark the vision models, and evaluate live end-to-end physical sorting accuracy.

## 5-Compartment Physical Layout (`disposal_rules.json`)
| Slot | Compartment | Carousel Angle | Mapped Waste Classes |
|---|---|---|---|
| 1 | Plastic | 0° | `plastic` |
| 2 | Paper / Cardboard | 72° | `paper`, `cardboard` |
| 3 | Metal | 144° | `metal` |
| 4 | Glass | 216° | `glass` |
| 5 | General / Uncertain (Fallback) | 288° | `trash`, low-confidence rejections |

## Running the Software Feasibility Check
```bash
MPLCONFIGDIR=/tmp/mpl YOLO_CONFIG_DIR=/tmp/ultralytics python3 poc/run_feasibility_test.py
```

Outputs are saved to `poc/outputs/feasibility_report.json`.
