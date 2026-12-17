# Smart Waste Sorting Bin — Stage 2

Intensive model training, multi-architecture selection, post-hoc calibration, ONNX edge optimization, clutter/OOD/corruption ablations, persistent Qdrant active learning, OpenCLIP VLM fallback, and FastAPI companion dashboard.

See [STAGE2_REPORT.md](file:///Users/Meghraj/Desktop/minorproject/Stage2/STAGE2_REPORT.md) for full experimental methodology, measured metrics, and all 8 figures.

## Directory Layout
- `config/disposal_rules.json` — Configurable 5-compartment mapping, `max_fill_pct` (`90%`) overflow policy, contamination cost matrix, and gate thresholds.
- `src/download_assets.py` — Downloads TrashNet, RealWaste, torchvision weights, YOLO11n, and OpenCLIP `ViT-B-32`.
- `src/data_prep.py` — MD5 deduplication, leakage-free 70/15/15 splits, RealWaste OOD split, and 300-frame Clutter/Empty-Bay benchmark.
- `src/models.py`, `src/train.py`, `src/calibration.py` — Multi-backbone training & validation Temperature Scaling.
- `src/clutter_detector.py` — `YOLOv8n`, `YOLO11n`, and `Hybrid-YOLO11n+CV` foreground & clutter detectors.
- `src/jev_engine.py`, `src/qdrant_engine.py`, `src/vlm_engine.py`, `src/esp32_protocol.py`, `src/hybrid_pipeline.py` — Core cascaded decision & UART actuation engines.
- `src/export_onnx.py` — ONNX FP32 & selective INT8 export, numerical parity, and latency verification.
- `src/evaluate_suite.py`, `src/generate_plots.py` — Runs Experiments 1–6 and saves metrics (`reports/metrics/`) and 300-DPI figures (`reports/figures/`).
- `app/server.py`, `app/static/index.html` — FastAPI edge control, active-learning Qdrant upsert, and telemetry UI.
- `tests/test_pipeline.py` — Automated verification suite (`7` unit & API integration tests).

## Quick Commands

### 1. Run Automated Verification Suite
```bash
HF_HUB_OFFLINE=1 HF_HOME=/Users/Meghraj/Desktop/minorproject/Stage2/weights/hf \
TORCH_HOME=/Users/Meghraj/Desktop/minorproject/Stage2/weights/torch \
MPLCONFIGDIR=/tmp/mpl YOLO_CONFIG_DIR=/tmp/ultralytics \
python3 -m unittest /Users/Meghraj/Desktop/minorproject/Stage2/tests/test_pipeline.py -v
```

### 2. Launch Companion FastAPI Dashboard
```bash
cd /Users/Meghraj/Desktop/minorproject/Stage2/app
HF_HUB_OFFLINE=1 HF_HOME=/Users/Meghraj/Desktop/minorproject/Stage2/weights/hf \
TORCH_HOME=/Users/Meghraj/Desktop/minorproject/Stage2/weights/torch \
MPLCONFIGDIR=/tmp/mpl YOLO_CONFIG_DIR=/tmp/ultralytics \
uvicorn server:app --host 127.0.0.1 --port 8000
```
Then open `http://127.0.0.1:8000` in your browser to inspect live classifications, Qdrant nearest neighbors, OpenCLIP fallback escalations, active-learning vector indexing, UART frames, and benchmark figures.

### 3. Re-Run Training / ONNX Export / Benchmarks
```bash
# Train on Apple M3 MPS (outside sandbox) or CPU
python3 src/train.py --arch mobilenet_v3_large --split combined --epochs 15

# Export ONNX FP32 & selective INT8
python3 src/export_onnx.py --ckpt weights/checkpoints/multidomain_mobilenet_v3_large.pt --split combined

# Run Experiments 1-6 and regenerate figures
python3 src/evaluate_suite.py --winner mobilenet_v3_large
python3 src/generate_plots.py
```
