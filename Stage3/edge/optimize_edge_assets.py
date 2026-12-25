"""ARM64 / Edge Optimization Pipeline for Stage 3.

1. Exports Stage2/weights/yolo11n.pt -> Stage2/weights/onnx/yolo11n_320.onnx (imgsz=320)
   and benchmarks PyTorch vs ONNX Runtime CPU latency.
2. Precomputes & caches static OpenCLIP ViT-B-32 text prompt embeddings to
   Stage3/edge/openclip_text_embeddings.npz so edge devices (RPi 5) do not need
   to keep the text transformer loaded in RAM at runtime.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

STAGE3_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = STAGE3_ROOT.parent
STAGE2_ROOT = REPO_ROOT / "Stage2"
STAGE2_SRC = STAGE2_ROOT / "src"
if str(STAGE2_SRC) not in sys.path:
    sys.path.insert(0, str(STAGE2_SRC))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", str(STAGE2_ROOT / "weights" / "hf"))
os.environ.setdefault("TORCH_HOME", str(STAGE2_ROOT / "weights" / "torch"))
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")


def main() -> None:
    report_path = STAGE3_ROOT / "reports" / "edge_optimization_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    onnx_out_dir = STAGE2_ROOT / "weights" / "onnx"
    onnx_out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export & benchmark YOLO11n -> ONNX (320x320)
    yolo_pt = STAGE2_ROOT / "weights" / "yolo11n.pt"
    yolo_onnx_target = onnx_out_dir / "yolo11n_320.onnx"
    from ultralytics import YOLO
    import onnxruntime as ort

    ym = YOLO(str(yolo_pt))
    dummy_img = np.zeros((320, 320, 3), dtype=np.uint8)
    # Warmup & time PyTorch CPU
    for _ in range(2):
        ym.predict(dummy_img, imgsz=320, verbose=False)
    pt_times = []
    for _ in range(10):
        t0 = time.perf_counter()
        ym.predict(dummy_img, imgsz=320, verbose=False)
        pt_times.append((time.perf_counter() - t0) * 1000.0)

    exported_path = ym.export(format="onnx", imgsz=320, simplify=False, opset=17, verbose=False)
    exp_p = Path(str(exported_path))
    if exp_p.exists() and exp_p != yolo_onnx_target:
        exp_p.replace(yolo_onnx_target)

    # Benchmark ONNX Runtime CPU
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(yolo_onnx_target), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    blob = np.zeros((1, 3, 320, 320), dtype=np.float32)
    for _ in range(2):
        sess.run(None, {in_name: blob})
    ort_times = []
    for _ in range(15):
        t0 = time.perf_counter()
        sess.run(None, {in_name: blob})
        ort_times.append((time.perf_counter() - t0) * 1000.0)

    # 2. Precompute & serialize OpenCLIP text prompt embeddings
    from vlm_engine import OpenCLIPVLMEngine

    vlm = OpenCLIPVLMEngine(hf_home=STAGE2_ROOT / "weights" / "hf")
    text_emb_np = vlm.text_prototypes.detach().cpu().numpy().astype(np.float32)
    npz_path = STAGE3_ROOT / "edge" / "openclip_text_embeddings.npz"
    np.savez_compressed(
        npz_path,
        text_prototypes=text_emb_np,
        classes=np.array(vlm.classes),
    )

    mb_pt = yolo_pt.stat().st_size / (1024 * 1024)
    mb_onnx = yolo_onnx_target.stat().st_size / (1024 * 1024)
    mb_npz = npz_path.stat().st_size / 1024.0
    pt_mean = float(np.mean(pt_times))
    ort_mean = float(np.mean(ort_times))

    report = {
        "yolo11n_export": {
            "source_pt": str(yolo_pt.relative_to(REPO_ROOT)),
            "exported_onnx": str(yolo_onnx_target.relative_to(REPO_ROOT)),
            "imgsz": 320,
            "pt_size_mb": round(mb_pt, 2),
            "onnx_size_mb": round(mb_onnx, 2),
            "pytorch_cpu_mean_ms": round(pt_mean, 2),
            "onnx_cpu_mean_ms": round(ort_mean, 2),
            "onnx_cpu_p95_ms": round(float(np.percentile(ort_times, 95)), 2),
            "speedup_x": round(pt_mean / max(ort_mean, 1e-3), 2),
        },
        "openclip_text_cache": {
            "cache_file": str(npz_path.relative_to(REPO_ROOT)),
            "shape": list(text_emb_np.shape),
            "dtype": str(text_emb_np.dtype),
            "file_size_kb": round(mb_npz, 2),
            "num_classes": len(vlm.classes),
            "edge_ram_benefit": "Allows unloading the OpenCLIP text transformer on RPi 5 (~250 MB saved).",
        },
        "deployment_files": [
            "Stage3/edge/Dockerfile",
            "Stage3/edge/docker-compose.yml",
            "Stage3/edge/smartbin.service",
        ],
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
