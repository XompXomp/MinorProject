"""Real Edge Compute Resource & Latency Profiler (Startup, Peak RSS, ONNX vs PyTorch, OpenCLIP Cache Parity)."""
from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

STAGE3_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = STAGE3_ROOT.parent
STAGE2_ROOT = REPO_ROOT / "Stage2"
sys.path.insert(0, str(STAGE2_ROOT / "src"))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", str(STAGE2_ROOT / "weights" / "hf"))
os.environ.setdefault("TORCH_HOME", str(STAGE2_ROOT / "weights" / "torch"))
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")


def peak_rss_mb() -> float:
    # macOS returns bytes; Linux returns KB
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(ru / (1024 * 1024) if sys.platform == "darwin" else ru / 1024.0, 2)


def main() -> None:
    out_path = STAGE3_ROOT / "reports" / "edge_profile_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(STAGE2_ROOT / "data" / "splits" / "combined_splits.json", "r", encoding="utf-8") as f:
        rec = json.load(f)["test"][0]
    sample_img = Image.open(STAGE2_ROOT / rec["path"]).convert("RGB")
    arr_320 = np.array(sample_img.resize((320, 320)), dtype=np.uint8)
    blob_320 = (arr_320.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)

    # 1. YOLO11n PyTorch vs ONNX 320
    from ultralytics import YOLO
    ym = YOLO(str(STAGE2_ROOT / "weights" / "yolo11n.pt"))
    for _ in range(3):
        ym.predict(arr_320, imgsz=320, verbose=False)
    t_pt = []
    for _ in range(25):
        t0 = time.perf_counter()
        ym.predict(arr_320, imgsz=320, verbose=False)
        t_pt.append((time.perf_counter() - t0) * 1000.0)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    y_sess = ort.InferenceSession(str(STAGE2_ROOT / "weights" / "onnx" / "yolo11n_320.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    y_in = y_sess.get_inputs()[0].name
    for _ in range(3):
        y_sess.run(None, {y_in: blob_320})
    t_yo = []
    for _ in range(30):
        t0 = time.perf_counter()
        y_sess.run(None, {y_in: blob_320})
        t_yo.append((time.perf_counter() - t0) * 1000.0)

    # 2. MobileNetV3-Large ONNX FP32 + JEV + Qdrant
    from hybrid_pipeline import BackboneRunner
    from jev_engine import JEVDiscriminativeEngine
    from models import CLASSES
    from qdrant_engine import QdrantVectorEngine

    t0 = time.perf_counter()
    ckpt_dir = STAGE2_ROOT / "weights" / "checkpoints"
    runner = BackboneRunner(ckpt_dir / "multidomain_mobilenet_v3_large.pt", onnx_path=STAGE2_ROOT / "weights" / "onnx" / "mobilenet_v3_large_fp32.onnx")
    jev = JEVDiscriminativeEngine(class_names=CLASSES)
    with open(ckpt_dir / "jev_prototypes_mobilenet_v3_large.json", "r", encoding="utf-8") as f:
        jev.load_serialized_prototypes(json.load(f)["prototypes"])
    qd = QdrantVectorEngine(vector_dim=runner.embed_dim, class_names=CLASSES, storage_path=STAGE2_ROOT / "qdrant_db")
    startup_core_ms = (time.perf_counter() - t0) * 1000.0

    for _ in range(3):
        _, cp, emb, _ = runner.infer(sample_img)
        jev.predict(emb, calibrated_clf_probs=cp)
        qd.query(emb, top_k=11)

    t_bb, t_jq = [], []
    for _ in range(30):
        _, cp, emb, bb_ms = runner.infer(sample_img)
        t_bb.append(bb_ms)
        t1 = time.perf_counter()
        jev.predict(emb, calibrated_clf_probs=cp)
        qd.query(emb, top_k=11)
        t_jq.append((time.perf_counter() - t1) * 1000.0)
    rss_before_vlm_mb = peak_rss_mb()

    # 3. OpenCLIP text-encoder parity: live vs cached .npz
    from vlm_engine import OpenCLIPVLMEngine
    cache_file = STAGE3_ROOT / "edge" / "openclip_text_embeddings.npz"
    t0 = time.perf_counter()
    vlm_live = OpenCLIPVLMEngine(hf_home=STAGE2_ROOT / "weights" / "hf", text_cache_path=None)
    t_live_load = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    vlm_cached = OpenCLIPVLMEngine(hf_home=STAGE2_ROOT / "weights" / "hf", text_cache_path=cache_file)
    t_cached_load = (time.perf_counter() - t0) * 1000.0

    max_diff = float((vlm_live.text_prototypes - vlm_cached.text_prototypes).abs().max().item())
    t_vlm = []
    for _ in range(10):
        res = vlm_cached.predict(sample_img)
        t_vlm.append(res.latency_ms)

    report = {
        "platform": sys.platform,
        "core_stack_startup_ms": round(startup_core_ms, 1),
        "peak_rss_before_vlm_mb": rss_before_vlm_mb,
        "peak_rss_with_vlm_mb": peak_rss_mb(),
        "yolo11n_pytorch_cpu_ms": {"mean": round(float(np.mean(t_pt)), 2), "p95": round(float(np.percentile(t_pt, 95)), 2)},
        "yolo11n_onnx_320_cpu_ms": {"mean": round(float(np.mean(t_yo)), 2), "p95": round(float(np.percentile(t_yo, 95)), 2)},
        "mobilenetv3_large_onnx_ms": {"mean": round(float(np.mean(t_bb)), 2), "p95": round(float(np.percentile(t_bb, 95)), 2)},
        "jev_plus_qdrant_ms": {"mean": round(float(np.mean(t_jq)), 2), "p95": round(float(np.percentile(t_jq, 95)), 2)},
        "openclip_vlm": {
            "live_init_ms": round(t_live_load, 1),
            "cached_init_ms": round(t_cached_load, 1),
            "loaded_from_cache": vlm_cached.loaded_from_cache,
            "text_prototype_max_abs_diff": max_diff,
            "parity_ok": max_diff < 1e-5,
            "infer_ms": {"mean": round(float(np.mean(t_vlm)), 2), "p95": round(float(np.percentile(t_vlm, 95)), 2)},
        },
        "total_fast_path_est_ms": round(float(np.mean(t_yo)) + float(np.mean(t_bb)) + float(np.mean(t_jq)), 2),
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
