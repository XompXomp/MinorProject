"""Live Intake-Bay Camera Daemon with Motion-Settle Gating & 2-Stage RE_SCAN Loop.

Supports:
  --camera 0          Live USB / laptop webcam capture (OpenCV)
  --video <path>      Replay pre-recorded intake video
  --synthetic-stream  Automated dry-run over Stage 2 real test/empty/OOD frames
  --hil               Spawns VirtualESP32HIL over a real POSIX PTY for closed-loop actuation
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

STAGE3_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = STAGE3_ROOT.parent
STAGE2_ROOT = REPO_ROOT / "Stage2"
STAGE2_SRC = STAGE2_ROOT / "src"
STAGE3_SIM = STAGE3_ROOT / "sim"
for p in (str(STAGE2_SRC), str(STAGE3_SIM)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", str(STAGE2_ROOT / "weights" / "hf"))
os.environ.setdefault("TORCH_HOME", str(STAGE2_ROOT / "weights" / "torch"))
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")


class MotionSettleGate:
    """Prevents classifying moving hands or rolling items inside the intake bay."""

    def __init__(self, diff_threshold: float = 4.5, required_stable_frames: int = 3) -> None:
        self.diff_threshold = diff_threshold
        self.required_stable_frames = required_stable_frames
        self._prev_gray: Optional[np.ndarray] = None
        self._stable_count = 0

    def update(self, frame_rgb: np.ndarray) -> Tuple[bool, float]:
        gray = cv2.cvtColor(cv2.resize(frame_rgb, (160, 120)), cv2.COLOR_RGB2GRAY).astype(np.float32)
        if self._prev_gray is None:
            self._prev_gray = gray
            self._stable_count = 0
            return False, 99.0
        mad = float(np.mean(np.abs(gray - self._prev_gray)))
        self._prev_gray = gray
        if mad <= self.diff_threshold:
            self._stable_count += 1
        else:
            self._stable_count = 0
        return (self._stable_count >= self.required_stable_frames), round(mad, 3)

    def reset(self) -> None:
        self._prev_gray = None
        self._stable_count = 0


def build_pipeline(use_hil: bool = True):
    from clutter_detector import HybridClutterDetector
    from esp32_protocol import PosixSerialTransport, SmartBinController
    from hybrid_pipeline import BackboneRunner, PipelineConfig, SmartWastePipeline
    from jev_engine import JEVDiscriminativeEngine
    from models import CLASSES
    from qdrant_engine import QdrantVectorEngine
    from vlm_engine import OpenCLIPVLMEngine
    from virtual_esp32_hil import VirtualESP32HIL

    hil = None
    transport = None
    if use_hil:
        hil = VirtualESP32HIL(fast_mode=True)
        pty_path = hil.start()
        transport = PosixSerialTransport(pty_path)

    ckpt_dir = STAGE2_ROOT / "weights" / "checkpoints"
    onnx_path = STAGE2_ROOT / "weights" / "onnx" / "mobilenet_v3_large_fp32.onnx"
    runner = BackboneRunner(ckpt_dir / "multidomain_mobilenet_v3_large.pt", onnx_path=onnx_path)
    jev = JEVDiscriminativeEngine(class_names=CLASSES)
    with open(ckpt_dir / "jev_prototypes_mobilenet_v3_large.json", "r", encoding="utf-8") as f:
        jev.load_serialized_prototypes(json.load(f)["prototypes"])
    qdrant = QdrantVectorEngine(vector_dim=runner.embed_dim, class_names=CLASSES, storage_path=STAGE2_ROOT / "qdrant_db")
    controller = SmartBinController(rules_path=STAGE2_ROOT / "config" / "disposal_rules.json", transport=transport)
    clutter = HybridClutterDetector(STAGE2_ROOT / "weights" / "yolo11n.pt", conf=0.22)
    vlm = OpenCLIPVLMEngine(hf_home=STAGE2_ROOT / "weights" / "hf")
    pipe = SmartWastePipeline(
        backbone=runner,
        jev=jev,
        qdrant=qdrant,
        controller=controller,
        clutter_detector=clutter,
        vlm=vlm,
        config=PipelineConfig(mode="cascaded_hybrid", retry_count=0),
    )
    return pipe, hil


def run_two_stage_cycle(pipe, img_attempt0: Image.Image, img_attempt1: Optional[Image.Image] = None) -> dict:
    """Execute genuine 2-stage RE_SCAN retry cycle: retry_count=0 -> RE_SCAN -> retry_count=1 -> Slot 5."""
    res0 = pipe.process_image(img_attempt0, retry_count=0, update_fill=True)
    dec0 = res0["controller"]["gate_decision"]
    if dec0["action"] != "RE_SCAN":
        return {"retries_used": 0, "attempt_0": dec0, "final_result": res0}

    # Retry once (simulates amber LED prompt -> user repositions item -> 1.5s wait)
    res1 = pipe.process_image(img_attempt1 or img_attempt0, retry_count=1, update_fill=True)
    return {"retries_used": 1, "attempt_0": dec0, "final_result": res1}


def run_synthetic_stream(pipe) -> List[dict]:
    """Run automated dry-run over real empty bay, single recyclable, and cluttered frames."""
    splits_dir = STAGE2_ROOT / "data" / "splits"
    with open(splits_dir / "combined_splits.json", "r", encoding="utf-8") as f:
        id_recs = json.load(f)["test"]
    with open(splits_dir / "clutter_benchmark.json", "r", encoding="utf-8") as f:
        cl_frames = json.load(f)["frames"]

    empty_fr = next(fr for fr in cl_frames if fr["ground_truth_status"] == "EMPTY_BAY")
    clutter_fr = next(fr for fr in cl_frames if fr["ground_truth_status"] == "CLUTTERED")
    single_rec = next(r for r in id_recs if r["label"] == "plastic")

    scenarios = [
        ("EMPTY_BAY", Image.open(STAGE2_ROOT / empty_fr["path"]).convert("RGB")),
        ("SINGLE_PLASTIC", Image.open(STAGE2_ROOT / single_rec["path"]).convert("RGB")),
        ("CLUTTERED_2STAGE", Image.open(STAGE2_ROOT / clutter_fr["path"]).convert("RGB")),
    ]

    results = []
    gate = MotionSettleGate(diff_threshold=4.5, required_stable_frames=2)
    for name, img in scenarios:
        arr = np.array(img)
        gate.reset()
        # Simulate moving frame then 2 settled frames
        moved = np.roll(arr, 18, axis=1)
        gate.update(moved)
        settled = False
        mad = 99.0
        for _ in range(3):
            settled, mad = gate.update(arr)
            if settled:
                break
        cycle = run_two_stage_cycle(pipe, img, img)
        dec = cycle["final_result"]["controller"]["gate_decision"]
        trace = cycle["final_result"]["controller"]["actuation_trace"]
        results.append(
            {
                "scenario": name,
                "motion_settled": settled,
                "final_mad": mad,
                "retries_used": cycle["retries_used"],
                "attempt_0_action": cycle["attempt_0"]["action"],
                "final_action": dec["action"],
                "slot_id": dec["slot_id"],
                "crc_verified": trace["crc_verified"] if trace else None,
                "transport_mode": trace["transport_mode"] if trace else pipe.controller.transport.mode_name,
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Intake-Bay Camera Daemon (Stage 3)")
    parser.add_argument("--camera", type=int, default=None, help="Webcam index (e.g. 0)")
    parser.add_argument("--video", type=str, default=None, help="Replay video file path")
    parser.add_argument("--synthetic-stream", action="store_true", help="Run automated dry-run on Stage 2 test frames")
    parser.add_argument("--hil", action="store_true", default=True, help="Attach VirtualESP32HIL over POSIX PTY")
    args = parser.parse_args()

    pipe, hil = build_pipeline(use_hil=args.hil)
    try:
        if args.synthetic_stream or (args.camera is None and args.video is None):
            out = run_synthetic_stream(pipe)
            print(json.dumps(out, indent=2))
            return

        src = args.video if args.video is not None else args.camera
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {src}")
        gate = MotionSettleGate()
        print("Camera daemon running. Press Ctrl+C to exit.")
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            settled, mad = gate.update(rgb)
            if not settled:
                time.sleep(0.1)
                continue
            cycle = run_two_stage_cycle(pipe, Image.fromarray(rgb))
            dec = cycle["final_result"]["controller"]["gate_decision"]
            print(f"[MAD={mad:.2f}] retries={cycle['retries_used']} -> {dec['action']} (slot={dec['slot_id']}, cls={dec['chosen_class']}, conf={dec['confidence']})")
            gate.reset()
            time.sleep(1.0)
        cap.release()
    finally:
        if pipe.controller.transport:
            pipe.controller.transport.close()
        if hil:
            hil.stop()


if __name__ == "__main__":
    main()
