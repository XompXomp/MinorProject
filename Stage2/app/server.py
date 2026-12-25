"""Companion FastAPI Web Server & Smart Waste Bin Telemetry/Active-Learning/HIL Dashboard."""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import threading
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

STAGE2_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = STAGE2_ROOT.parent
SRC_DIR = STAGE2_ROOT / "src"
STAGE3_SIM = REPO_ROOT / "Stage3" / "sim"
for p in (str(SRC_DIR), str(STAGE3_SIM)):
    if p not in sys.path:
        sys.path.insert(0, p)

from clutter_detector import HybridClutterDetector
from esp32_protocol import MockUARTTransport, PosixSerialTransport, SmartBinController
from hybrid_pipeline import BackboneRunner, PipelineConfig, SmartWastePipeline
from jev_engine import JEVDiscriminativeEngine
from models import CLASSES
from qdrant_engine import QdrantVectorEngine
from vlm_engine import OpenCLIPVLMEngine

RULES_PATH = STAGE2_ROOT / "config" / "disposal_rules.json"
CKPT_DIR = STAGE2_ROOT / "weights" / "checkpoints"
ONNX_DIR = STAGE2_ROOT / "weights" / "onnx"
WEIGHTS_DIR = STAGE2_ROOT / "weights"
HF_HOME = WEIGHTS_DIR / "hf"
TORCH_HOME = WEIGHTS_DIR / "torch"
QDRANT_DIR = STAGE2_ROOT / "qdrant_db"
METRICS_DIR = STAGE2_ROOT / "reports" / "metrics"
FIGURES_DIR = STAGE2_ROOT / "reports" / "figures"
SPLITS_DIR = STAGE2_ROOT / "data" / "splits"
LOG_PATH = STAGE2_ROOT / "reports" / "live_sorting_events.jsonl"
STATIC_DIR = Path(__file__).resolve().parent / "static"

os.environ.setdefault("TORCH_HOME", str(TORCH_HOME))
os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")


class AppState:
    def __init__(self) -> None:
        self.pipeline: Optional[SmartWastePipeline] = None
        self.samples_cache: List[dict] = []
        self.recent_events: List[dict] = []
        self.virtual_hil = None
        self._load_lock = threading.Lock()

    def _find_winner_arch(self) -> str:
        summary_file = METRICS_DIR / "stage2_winner.json"
        if summary_file.exists():
            with open(summary_file, "r", encoding="utf-8") as f:
                return str(json.load(f)["winner_arch"])
        for p in sorted(CKPT_DIR.glob("multidomain_*.pt")):
            return p.stem.replace("multidomain_", "")
        raise RuntimeError("No trained multidomain checkpoint found in Stage2/weights/checkpoints/")

    def ensure_loaded(self) -> SmartWastePipeline:
        if self.pipeline is not None:
            return self.pipeline
        with self._load_lock:
            if self.pipeline is not None:
                return self.pipeline
            return self._load_locked()

    def _load_locked(self) -> SmartWastePipeline:

        arch = self._find_winner_arch()
        ckpt_path = CKPT_DIR / f"multidomain_{arch}.pt"
        onnx_path = ONNX_DIR / f"{arch}_fp32.onnx"
        runner = BackboneRunner(ckpt_path, onnx_path=onnx_path if onnx_path.exists() else None)

        jev_path = CKPT_DIR / f"jev_prototypes_{arch}.json"
        jev = JEVDiscriminativeEngine(class_names=CLASSES)
        if jev_path.exists():
            with open(jev_path, "r", encoding="utf-8") as f:
                jmeta = json.load(f)
            jev.load_serialized_prototypes(jmeta["prototypes"])

        qdrant = QdrantVectorEngine(vector_dim=runner.embed_dim, class_names=CLASSES, storage_path=QDRANT_DIR)
        controller = SmartBinController(rules_path=RULES_PATH, log_path=LOG_PATH)
        clutter_det = HybridClutterDetector(WEIGHTS_DIR / "yolo11n.pt", conf=0.22)
        vlm = OpenCLIPVLMEngine(hf_home=HF_HOME)

        self.pipeline = SmartWastePipeline(
            backbone=runner,
            jev=jev,
            qdrant=qdrant,
            controller=controller,
            clutter_detector=clutter_det,
            vlm=vlm,
            config=PipelineConfig(mode="cascaded_hybrid", retry_count=1),
        )
        return self.pipeline

    def get_curated_samples(self) -> List[dict]:
        if self.samples_cache:
            return self.samples_cache
        samples: List[dict] = []
        if (SPLITS_DIR / "combined_splits.json").exists():
            with open(SPLITS_DIR / "combined_splits.json", "r", encoding="utf-8") as f:
                test_recs = json.load(f)["test"]
            seen_cls = set()
            for r in test_recs:
                key = f"{r['source']}_{r['label']}"
                if key not in seen_cls:
                    seen_cls.add(key)
                    samples.append(
                        {
                            "sample_id": r["sample_id"],
                            "label": f"[{r['source']}] {r['label']}",
                            "true_class": r["label"],
                            "path": r["path"],
                        }
                    )
                if len(samples) >= 12:
                    break
        if (SPLITS_DIR / "realwaste_ood.json").exists():
            with open(SPLITS_DIR / "realwaste_ood.json", "r", encoding="utf-8") as f:
                ood_recs = json.load(f)["records"]
            seen_ood = set()
            for r in ood_recs:
                sub = r["ood_subclass"]
                if sub not in seen_ood:
                    seen_ood.add(sub)
                    samples.append(
                        {
                            "sample_id": r["sample_id"],
                            "label": f"[OOD] {r['raw_class']}",
                            "true_class": "ood",
                            "path": r["path"],
                        }
                    )
        if (SPLITS_DIR / "clutter_benchmark.json").exists():
            with open(SPLITS_DIR / "clutter_benchmark.json", "r", encoding="utf-8") as f:
                c_frames = json.load(f)["frames"]
            for st in ("CLUTTERED", "EMPTY_BAY"):
                for fr in c_frames:
                    if fr["ground_truth_status"] == st:
                        samples.append(
                            {
                                "sample_id": fr["frame_id"],
                                "label": f"[BAY] {st}",
                                "true_class": st.lower(),
                                "path": fr["path"],
                            }
                        )
                        break
        self.samples_cache = samples
        return samples


state = AppState()
app = FastAPI(title="Smart Waste Sorting Bin — Edge Control, Telemetry & HIL API", version="3.0.0")
if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")


def _img_to_b64(img: Image.Image, max_size: int = 320) -> str:
    copy_img = img.convert("RGB").copy()
    copy_img.thumbnail((max_size, max_size))
    buf = io.BytesIO()
    copy_img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_file = STATIC_DIR / "index.html"
    if not html_file.exists():
        return HTMLResponse("<h1>Dashboard UI not built yet.</h1>")
    return HTMLResponse(html_file.read_text(encoding="utf-8"))


@app.get("/api/samples")
def list_samples() -> dict:
    return {"samples": state.get_curated_samples()}


@app.get("/api/rules")
def get_rules() -> dict:
    pipe = state.ensure_loaded()
    pipe.controller.reload_rules()
    return pipe.controller.rules


@app.put("/api/rules")
def update_rules(new_rules: dict) -> dict:
    if "compartments" not in new_rules or "waste_class_to_slot" not in new_rules:
        raise HTTPException(status_code=400, detail="Missing compartments or waste_class_to_slot")
    with open(RULES_PATH, "w", encoding="utf-8") as f:
        json.dump(new_rules, f, indent=2)
    pipe = state.ensure_loaded()
    pipe.controller.reload_rules()
    return {"status": "updated", "rules": pipe.controller.rules}


@app.post("/api/classify")
async def classify_item(
    file: Optional[UploadFile] = File(default=None),
    sample_id: Optional[str] = Form(default=None),
    mode: str = Form(default="cascaded_hybrid"),
) -> dict:
    pipe = state.ensure_loaded()
    if file is not None:
        raw = await file.read()
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        item_label = file.filename or "uploaded_image"
    elif sample_id is not None:
        match = next((s for s in state.get_curated_samples() if s["sample_id"] == sample_id), None)
        if match is None:
            raise HTTPException(status_code=404, detail=f"Unknown sample_id '{sample_id}'")
        img = Image.open(STAGE2_ROOT / match["path"]).convert("RGB")
        item_label = match["label"]
    else:
        raise HTTPException(status_code=400, detail="Provide either an image file or sample_id")

    result = pipe.process_image(img, mode=mode, run_clutter=True, retry_count=1, update_fill=True)
    result["input_label"] = item_label
    result["sample_id"] = sample_id
    result["preview_b64"] = _img_to_b64(img)
    result["fill_levels_pct"] = pipe.controller.fill_levels_pct
    result["qdrant_total_vectors"] = pipe.qdrant.count()

    dec = result["controller"]["gate_decision"]
    event = {
        "event_id": str(uuid.uuid4())[:8],
        "sample_id": sample_id,
        "input_label": item_label,
        "action": dec["action"],
        "chosen_class": dec["chosen_class"],
        "slot_id": dec["slot_id"],
        "slot_name": dec["slot_name"],
        "confidence": dec["confidence"],
        "margin": dec["margin"],
        "vlm_escalated": result["vlm_escalated"],
        "total_vision_ms": result["total_vision_ms"],
    }
    state.recent_events.insert(0, event)
    state.recent_events = state.recent_events[:25]
    if not dec["accepted"]:
        pipe.controller.uncertain_queue.insert(0, event)
        pipe.controller.uncertain_queue = pipe.controller.uncertain_queue[:15]
    pipe.controller.log_event(event)
    return result


class ActiveLearningReq(BaseModel):
    sample_id: Optional[str] = None
    waste_class: str


@app.post("/api/qdrant/add")
async def add_to_qdrant(
    waste_class: str = Form(...),
    sample_id: Optional[str] = Form(default=None),
    file: Optional[UploadFile] = File(default=None),
) -> dict:
    if waste_class not in CLASSES:
        raise HTTPException(status_code=400, detail=f"waste_class must be one of {CLASSES}")
    pipe = state.ensure_loaded()

    if file is not None:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
        sid = f"al_{uuid.uuid4().hex[:8]}"
    elif sample_id is not None:
        match = next((s for s in state.get_curated_samples() if s["sample_id"] == sample_id), None)
        if match is None:
            raise HTTPException(status_code=404, detail=f"Unknown sample_id '{sample_id}'")
        img = Image.open(STAGE2_ROOT / match["path"]).convert("RGB")
        sid = f"al_{sample_id}_{uuid.uuid4().hex[:4]}"
    else:
        raise HTTPException(status_code=400, detail="Provide file or sample_id")

    _, _, emb, _ = pipe.backbone.infer(img)
    pid = pipe.qdrant.upsert_sample(sample_id=sid, waste_class=waste_class, embedding=emb, source="dashboard_active_learning")
    return {
        "status": "indexed",
        "point_id": pid,
        "sample_id": sid,
        "waste_class": waste_class,
        "qdrant_total_vectors": pipe.qdrant.count(),
    }


@app.post("/api/telemetry/reset_fill")
def reset_fill_levels() -> dict:
    pipe = state.ensure_loaded()
    for sid in pipe.controller.fill_levels_pct:
        pipe.controller.fill_levels_pct[sid] = 12.0
    if state.virtual_hil is not None:
        for sid in state.virtual_hil.fills:
            state.virtual_hil.fills[sid] = 12.0
    return {"fill_levels_pct": pipe.controller.fill_levels_pct}


@app.get("/api/telemetry")
def get_telemetry() -> dict:
    pipe = state.ensure_loaded()
    return {
        "arch_name": pipe.backbone.arch_name,
        "using_onnx": pipe.backbone.use_onnx,
        "qdrant_total_vectors": pipe.qdrant.count(),
        "current_angle_deg": pipe.controller.current_angle_deg,
        "transport_mode": pipe.controller.transport.mode_name,
        "fill_levels_pct": pipe.controller.fill_levels_pct,
        "recent_events": state.recent_events,
        "uncertain_queue": pipe.controller.uncertain_queue,
    }


# =============================================================================
# STAGE 3 HIL / SERIAL TRANSPORT ENDPOINTS
# =============================================================================
@app.get("/api/hil/status")
def hil_status() -> dict:
    pipe = state.ensure_loaded()
    port_path = getattr(pipe.controller.transport, "port_path", None)
    return {
        "transport_mode": pipe.controller.transport.mode_name,
        "port_path": port_path,
        "virtual_hil_active": state.virtual_hil is not None,
        "current_angle_deg": pipe.controller.current_angle_deg,
        "fill_levels_pct": pipe.controller.fill_levels_pct,
    }


@app.post("/api/hil/connect_pty")
def hil_connect_pty(port_path: Optional[str] = Form(default=None), mode: str = Form(default="virtual")) -> dict:
    pipe = state.ensure_loaded()
    pipe.controller.transport.close()
    if mode == "mock":
        if state.virtual_hil is not None:
            state.virtual_hil.stop()
            state.virtual_hil = None
        pipe.controller.transport = MockUARTTransport(pipe.controller.fill_levels_pct)
        return {"status": "connected", "transport_mode": "mock", "port_path": None}

    if port_path:
        pipe.controller.transport = PosixSerialTransport(port_path)
        return {"status": "connected", "transport_mode": "posix_serial", "port_path": port_path}

    from virtual_esp32_hil import VirtualESP32HIL

    if state.virtual_hil is None:
        state.virtual_hil = VirtualESP32HIL(fast_mode=True, initial_fills=dict(pipe.controller.fill_levels_pct))
        pty_path = state.virtual_hil.start()
    else:
        pty_path = state.virtual_hil.slave_path
    pipe.controller.transport = PosixSerialTransport(pty_path)
    return {"status": "connected", "transport_mode": "posix_serial", "port_path": pty_path}


@app.post("/api/hil/home")
def hil_home() -> dict:
    pipe = state.ensure_loaded()
    ok, rx = pipe.controller.send_home()
    return {"ok": ok, "current_angle_deg": pipe.controller.current_angle_deg, "rx_frame": rx.strip()}


@app.post("/api/hil/fill")
def hil_fill() -> dict:
    pipe = state.ensure_loaded()
    ok, fills, rx = pipe.controller.sync_fill_levels()
    return {"ok": ok, "fill_levels_pct": fills, "rx_frame": rx.strip()}


@app.get("/api/benchmarks")
def get_benchmarks() -> dict:
    out: Dict[str, object] = {}
    for fname in [
        "stage2_winner.json",
        "onnx_export_report.json",
        "exp1_architecture_benchmark.json",
        "exp2_multidomain_eval.json",
        "exp5_clutter_benchmark.json",
        "exp6_pipeline_ablation.json",
    ]:
        p = METRICS_DIR / fname
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                out[fname.replace(".json", "")] = json.load(f)
    out["figures"] = sorted([p.name for p in FIGURES_DIR.glob("*.png")]) if FIGURES_DIR.exists() else []
    return out
