"""End-to-end Ideal Cascaded Hybrid Pipeline orchestrating all Stage 2 engines.

Supports 6 explicit pipeline modes through one unified interface so every ablation
and the live FastAPI dashboard run the exact same logic:
- baseline_argmax
- jev_only
- qdrant_only
- vlm_only
- jev_qdrant
- cascaded_hybrid (Ideal Stage 2 Pipeline)
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image
import torch
import torchvision.transforms as T

from calibration import softmax_np
from clutter_detector import ClutterDetectionResult, HybridClutterDetector
from esp32_protocol import SmartBinController
from jev_engine import JEVDiscriminativeEngine
from models import CLASSES, load_checkpoint
from qdrant_engine import QdrantVectorEngine
from vlm_engine import OpenCLIPVLMEngine

STAGE2_ROOT = Path(__file__).resolve().parent.parent


class BackboneRunner:
    """Runs either PyTorch FP32 or ONNX Runtime (FP32 / INT8) in a single forward pass."""

    def __init__(
        self,
        ckpt_path: Path,
        onnx_path: Optional[Path] = None,
    ) -> None:
        self.model, self.ckpt_meta = load_checkpoint(ckpt_path, device="cpu")
        self.temperature = float(self.ckpt_meta.get("optimal_temperature", 1.0))
        self.arch_name = str(self.ckpt_meta["arch_name"])
        self.embed_dim = int(self.ckpt_meta["embed_dim"])
        self.use_onnx = onnx_path is not None and onnx_path.exists()
        self.session: Optional[ort.InferenceSession] = None

        if self.use_onnx:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
            self.input_name = self.session.get_inputs()[0].name

        self.transform = T.Compose(
            [
                T.Resize(256),
                T.CenterCrop(224),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    @torch.inference_mode()
    def infer(self, image: Image.Image) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Return (raw_logits, calibrated_probs, unit_embedding, latency_ms)."""
        t0 = time.perf_counter()
        tensor = self.transform(image.convert("RGB")).unsqueeze(0)
        if self.use_onnx and self.session is not None:
            logits_np, emb_np = self.session.run(None, {self.input_name: tensor.numpy()})
            logits = logits_np[0].astype(np.float32)
            emb = emb_np[0].astype(np.float32)
        else:
            logits_t, emb_t = self.model.forward_with_embedding(tensor)
            logits = logits_t.squeeze(0).numpy().astype(np.float32)
            emb = emb_t.squeeze(0).numpy().astype(np.float32)

        emb = emb / (np.linalg.norm(emb) + 1e-12)
        cal_probs = softmax_np(logits[None, :], temperature=self.temperature)[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return logits, cal_probs, emb, round(latency_ms, 2)


@dataclass
class PipelineConfig:
    mode: str = "cascaded_hybrid"  # baseline_argmax | jev_only | qdrant_only | vlm_only | jev_qdrant | cascaded_hybrid
    conf_threshold: float = 0.65
    margin_threshold: float = 0.12
    min_proto_cosine: float = 0.52
    vlm_escalation_conf: float = 0.78
    vlm_escalation_margin: float = 0.20
    vlm_accept_conf: float = 0.60
    vlm_accept_margin: float = 0.12
    qdrant_top_k: int = 11
    retry_count: int = 1  # default 1 for offline single-shot eval so uncertain routes to Slot 5


class SmartWastePipeline:
    """Unified Stage 2 pipeline connecting detector, edge backbone, JEV, Qdrant, OpenCLIP, and controller."""

    def __init__(
        self,
        backbone: BackboneRunner,
        jev: JEVDiscriminativeEngine,
        qdrant: QdrantVectorEngine,
        controller: SmartBinController,
        clutter_detector: Optional[HybridClutterDetector] = None,
        vlm: Optional[OpenCLIPVLMEngine] = None,
        config: Optional[PipelineConfig] = None,
    ) -> None:
        self.backbone = backbone
        self.jev = jev
        self.qdrant = qdrant
        self.controller = controller
        self.clutter_detector = clutter_detector
        self.vlm = vlm
        self.config = config or PipelineConfig()

    def process_image(
        self,
        image: Image.Image,
        mode: Optional[str] = None,
        run_clutter: bool = True,
        retry_count: Optional[int] = None,
        update_fill: bool = True,
    ) -> dict:
        t_total = time.perf_counter()
        active_mode = mode or self.config.mode
        retries = self.config.retry_count if retry_count is None else retry_count

        # Step 1: Foreground localization & clutter check
        det_res: Optional[ClutterDetectionResult] = None
        crop_img = image.convert("RGB")
        if run_clutter and self.clutter_detector is not None:
            det_res, crop_img = self.clutter_detector.detect(crop_img)
            if det_res.empty_bay or det_res.cluttered:
                decision = self.controller.evaluate_gate(
                    predicted_class="uncertain",
                    confidence=0.0,
                    margin=0.0,
                    max_proto_cosine=1.0,
                    retry_count=retries,
                    cluttered=det_res.cluttered,
                    empty_bay=det_res.empty_bay,
                )
                trace = self.controller.simulate_actuation(decision, update_fill=update_fill)
                total_ms = (time.perf_counter() - t_total) * 1000.0
                return {
                    "mode": active_mode,
                    "detection": det_res.to_dict(),
                    "backbone_ms": 0.0,
                    "jev": None,
                    "qdrant": None,
                    "vlm_escalated": False,
                    "vlm": None,
                    "fused_decision": {"predicted_class": decision.chosen_class, "confidence": 0.0, "margin": 0.0, "max_proto_cosine": 0.0},
                    "controller": self.controller.to_dict(decision, trace),
                    "total_vision_ms": round(total_ms, 2),
                }

        # Handle standalone VLM-only baseline mode
        if active_mode == "vlm_only":
            if self.vlm is None:
                raise RuntimeError("VLM engine not initialized for vlm_only mode")
            v_res = self.vlm.predict(crop_img)
            decision = self.controller.evaluate_gate(
                predicted_class=v_res.predicted_class,
                confidence=v_res.confidence,
                margin=v_res.margin,
                max_proto_cosine=1.0,
                retry_count=retries,
                conf_override=self.config.vlm_accept_conf,
                margin_override=self.config.vlm_accept_margin,
            )
            trace = self.controller.simulate_actuation(decision, update_fill=update_fill)
            total_ms = (time.perf_counter() - t_total) * 1000.0
            return {
                "mode": active_mode,
                "detection": det_res.to_dict() if det_res else None,
                "backbone_ms": 0.0,
                "jev": None,
                "qdrant": None,
                "vlm_escalated": True,
                "vlm": v_res.to_dict(),
                "fused_decision": {
                    "predicted_class": v_res.predicted_class,
                    "confidence": v_res.confidence,
                    "margin": v_res.margin,
                    "max_proto_cosine": 1.0,
                },
                "controller": self.controller.to_dict(decision, trace),
                "total_vision_ms": round(total_ms, 2),
            }

        # Step 2: Single-pass Edge Backbone inference (logits + calibrated probs + unit embedding)
        raw_logits, cal_probs, emb, bb_ms = self.backbone.infer(crop_img)
        raw_probs = softmax_np(raw_logits[None, :], temperature=1.0)[0]

        if active_mode == "baseline_argmax":
            ranked = sorted(zip(CLASSES, raw_probs.tolist()), key=lambda x: x[1], reverse=True)
            pred_cls, conf = ranked[0]
            margin = conf - ranked[1][1]
            # Argmax baseline forces sorting without confidence/margin abstention!
            decision = self.controller.evaluate_gate(
                predicted_class=pred_cls,
                confidence=1.0,
                margin=1.0,
                max_proto_cosine=1.0,
                retry_count=retries,
                conf_override=0.0,
                margin_override=0.0,
            )
            trace = self.controller.simulate_actuation(decision, update_fill=update_fill)
            total_ms = (time.perf_counter() - t_total) * 1000.0
            return {
                "mode": active_mode,
                "detection": det_res.to_dict() if det_res else None,
                "backbone_ms": bb_ms,
                "jev": None,
                "qdrant": None,
                "vlm_escalated": False,
                "vlm": None,
                "fused_decision": {"predicted_class": pred_cls, "confidence": round(conf, 4), "margin": round(margin, 4), "max_proto_cosine": 1.0},
                "controller": self.controller.to_dict(decision, trace),
                "total_vision_ms": round(total_ms, 2),
            }

        # Step 3: Run JEV and Qdrant engines
        jev_res = self.jev.predict(emb, calibrated_clf_probs=cal_probs)
        qd_res = self.qdrant.query(emb, top_k=self.config.qdrant_top_k)

        if active_mode == "jev_only":
            pred_cls = jev_res.predicted_class
            conf = jev_res.confidence
            margin = jev_res.margin
            max_cos = jev_res.max_proto_cosine
            vlm_escalated = False
            vlm_res = None
        elif active_mode == "qdrant_only":
            pred_cls = qd_res.predicted_class
            conf = qd_res.confidence
            margin = qd_res.margin
            max_cos = qd_res.mean_top3_cosine
            vlm_escalated = False
            vlm_res = None
        else:
            # Fusion of JEV + Qdrant weighted vote
            agree = jev_res.predicted_class == qd_res.predicted_class
            pred_cls = jev_res.predicted_class
            conf = 0.65 * jev_res.confidence + 0.35 * qd_res.confidence
            margin = 0.65 * jev_res.margin + 0.35 * qd_res.margin
            if not agree:
                # Penalize margin when JEV and Qdrant disagree
                margin = min(margin, 0.08)
            max_cos = max(jev_res.max_proto_cosine, qd_res.mean_top3_cosine)
            vlm_escalated = False
            vlm_res = None

            # Step 4: Selective OpenCLIP VLM escalation ONLY on borderline / disagreement / low-similarity
            need_vlm = (
                active_mode == "cascaded_hybrid"
                and self.vlm is not None
                and (
                    not agree
                    or conf < self.config.vlm_escalation_conf
                    or margin < self.config.vlm_escalation_margin
                    or max_cos < self.config.min_proto_cosine
                )
            )
            if need_vlm:
                vlm_escalated = True
                vlm_res = self.vlm.predict(crop_img)
                # Blend fast edge fusion with VLM semantic reasoning
                # Especially protective if VLM detects non-recyclable trash/organic/textile!
                if vlm_res.predicted_class == "trash" and vlm_res.confidence >= 0.50:
                    pred_cls = "trash"
                    conf = max(conf * 0.5 + 0.5 * vlm_res.confidence, vlm_res.confidence)
                    margin = vlm_res.margin
                else:
                    # Combine class probabilities from JEV and VLM
                    combined_probs = {
                        c: 0.55 * jev_res.all_probs.get(c, 0.0) + 0.45 * vlm_res.all_probs.get(c, 0.0)
                        for c in CLASSES
                    }
                    ranked = sorted(combined_probs.items(), key=lambda x: x[1], reverse=True)
                    pred_cls, conf = ranked[0]
                    margin = conf - ranked[1][1]
                    # If fast edge flagged strong OOD (very low prototype cosine), keep OOD caution
                    if max_cos < self.config.min_proto_cosine - 0.05:
                        conf = min(conf, 0.52)

        decision = self.controller.evaluate_gate(
            predicted_class=pred_cls,
            confidence=conf,
            margin=margin,
            max_proto_cosine=max_cos,
            retry_count=retries,
            cluttered=False,
            empty_bay=False,
            conf_override=self.config.conf_threshold,
            margin_override=self.config.margin_threshold,
        )
        trace = self.controller.simulate_actuation(decision, update_fill=update_fill)
        total_ms = (time.perf_counter() - t_total) * 1000.0

        return {
            "mode": active_mode,
            "detection": det_res.to_dict() if det_res else None,
            "backbone_ms": bb_ms,
            "jev": jev_res.to_dict(),
            "qdrant": qd_res.to_dict(),
            "vlm_escalated": vlm_escalated,
            "vlm": vlm_res.to_dict() if vlm_res else None,
            "fused_decision": {
                "predicted_class": pred_cls,
                "confidence": round(float(conf), 4),
                "margin": round(float(margin), 4),
                "max_proto_cosine": round(float(max_cos), 4),
            },
            "controller": self.controller.to_dict(decision, trace),
            "total_vision_ms": round(total_ms, 2),
        }
