"""Vision engines for the Minor Project Software Feasibility PoC.

Includes:
1. FeatureExtractor (MobileNetV3-Small penultimate 576-d L2-normalized embeddings)
2. DiscriminativeDecisionEngine (JEV-style discriminative centroid/margin head)
3. QdrantVectorEngine (Real in-memory Qdrant COSINE vector similarity search)
4. YOLODetectionEngine (Real Ultralytics YOLOv8n foreground detection & clutter check)
5. VLMFallbackStub (Planned Major Project interface for uncertain-item reasoning)
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from ultralytics import YOLO


@dataclass
class DetectionResult:
    num_detections: int
    cluttered: bool
    primary_label: str
    primary_confidence: float
    bbox_xyxy: Optional[List[float]]
    latency_ms: float


@dataclass
class ClassificationResult:
    engine_name: str
    predicted_class: str
    confidence: float
    margin: float
    top_scores: Dict[str, float]
    latency_ms: float


class FeatureExtractor:
    """Extracts 576-d L2-normalized visual embeddings from MobileNetV3-Small."""

    def __init__(self, torch_home: Path) -> None:
        os.environ["TORCH_HOME"] = str(torch_home)
        backbone = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.DEFAULT
        )
        backbone.eval()
        # Keep feature extractor + adaptive avgpool -> 576-d vector
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.flatten = nn.Flatten()
        self.transform = T.Compose(
            [
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    @torch.inference_mode()
    def extract(self, image: Image.Image) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        tensor = self.transform(image.convert("RGB")).unsqueeze(0)
        feat = self.features(tensor)
        pooled = self.avgpool(feat)
        vec = self.flatten(pooled).squeeze(0).numpy().astype(np.float32)
        norm = np.linalg.norm(vec) + 1e-12
        vec = vec / norm
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return vec, round(latency_ms, 2)


class DiscriminativeDecisionEngine:
    """JEV-style discriminative linear/cosine scoring engine with margin gating."""

    def __init__(self, temperature: float = 12.0) -> None:
        self.temperature = temperature
        self.class_prototypes: Dict[str, np.ndarray] = {}

    def fit_prototypes(self, class_vectors: Dict[str, List[np.ndarray]]) -> None:
        for cls_name, vecs in class_vectors.items():
            mean_vec = np.mean(np.stack(vecs, axis=0), axis=0)
            mean_vec = mean_vec / (np.linalg.norm(mean_vec) + 1e-12)
            self.class_prototypes[cls_name] = mean_vec

    def predict(self, embedding: np.ndarray) -> ClassificationResult:
        t0 = time.perf_counter()
        logits = {
            cls_name: float(np.dot(embedding, proto) * self.temperature)
            for cls_name, proto in self.class_prototypes.items()
        }
        names = list(logits.keys())
        vals = np.array([logits[n] for n in names], dtype=np.float64)
        vals = vals - np.max(vals)
        exp_vals = np.exp(vals)
        probs = exp_vals / np.sum(exp_vals)

        ranked = sorted(zip(names, probs.tolist()), key=lambda x: x[1], reverse=True)
        top1_cls, top1_prob = ranked[0]
        top2_prob = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = float(top1_prob - top2_prob)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return ClassificationResult(
            engine_name="JEV-Discriminative-Gate",
            predicted_class=top1_cls,
            confidence=round(float(top1_prob), 4),
            margin=round(margin, 4),
            top_scores={k: round(v, 4) for k, v in ranked[:3]},
            latency_ms=round(latency_ms, 2),
        )


class QdrantVectorEngine:
    """Real Qdrant in-memory vector similarity engine for dynamic prototype matching."""

    COLLECTION_NAME = "waste_prototypes"

    def __init__(self, vector_dim: int = 576) -> None:
        self.client = QdrantClient(":memory:")
        self.client.create_collection(
            collection_name=self.COLLECTION_NAME,
            vectors_config=VectorParams(size=vector_dim, distance=Distance.COSINE),
        )

    def index_references(self, labeled_vectors: List[Tuple[str, str, np.ndarray]]) -> int:
        points = [
            PointStruct(
                id=idx + 1,
                vector=vec.tolist(),
                payload={"waste_class": waste_cls, "sample_id": sample_id},
            )
            for idx, (sample_id, waste_cls, vec) in enumerate(labeled_vectors)
        ]
        self.client.upsert(collection_name=self.COLLECTION_NAME, points=points)
        return len(points)

    def query(self, embedding: np.ndarray, top_k: int = 5) -> ClassificationResult:
        t0 = time.perf_counter()
        response = self.client.query_points(
            collection_name=self.COLLECTION_NAME,
            query=embedding.tolist(),
            limit=top_k,
        )
        hits = response.points
        class_best: Dict[str, float] = {}
        for h in hits:
            cls_name = str(h.payload["waste_class"])
            score = float(h.score)
            if cls_name not in class_best or score > class_best[cls_name]:
                class_best[cls_name] = score

        ranked = sorted(class_best.items(), key=lambda x: x[1], reverse=True)
        top1_cls, top1_score = ranked[0] if ranked else ("uncertain", 0.0)
        top2_score = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = float(top1_score - top2_score)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return ClassificationResult(
            engine_name="Qdrant-Cosine-kNN",
            predicted_class=top1_cls,
            confidence=round(float(top1_score), 4),
            margin=round(margin, 4),
            top_scores={k: round(v, 4) for k, v in ranked[:3]},
            latency_ms=round(latency_ms, 2),
        )


class YOLODetectionEngine:
    """Real YOLOv8n foreground detector used to localize waste items and flag clutter."""

    def __init__(self, weights_path: Path, conf: float = 0.25) -> None:
        self.model = YOLO(str(weights_path))
        self.conf = conf

    def detect(self, image_path: Path) -> Tuple[DetectionResult, Image.Image]:
        img = Image.open(image_path).convert("RGB")
        t0 = time.perf_counter()
        results = self.model.predict(
            source=str(image_path), conf=self.conf, verbose=False, imgsz=320
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        boxes = results[0].boxes if results else None
        if boxes is None or len(boxes) == 0:
            return (
                DetectionResult(
                    num_detections=0,
                    cluttered=False,
                    primary_label="none",
                    primary_confidence=0.0,
                    bbox_xyxy=None,
                    latency_ms=round(latency_ms, 2),
                ),
                img,
            )

        confs = boxes.conf.cpu().numpy()
        xyxys = boxes.xyxy.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        best_idx = int(np.argmax(confs))
        best_box = [round(float(v), 1) for v in xyxys[best_idx]]
        best_conf = round(float(confs[best_idx]), 4)
        best_label = str(self.model.names.get(int(cls_ids[best_idx]), "unknown"))

        x1, y1, x2, y2 = [int(round(v)) for v in xyxys[best_idx]]
        crop = img.crop((max(0, x1), max(0, y1), min(img.width, x2), min(img.height, y2)))
        if crop.width < 16 or crop.height < 16:
            crop = img

        return (
            DetectionResult(
                num_detections=int(len(boxes)),
                cluttered=len(boxes) > 1,
                primary_label=best_label,
                primary_confidence=best_conf,
                bbox_xyxy=best_box,
                latency_ms=round(latency_ms, 2),
            ),
            crop,
        )


class VLMFallbackStub:
    """Interface placeholder for Major Project lightweight VLM reasoning on ambiguous items."""

    def reason(self, reason_for_escalation: str) -> dict:
        return {
            "status": "PLANNED_FOR_MAJOR_PROJECT",
            "model_target": "OpenCLIP / SmolVLM / Qwen2.5-VL (Edge/Hybrid Fallback)",
            "escalation_reason": reason_for_escalation,
            "note": "In the Minor Project PoC, escalated items safely route to Slot 5 (General/Uncertain).",
        }
