"""Persistent Qdrant Vector Similarity Engine with distance-weighted k-NN & live adaptation."""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams


@dataclass
class QdrantResult:
    predicted_class: str
    confidence: float
    margin: float
    top1_cosine: float
    mean_top3_cosine: float
    top_scores: Dict[str, float]
    neighbors: List[dict]
    latency_ms: float

    def to_dict(self) -> dict:
        return asdict(self)


class QdrantVectorEngine:
    """On-disk or in-memory Qdrant COSINE vector DB for dynamic waste prototype retrieval."""

    def __init__(
        self,
        vector_dim: int,
        class_names: List[str],
        storage_path: Optional[Path] = None,
        collection_name: str = "stage2_waste_vectors",
        gamma: float = 12.0,
    ) -> None:
        self.vector_dim = vector_dim
        self.class_names = list(class_names)
        self.collection_name = collection_name
        self.gamma = gamma

        if storage_path is not None:
            storage_path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(storage_path))
        else:
            self.client = QdrantClient(":memory:")

        self._ensure_collection(recreate=False)

    def _ensure_collection(self, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.collection_name)
        if exists and recreate:
            self.client.delete_collection(self.collection_name)
            exists = False
        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.vector_dim, distance=Distance.COSINE),
            )

    def count(self) -> int:
        info = self.client.get_collection(self.collection_name)
        return int(info.points_count or 0)

    def index_batch(
        self,
        records: List[Tuple[str, str, np.ndarray, str]],
        recreate: bool = True,
        batch_size: int = 256,
    ) -> int:
        """Index (sample_id, waste_class, embedding, source) tuples into Qdrant."""
        self._ensure_collection(recreate=recreate)
        points: List[PointStruct] = []
        for idx, (sample_id, waste_cls, vec, source) in enumerate(records):
            v = vec.astype(np.float32)
            v = v / (np.linalg.norm(v) + 1e-12)
            pid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{source}:{sample_id}:{idx}"))
            points.append(
                PointStruct(
                    id=pid,
                    vector=v.tolist(),
                    payload={
                        "sample_id": sample_id,
                        "waste_class": waste_cls,
                        "source": source,
                    },
                )
            )
        for start in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[start : start + batch_size],
            )
        return len(points)

    def upsert_sample(
        self,
        sample_id: str,
        waste_class: str,
        embedding: np.ndarray,
        source: str = "active_learning",
    ) -> str:
        """Add or update a single reference vector in Qdrant with zero model retraining."""
        v = embedding.astype(np.float32)
        v = v / (np.linalg.norm(v) + 1e-12)
        pid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{source}:{sample_id}"))
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                PointStruct(
                    id=pid,
                    vector=v.tolist(),
                    payload={
                        "sample_id": sample_id,
                        "waste_class": waste_class,
                        "source": source,
                    },
                )
            ],
        )
        return pid

    def query(self, embedding: np.ndarray, top_k: int = 11) -> QdrantResult:
        t0 = time.perf_counter()
        v = embedding.astype(np.float32)
        v = v / (np.linalg.norm(v) + 1e-12)

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=v.tolist(),
            limit=top_k,
        )
        hits = response.points
        if not hits:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return QdrantResult(
                predicted_class="uncertain",
                confidence=0.0,
                margin=0.0,
                top1_cosine=0.0,
                mean_top3_cosine=0.0,
                top_scores={},
                neighbors=[],
                latency_ms=round(latency_ms, 3),
            )

        class_weights: Dict[str, float] = {c: 0.0 for c in self.class_names}
        neighbors: List[dict] = []
        raw_scores: List[float] = []

        max_s = max(float(h.score) for h in hits)
        for h in hits:
            cls_name = str(h.payload.get("waste_class", "trash"))
            score = float(h.score)
            raw_scores.append(score)
            w = float(np.exp(self.gamma * (score - max_s)))
            class_weights[cls_name] = class_weights.get(cls_name, 0.0) + w
            neighbors.append(
                {
                    "sample_id": str(h.payload.get("sample_id", "")),
                    "waste_class": cls_name,
                    "source": str(h.payload.get("source", "")),
                    "cosine_score": round(score, 4),
                }
            )

        total_w = sum(class_weights.values()) + 1e-12
        probs = {k: v / total_w for k, v in class_weights.items()}
        ranked = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        top1_cls, top1_prob = ranked[0]
        top2_prob = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = float(top1_prob - top2_prob)
        top1_cos = float(raw_scores[0])
        mean_top3_cos = float(np.mean(raw_scores[: min(3, len(raw_scores))]))
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return QdrantResult(
            predicted_class=top1_cls,
            confidence=round(float(top1_prob), 4),
            margin=round(margin, 4),
            top1_cosine=round(top1_cos, 4),
            mean_top3_cosine=round(mean_top3_cos, 4),
            top_scores={k: round(v, 4) for k, v in ranked[:3]},
            neighbors=neighbors[:5],
            latency_ms=round(latency_ms, 3),
        )
