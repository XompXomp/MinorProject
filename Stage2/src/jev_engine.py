"""Upgraded JEV Discriminative Decision Engine with multi-prototype K-means sub-centroids,
calibrated probability fusion, top-1/top-2 margin, and explicit OOD similarity gating.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np
from sklearn.cluster import KMeans


@dataclass
class JEVResult:
    predicted_class: str
    confidence: float
    margin: float
    max_proto_cosine: float
    entropy: float
    top_scores: Dict[str, float]
    all_probs: Dict[str, float]
    latency_ms: float

    def to_dict(self) -> dict:
        return asdict(self)


class JEVDiscriminativeEngine:
    """Multi-prototype discriminative decision head fused with calibrated neural logits."""

    def __init__(
        self,
        class_names: List[str],
        num_sub_prototypes: int = 5,
        proto_temperature: float = 16.0,
        fusion_alpha: float = 0.70,
    ) -> None:
        self.class_names = list(class_names)
        self.num_sub_prototypes = num_sub_prototypes
        self.proto_temperature = proto_temperature
        self.fusion_alpha = fusion_alpha
        self.prototypes: Dict[str, np.ndarray] = {}

    def fit_prototypes(self, class_vectors: Dict[str, List[np.ndarray]], seed: int = 42) -> None:
        """Fit K-means sub-prototypes per class on unit-normalized training embeddings."""
        self.prototypes = {}
        for cls_name in self.class_names:
            vecs = class_vectors.get(cls_name, [])
            if not vecs:
                continue
            mat = np.stack(vecs, axis=0).astype(np.float32)
            # Re-normalize defensively
            norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
            mat = mat / norms
            k = min(self.num_sub_prototypes, len(mat))
            if k <= 1:
                centers = np.mean(mat, axis=0, keepdims=True)
            else:
                km = KMeans(n_clusters=k, random_state=seed, n_init=10)
                km.fit(mat)
                centers = km.cluster_centers_.astype(np.float32)
            c_norms = np.linalg.norm(centers, axis=1, keepdims=True) + 1e-12
            self.prototypes[cls_name] = centers / c_norms

    def get_serialized_prototypes(self) -> Dict[str, List[List[float]]]:
        return {k: v.tolist() for k, v in self.prototypes.items()}

    def load_serialized_prototypes(self, payload: Dict[str, List[List[float]]]) -> None:
        self.prototypes = {k: np.asarray(v, dtype=np.float32) for k, v in payload.items()}

    def predict(
        self,
        embedding: np.ndarray,
        calibrated_clf_probs: Optional[np.ndarray] = None,
    ) -> JEVResult:
        t0 = time.perf_counter()
        emb = embedding.astype(np.float32)
        emb = emb / (np.linalg.norm(emb) + 1e-12)

        class_cosines = []
        for cls_name in self.class_names:
            centers = self.prototypes.get(cls_name)
            if centers is None or len(centers) == 0:
                class_cosines.append(0.0)
            else:
                sims = centers @ emb
                class_cosines.append(float(np.max(sims)))

        cos_arr = np.asarray(class_cosines, dtype=np.float64)
        max_proto_cos = float(np.max(cos_arr))

        scaled = cos_arr * self.proto_temperature
        scaled -= np.max(scaled)
        exp_s = np.exp(scaled)
        proto_probs = exp_s / np.sum(exp_s)

        if calibrated_clf_probs is not None:
            clf_probs = np.asarray(calibrated_clf_probs, dtype=np.float64)
            clf_probs = clf_probs / np.sum(clf_probs)
            fused = self.fusion_alpha * clf_probs + (1.0 - self.fusion_alpha) * proto_probs
        else:
            fused = proto_probs

        fused = fused / np.sum(fused)
        entropy = float(-np.sum(fused * np.log(np.clip(fused, 1e-12, 1.0))))
        ranked = sorted(zip(self.class_names, fused.tolist()), key=lambda x: x[1], reverse=True)
        top1_cls, top1_prob = ranked[0]
        top2_prob = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = float(top1_prob - top2_prob)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return JEVResult(
            predicted_class=top1_cls,
            confidence=round(float(top1_prob), 4),
            margin=round(margin, 4),
            max_proto_cosine=round(max_proto_cos, 4),
            entropy=round(entropy, 4),
            top_scores={k: round(v, 4) for k, v in ranked[:3]},
            all_probs={k: round(v, 5) for k, v in ranked},
            latency_ms=round(latency_ms, 3),
        )
