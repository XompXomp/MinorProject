"""Real OpenCLIP Vision-Language Model (VLM) fallback engine.

Replaces Stage 1's VLMFallbackStub with an actual cached OpenCLIP ViT-B-32 model
using curated multi-prompt recycling ensembles per waste category plus OOD/soiled prompts.
"""
from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image

PROMPT_ENSEMBLE: Dict[str, List[str]] = {
    "plastic": [
        "a photo of a clear plastic water bottle or PET beverage bottle",
        "a photo of a rigid plastic container, plastic cup, or HDPE bottle",
        "a photo of recyclable plastic packaging waste",
        "a close-up photograph of crushed plastic bottle waste",
    ],
    "paper": [
        "a photo of clean office paper sheets, newspaper, or printed paper",
        "a photo of crumpled white paper, paper bag, or paper flyer",
        "a photo of recyclable dry paper waste",
        "a close-up photograph of notebook paper or magazine pages",
    ],
    "cardboard": [
        "a photo of a corrugated cardboard box or shipping carton",
        "a photo of flattened brown cardboard packaging waste",
        "a photo of recyclable brown paperboard or cardboard scraps",
        "a close-up photograph of corrugated cardboard box material",
    ],
    "metal": [
        "a photo of an aluminum soda can or beverage tin can",
        "a photo of a crushed metal food tin, steel can, or aluminum foil",
        "a photo of recyclable metal container waste",
        "a close-up photograph of shiny metallic scrap or drink can",
    ],
    "glass": [
        "a photo of a transparent or green glass bottle or glass jar",
        "a photo of an empty glass beverage bottle for recycling",
        "a photo of recyclable glass container waste",
        "a close-up photograph of a glass jar or glass bottle",
    ],
    "trash": [
        "a photo of non-recyclable general trash, mixed dirty garbage, or wrapper",
        "a photo of organic food waste, fruit peel, leftover food, or yard leaves",
        "a photo of soiled fabric, old textile cloth, or contaminated disposable waste",
        "a photo of non-recyclable styrofoam, dirty tissue, or mixed municipal refuse",
    ],
}


@dataclass
class VLMResult:
    predicted_class: str
    confidence: float
    margin: float
    top_scores: Dict[str, float]
    all_probs: Dict[str, float]
    latency_ms: float
    model_id: str

    def to_dict(self) -> dict:
        return asdict(self)


class OpenCLIPVLMEngine:
    """Zero-shot OpenCLIP ViT-B-32 classifier used standalone or as selective Stage 2 fallback."""

    def __init__(
        self,
        hf_home: Path,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        temperature: float = 0.04,
        text_cache_path: Path | None = None,
    ) -> None:
        os.environ["HF_HOME"] = str(hf_home)
        os.environ["HF_HUB_OFFLINE"] = "1"
        import open_clip

        self.model_id = f"{model_name} ({pretrained})"
        self.temperature = temperature
        self.classes = list(PROMPT_ENSEMBLE.keys())

        # Prefer direct local cached safetensors path so offline sandbox never hits HuggingFace Hub
        local_weights = list(Path(hf_home).rglob("open_clip_model.safetensors"))
        if local_weights:
            model, _, preprocess = open_clip.create_model_and_transforms(
                model_name, pretrained=str(local_weights[0])
            )
        else:
            try:
                model, _, preprocess = open_clip.create_model_and_transforms(
                    model_name, pretrained=pretrained
                )
            except Exception:
                pretrained = "openai"
                self.model_id = f"{model_name} ({pretrained})"
                model, _, preprocess = open_clip.create_model_and_transforms(
                    model_name, pretrained=pretrained
                )

        model.eval()
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.loaded_from_cache = False
        if text_cache_path is not None and Path(text_cache_path).exists():
            data = np.load(text_cache_path, allow_pickle=False)
            cached_classes = [str(x) for x in data["classes"].tolist()]
            if cached_classes == self.classes:
                self.text_prototypes = torch.from_numpy(data["text_prototypes"].astype(np.float32))
                self.loaded_from_cache = True
            else:
                self.text_prototypes = self._build_text_prototypes()
        else:
            self.text_prototypes = self._build_text_prototypes()

    @torch.inference_mode()
    def _build_text_prototypes(self) -> torch.Tensor:
        class_embs: List[torch.Tensor] = []
        for cls_name in self.classes:
            tokens = self.tokenizer(PROMPT_ENSEMBLE[cls_name])
            feats = self.model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            proto = feats.mean(dim=0)
            proto = proto / proto.norm()
            class_embs.append(proto)
        return torch.stack(class_embs, dim=0)  # (6, D)

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> VLMResult:
        t0 = time.perf_counter()
        img_tensor = self.preprocess(image.convert("RGB")).unsqueeze(0)
        img_feat = self.model.encode_image(img_tensor)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)

        sims = (img_feat @ self.text_prototypes.T).squeeze(0).cpu().numpy().astype(np.float64)
        logits = sims / self.temperature
        logits -= np.max(logits)
        exp_l = np.exp(logits)
        probs = exp_l / np.sum(exp_l)

        ranked = sorted(zip(self.classes, probs.tolist()), key=lambda x: x[1], reverse=True)
        top1_cls, top1_p = ranked[0]
        top2_p = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = float(top1_p - top2_p)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return VLMResult(
            predicted_class=top1_cls,
            confidence=round(float(top1_p), 4),
            margin=round(margin, 4),
            top_scores={k: round(v, 4) for k, v in ranked[:3]},
            all_probs={k: round(v, 5) for k, v in ranked},
            latency_ms=round(latency_ms, 2),
            model_id=self.model_id,
        )
