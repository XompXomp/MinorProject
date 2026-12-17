"""Unified multi-architecture waste classification backbones with L2-normalized embeddings.

Every architecture exposes `forward_with_embedding(x) -> (logits, l2_embedding)` so a
single forward pass feeds both the discriminative classifier/JEV head and Qdrant vector DB.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

CLASSES: List[str] = ["plastic", "paper", "cardboard", "metal", "glass", "trash"]
CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(CLASSES)}

ARCH_SPECS: Dict[str, dict] = {
    "mobilenet_v3_small": {"embed_dim": 576, "label": "MobileNetV3-Small"},
    "shufflenet_v2_x1_0": {"embed_dim": 1024, "label": "ShuffleNetV2-1.0x"},
    "resnet18": {"embed_dim": 512, "label": "ResNet-18"},
    "mobilenet_v3_large": {"embed_dim": 960, "label": "MobileNetV3-Large"},
    "convnext_tiny": {"embed_dim": 768, "label": "ConvNeXt-Tiny"},
}


class WasteBackboneClassifier(nn.Module):
    """Backbone feature extractor + linear/MLP head returning both logits and unit embeddings."""

    def __init__(
        self,
        arch_name: str,
        num_classes: int = len(CLASSES),
        pretrained: bool = True,
        torch_home: Path | None = None,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if arch_name not in ARCH_SPECS:
            raise ValueError(f"Unsupported architecture '{arch_name}'. Choose from {list(ARCH_SPECS)}")

        if torch_home is not None:
            os.environ["TORCH_HOME"] = str(torch_home)

        self.arch_name = arch_name
        self.num_classes = num_classes
        self.embed_dim = ARCH_SPECS[arch_name]["embed_dim"]
        self.drop = nn.Dropout(p=dropout)

        if arch_name == "mobilenet_v3_small":
            w = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            base = models.mobilenet_v3_small(weights=w)
            self.backbone = nn.Sequential(base.features, base.avgpool, nn.Flatten())
            self.head = nn.Linear(576, num_classes)
        elif arch_name == "mobilenet_v3_large":
            w = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            base = models.mobilenet_v3_large(weights=w)
            self.backbone = nn.Sequential(base.features, base.avgpool, nn.Flatten())
            self.head = nn.Linear(960, num_classes)
        elif arch_name == "shufflenet_v2_x1_0":
            w = models.ShuffleNet_V2_X1_0_Weights.DEFAULT if pretrained else None
            base = models.shufflenet_v2_x1_0(weights=w)
            self.backbone = nn.Sequential(
                base.conv1,
                base.maxpool,
                base.stage2,
                base.stage3,
                base.stage4,
                base.conv5,
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
            )
            self.head = nn.Linear(1024, num_classes)
        elif arch_name == "resnet18":
            w = models.ResNet18_Weights.DEFAULT if pretrained else None
            base = models.resnet18(weights=w)
            self.backbone = nn.Sequential(
                base.conv1,
                base.bn1,
                base.relu,
                base.maxpool,
                base.layer1,
                base.layer2,
                base.layer3,
                base.layer4,
                base.avgpool,
                nn.Flatten(),
            )
            self.head = nn.Linear(512, num_classes)
        elif arch_name == "convnext_tiny":
            w = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            base = models.convnext_tiny(weights=w)
            # base.classifier is Sequential(LayerNorm2d, Flatten, Linear)
            self.backbone = nn.Sequential(
                base.features,
                base.avgpool,
                base.classifier[0],
                base.classifier[1],
            )
            self.head = nn.Linear(768, num_classes)

    def configure_trainable_layers(self, unfreeze_mode: str = "partial") -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        """Return (backbone_params, head_params) with selective unfreezing for efficient fine-tuning."""
        for p in self.backbone.parameters():
            p.requires_grad = False
        for p in self.head.parameters():
            p.requires_grad = True

        if unfreeze_mode == "full":
            for p in self.backbone.parameters():
                p.requires_grad = True
        elif unfreeze_mode == "partial":
            if self.arch_name == "mobilenet_v3_small":
                features = self.backbone[0]
                for p in features[-5:].parameters():
                    p.requires_grad = True
            elif self.arch_name == "mobilenet_v3_large":
                features = self.backbone[0]
                for p in features[-6:].parameters():
                    p.requires_grad = True
            elif self.arch_name == "shufflenet_v2_x1_0":
                # stage3 (idx 3), stage4 (idx 4), conv5 (idx 5)
                for idx in (3, 4, 5):
                    for p in self.backbone[idx].parameters():
                        p.requires_grad = True
            elif self.arch_name == "resnet18":
                # layer3 (idx 6), layer4 (idx 7)
                for idx in (6, 7):
                    for p in self.backbone[idx].parameters():
                        p.requires_grad = True
            elif self.arch_name == "convnext_tiny":
                features = self.backbone[0]
                for p in features[-2:].parameters():
                    p.requires_grad = True
                for p in self.backbone[2].parameters():  # LayerNorm2d
                    p.requires_grad = True
        elif unfreeze_mode == "head_only":
            pass
        else:
            raise ValueError(f"Unknown unfreeze_mode: {unfreeze_mode}")

        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params = [p for p in self.head.parameters() if p.requires_grad]
        return backbone_params, head_params

    def forward_with_embedding(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raw_feat = self.backbone(x)
        emb = F.normalize(raw_feat, p=2, dim=1)
        logits = self.head(self.drop(raw_feat))
        return logits, emb

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_embedding(x)
        return logits


def load_checkpoint(ckpt_path: Path, device: str = "cpu") -> Tuple[WasteBackboneClassifier, dict]:
    """Load a trained Stage 2 checkpoint into evaluation mode."""
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch_name = payload["arch_name"]
    num_classes = payload.get("num_classes", len(CLASSES))
    model = WasteBackboneClassifier(arch_name=arch_name, num_classes=num_classes, pretrained=False)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload
