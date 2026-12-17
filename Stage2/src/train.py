"""Multi-architecture training, validation selection, and temperature scaling pipeline."""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T

from calibration import evaluate_calibration, fit_temperature_scaling
from models import CLASSES, WasteBackboneClassifier

STAGE2_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = STAGE2_ROOT / "data" / "splits"
CKPT_DIR = STAGE2_ROOT / "weights" / "checkpoints"
TORCH_HOME = STAGE2_ROOT / "weights" / "torch"

os.environ["TORCH_HOME"] = str(TORCH_HOME)
torch.set_num_threads(8)


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class WasteImageDataset(Dataset):
    def __init__(self, records: List[dict], transform: T.Compose) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        rec = self.records[idx]
        img = Image.open(STAGE2_ROOT / rec["path"]).convert("RGB")
        return self.transform(img), int(rec["label_idx"])


def build_transforms() -> Tuple[T.Compose, T.Compose]:
    train_tf = T.Compose(
        [
            T.RandomResizedCrop(224, scale=(0.75, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.3),
            T.RandomRotation(degrees=20),
            T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.04),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            T.RandomErasing(p=0.15, scale=(0.02, 0.14)),
        ]
    )
    eval_tf = T.Compose(
        [
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_tf, eval_tf


@torch.inference_mode()
def collect_outputs(
    model: WasteBackboneClassifier, loader: DataLoader, device: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_logits: List[np.ndarray] = []
    all_embs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    for xb, yb in loader:
        xb = xb.to(device)
        logits, emb = model.forward_with_embedding(xb)
        all_logits.append(logits.cpu().numpy())
        all_embs.append(emb.cpu().numpy())
        all_labels.append(yb.numpy())
    return (
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_embs, axis=0),
        np.concatenate(all_labels, axis=0),
    )


def compute_class_weights(train_records: List[dict]) -> torch.Tensor:
    counts = Counter(r["label_idx"] for r in train_records)
    weights = np.array([1.0 / max(1, counts[i]) for i in range(len(CLASSES))], dtype=np.float64)
    weights = np.sqrt(weights)
    weights = weights / np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32)


def train_single_model(
    arch_name: str,
    split_name: str,
    epochs: int,
    batch_size: int = 32,
    skip_existing: bool = True,
    seed: int = 42,
) -> Path:
    set_seed(seed)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    file_prefix = "multidomain" if split_name == "combined" else split_name
    ckpt_path = CKPT_DIR / f"{file_prefix}_{arch_name}.pt"
    hist_path = CKPT_DIR / f"{file_prefix}_{arch_name}_history.json"

    if skip_existing and ckpt_path.exists():
        print(f"[SKIP] Checkpoint already exists: {ckpt_path}")
        return ckpt_path

    split_file = SPLITS_DIR / f"{split_name}_splits.json"
    with open(split_file, "r", encoding="utf-8") as f:
        splits = json.load(f)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    train_tf, eval_tf = build_transforms()
    train_ds = WasteImageDataset(splits["train"], train_tf)
    val_ds = WasteImageDataset(splits["val"], eval_tf)
    test_ds = WasteImageDataset(splits["test"], eval_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = WasteBackboneClassifier(arch_name=arch_name, num_classes=len(CLASSES), pretrained=True, torch_home=TORCH_HOME)
    backbone_params, head_params = model.configure_trainable_layers("partial")
    model.to(device)

    class_weights = compute_class_weights(splits["train"]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 3e-4},
            {"params": head_params, "lr": 1e-3},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n{'=' * 78}")
    print(f"Training {arch_name} on {split_name} | epochs={epochs} | device={device} | params={total_params/1e6:.2f}M (trainable={trainable_params/1e6:.2f}M)")
    print(f"{'=' * 78}")

    best_val_f1 = -1.0
    best_state = None
    history: List[dict] = []
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_seen = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(yb)
            n_seen += len(yb)

        scheduler.step()
        train_loss = running_loss / max(1, n_seen)

        val_logits, _, val_labels = collect_outputs(model, val_loader, device)
        val_preds = np.argmax(val_logits, axis=1)
        val_acc = float(accuracy_score(val_labels, val_preds))
        val_f1 = float(f1_score(val_labels, val_preds, average="macro", zero_division=0))
        ep_sec = time.perf_counter() - ep_t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_acc": round(val_acc, 4),
                "val_macro_f1": round(val_f1, 4),
                "epoch_sec": round(ep_sec, 1),
            }
        )
        print(
            f"  Epoch {epoch:02d}/{epochs:02d} | loss={train_loss:.4f} | val_acc={val_acc:.4f} | val_f1={val_f1:.4f} | {ep_sec:.1f}s"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    total_train_sec = round(time.perf_counter() - t_start, 2)
    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device)

    # Fit temperature scaling on validation logits, then check test calibration
    val_logits, _, val_labels = collect_outputs(model, val_loader, device)
    cal_val = fit_temperature_scaling(val_logits, val_labels)
    opt_t = float(cal_val["optimal_temperature"])

    test_logits, _, test_labels = collect_outputs(model, test_loader, device)
    test_preds = np.argmax(test_logits, axis=1)
    test_acc = float(accuracy_score(test_labels, test_preds))
    test_f1 = float(f1_score(test_labels, test_preds, average="macro", zero_division=0))
    cal_test = evaluate_calibration(test_logits, test_labels, opt_t)

    print(
        f"-> Finished {arch_name} ({split_name}) in {total_train_sec:.1f}s | "
        f"Best Val F1={best_val_f1:.4f} | Test Acc={test_acc:.4f} | Test F1={test_f1:.4f} | "
        f"T*={opt_t:.3f} (Test ECE: {cal_test['ece_before']:.4f} -> {cal_test['ece_after']:.4f})"
    )

    payload = {
        "arch_name": arch_name,
        "split_name": split_name,
        "num_classes": len(CLASSES),
        "classes": CLASSES,
        "embed_dim": model.embed_dim,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "optimal_temperature": opt_t,
        "best_val_macro_f1": round(best_val_f1, 4),
        "test_acc": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "val_calibration": cal_val,
        "test_calibration": cal_test,
        "train_time_sec": total_train_sec,
        "state_dict": best_state,
    }
    torch.save(payload, ckpt_path)

    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "arch_name": arch_name,
                "split_name": split_name,
                "best_val_macro_f1": round(best_val_f1, 4),
                "test_acc": round(test_acc, 4),
                "test_macro_f1": round(test_f1, 4),
                "optimal_temperature": opt_t,
                "train_time_sec": total_train_sec,
                "history": history,
            },
            f,
            indent=2,
        )
    return ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 2 waste classification backbones")
    parser.add_argument("--arch", type=str, required=True, help="Architecture name or 'all_trashnet'")
    parser.add_argument("--split", type=str, default="trashnet", choices=["trashnet", "realwaste_id", "combined"])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-skip", action="store_true")
    args = parser.parse_args()

    if args.arch == "all_trashnet":
        plan = [
            ("mobilenet_v3_small", 10),
            ("shufflenet_v2_x1_0", 10),
            ("resnet18", 10),
            ("mobilenet_v3_large", 8),
            ("convnext_tiny", 6),
        ]
        for arch, ep in plan:
            train_single_model(arch, "trashnet", ep, batch_size=args.batch_size, skip_existing=not args.no_skip)
    else:
        train_single_model(args.arch, args.split, args.epochs, batch_size=args.batch_size, skip_existing=not args.no_skip)


if __name__ == "__main__":
    main()
