"""Leakage-free dataset preparation and realistic clutter/empty-bay benchmark generation.

Prepares:
1. TrashNet (6 ID classes: plastic, paper, cardboard, metal, glass, trash) -> 70/15/15 stratified splits
2. RealWaste ID (6 matching ID classes) -> 70/15/15 stratified splits
3. RealWaste OOD (Food Organics, Vegetation, Textile Trash) -> true Slot-5 OOD stress test
4. Combined multi-domain splits (union of TrashNet + RealWaste ID splits without crossing splits)
5. 300-frame Clutter & Empty-Bay Benchmark built strictly from held-out test images (zero leakage)
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageEnhance
from sklearn.model_selection import train_test_split

from models import CLASSES, CLASS_TO_IDX

STAGE2_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = STAGE2_ROOT / "data"
SPLITS_DIR = DATA_DIR / "splits"
CLUTTER_DIR = DATA_DIR / "clutter_benchmark"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

REALWASTE_ID_MAP: Dict[str, str] = {
    "plastic": "plastic",
    "paper": "paper",
    "cardboard": "cardboard",
    "metal": "metal",
    "glass": "glass",
    "miscellaneous trash": "trash",
}

REALWASTE_OOD_CLASSES = {
    "food organics": "food_organics",
    "vegetation": "vegetation",
    "textile trash": "textile_trash",
}


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_trashnet(root: Path) -> Tuple[List[dict], int]:
    records: List[dict] = []
    seen_hashes = set()
    dup_count = 0

    for p in sorted(root.rglob("*")):
        if not p.is_file() or "__MACOSX" in p.parts or p.name.startswith("._"):
            continue
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        cls_name = p.parent.name.strip().lower()
        if cls_name not in CLASS_TO_IDX:
            continue
        md5 = compute_md5(p)
        if md5 in seen_hashes:
            dup_count += 1
            continue
        seen_hashes.add(md5)
        records.append(
            {
                "sample_id": f"trashnet_{cls_name}_{p.stem}",
                "path": str(p.relative_to(STAGE2_ROOT)),
                "label": cls_name,
                "label_idx": CLASS_TO_IDX[cls_name],
                "source": "trashnet",
                "md5": md5,
            }
        )
    return records, dup_count


def scan_realwaste(root: Path) -> Tuple[List[dict], List[dict], int]:
    id_records: List[dict] = []
    ood_records: List[dict] = []
    seen_hashes = set()
    dup_count = 0

    for p in sorted(root.rglob("*")):
        if not p.is_file() or "__MACOSX" in p.parts or p.name.startswith("._"):
            continue
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        raw_cls = p.parent.name.strip().lower()
        md5 = compute_md5(p)
        if md5 in seen_hashes:
            dup_count += 1
            continue
        seen_hashes.add(md5)

        if raw_cls in REALWASTE_ID_MAP:
            cls_name = REALWASTE_ID_MAP[raw_cls]
            id_records.append(
                {
                    "sample_id": f"realwaste_{cls_name}_{p.stem}",
                    "path": str(p.relative_to(STAGE2_ROOT)),
                    "label": cls_name,
                    "label_idx": CLASS_TO_IDX[cls_name],
                    "raw_class": p.parent.name.strip(),
                    "source": "realwaste_id",
                    "md5": md5,
                }
            )
        elif raw_cls in REALWASTE_OOD_CLASSES:
            ood_tag = REALWASTE_OOD_CLASSES[raw_cls]
            ood_records.append(
                {
                    "sample_id": f"realwaste_ood_{ood_tag}_{p.stem}",
                    "path": str(p.relative_to(STAGE2_ROOT)),
                    "label": "ood",
                    "ood_subclass": ood_tag,
                    "raw_class": p.parent.name.strip(),
                    "source": "realwaste_ood",
                    "md5": md5,
                }
            )
    return id_records, ood_records, dup_count


def stratified_split(records: List[dict], seed: int = 42) -> dict:
    labels = [r["label_idx"] for r in records]
    train_recs, temp_recs, _, temp_labels = train_test_split(
        records, labels, test_size=0.30, stratify=labels, random_state=seed
    )
    val_recs, test_recs = train_test_split(
        temp_recs, test_size=0.50, stratify=temp_labels, random_state=seed
    )

    # Strict zero-leakage assertions
    tr_paths = {r["path"] for r in train_recs}
    va_paths = {r["path"] for r in val_recs}
    te_paths = {r["path"] for r in test_recs}
    assert tr_paths.isdisjoint(va_paths) and tr_paths.isdisjoint(te_paths) and va_paths.isdisjoint(te_paths), "Path overlap!"

    tr_hashes = {r["md5"] for r in train_recs}
    va_hashes = {r["md5"] for r in val_recs}
    te_hashes = {r["md5"] for r in test_recs}
    assert tr_hashes.isdisjoint(va_hashes) and tr_hashes.isdisjoint(te_hashes) and va_hashes.isdisjoint(te_hashes), "Hash overlap!"

    return {
        "train": train_recs,
        "val": val_recs,
        "test": test_recs,
        "counts": {
            "total": len(records),
            "train": len(train_recs),
            "val": len(val_recs),
            "test": len(test_recs),
            "by_class_total": dict(Counter(r["label"] for r in records)),
        },
    }


def _make_intake_bay_bg(size: Tuple[int, int], rng: random.Random, np_rng: np.random.Generator) -> Image.Image:
    """Create a realistic diffused-LED matte enclosure surface with subtle radial vignette."""
    w, h = size
    base_val = rng.randint(195, 228)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * (0.5 + rng.uniform(-0.06, 0.06)), h * (0.5 + rng.uniform(-0.06, 0.06))
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (0.65 * max(w, h))
    vignette = np.clip(1.0 - 0.16 * (dist ** 2), 0.78, 1.04)

    tint = np.array([rng.uniform(-4, 4), rng.uniform(-4, 4), rng.uniform(-4, 4)], dtype=np.float32)
    bg = np.clip(base_val * vignette[:, :, None] + tint[None, None, :], 120, 248)
    noise = np_rng.normal(0.0, rng.uniform(1.5, 4.0), size=(h, w, 3))
    bg = np.clip(bg + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(bg, mode="RGB")


def _extract_object_rgba(img_path: Path, target_box: Tuple[int, int], rng: random.Random) -> Image.Image:
    """Extract foreground waste item with clean soft alpha mask for bay compositing."""
    img = Image.open(img_path).convert("RGB")
    img = img.rotate(rng.uniform(-28, 28), expand=True, fillcolor=(235, 235, 235))
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.90, 1.12))
    img.thumbnail(target_box, Image.Resampling.LANCZOS)

    arr = np.asarray(img)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]], axis=0)
    bg_med = np.median(border, axis=0)
    dist = np.linalg.norm(lab - bg_med[None, None, :], axis=2)

    # If border matches uniform studio background (e.g. TrashNet), mask out background smoothly;
    # otherwise (e.g. RealWaste textured table), use rounded soft border crop.
    border_std = float(np.std(dist[:10]))
    if float(np.mean(dist < 16.0)) > 0.12 and border_std < 18.0:
        alpha = np.clip((dist - 14.0) * 16.0, 0, 255).astype(np.uint8)
        alpha = cv2.GaussianBlur(alpha, (5, 5), 0)
    else:
        ah, aw = arr.shape[:2]
        alpha = np.full((ah, aw), 255, dtype=np.uint8)
        alpha[:4, :] = 0
        alpha[-4:, :] = 0
        alpha[:, :4] = 0
        alpha[:, -4:] = 0
        alpha = cv2.GaussianBlur(alpha, (7, 7), 0)

    rgba = Image.fromarray(np.dstack([arr, alpha]), mode="RGBA")
    return rgba


def build_clutter_benchmark(
    test_pool: List[dict], out_dir: Path, seed: int = 42
) -> dict:
    """Build 300 realistic evaluation frames strictly from held-out test images."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    canvas_size = (480, 480)
    manifest_frames: List[dict] = []

    # 1. 120 Single-Item intake bay frames
    single_samples = [rng.choice(test_pool) for _ in range(120)]
    for i, rec in enumerate(single_samples):
        bg = _make_intake_bay_bg(canvas_size, rng, np_rng)
        obj = _extract_object_rgba(STAGE2_ROOT / rec["path"], (250, 250), rng)
        px = rng.randint(85, max(86, canvas_size[0] - obj.width - 85))
        py = rng.randint(85, max(86, canvas_size[1] - obj.height - 85))
        bg.paste(obj, (px, py), obj)

        fname = f"single_{i:03d}_{rec['label']}.jpg"
        fpath = out_dir / fname
        bg.save(fpath, quality=92)
        manifest_frames.append(
            {
                "frame_id": f"single_{i:03d}",
                "path": str(fpath.relative_to(STAGE2_ROOT)),
                "ground_truth_status": "SINGLE_ITEM",
                "cluttered": False,
                "empty_bay": False,
                "expected_label": rec["label"],
                "num_items": 1,
            }
        )

    # 2. 120 Multi-Item cluttered frames (2 or 3 non-identical items placed cleanly apart)
    anchors = [(35, 45), (235, 225), (235, 45), (40, 230)]
    for i in range(120):
        bg = _make_intake_bay_bg(canvas_size, rng, np_rng)
        n_items = 2 if i < 80 else 3
        chosen = rng.sample(test_pool, k=n_items)
        pos_choices = rng.sample(anchors, k=n_items)
        labels_present = []
        for rec, (ax, ay) in zip(chosen, pos_choices):
            obj = _extract_object_rgba(STAGE2_ROOT / rec["path"], (185, 185), rng)
            jx = max(12, min(canvas_size[0] - obj.width - 12, ax + rng.randint(-15, 25)))
            jy = max(12, min(canvas_size[1] - obj.height - 12, ay + rng.randint(-15, 25)))
            bg.paste(obj, (jx, jy), obj)
            labels_present.append(rec["label"])

        fname = f"cluttered_{i:03d}.jpg"
        fpath = out_dir / fname
        bg.save(fpath, quality=92)
        manifest_frames.append(
            {
                "frame_id": f"cluttered_{i:03d}",
                "path": str(fpath.relative_to(STAGE2_ROOT)),
                "ground_truth_status": "CLUTTERED",
                "cluttered": True,
                "empty_bay": False,
                "expected_label": "uncertain",
                "items_present": labels_present,
                "num_items": n_items,
            }
        )

    # 3. 60 Empty-bay / subtle shadow frames
    for i in range(60):
        bg = _make_intake_bay_bg(canvas_size, rng, np_rng)
        fname = f"empty_{i:03d}.jpg"
        fpath = out_dir / fname
        bg.save(fpath, quality=92)
        manifest_frames.append(
            {
                "frame_id": f"empty_{i:03d}",
                "path": str(fpath.relative_to(STAGE2_ROOT)),
                "ground_truth_status": "EMPTY_BAY",
                "cluttered": False,
                "empty_bay": True,
                "expected_label": "empty",
                "num_items": 0,
            }
        )

    return {
        "total_frames": len(manifest_frames),
        "counts": {
            "SINGLE_ITEM": 120,
            "CLUTTERED": 120,
            "EMPTY_BAY": 60,
        },
        "frames": manifest_frames,
    }


def main() -> None:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    tn_records, tn_dups = scan_trashnet(DATA_DIR / "trashnet")
    rw_id_records, rw_ood_records, rw_dups = scan_realwaste(DATA_DIR / "realwaste")

    if len(tn_records) < 2000:
        raise RuntimeError(f"Expected >= 2000 TrashNet images, found {len(tn_records)}")
    if len(rw_id_records) < 2000:
        raise RuntimeError(f"Expected >= 2000 RealWaste ID images, found {len(rw_id_records)}")

    tn_splits = stratified_split(tn_records, seed=42)
    rw_splits = stratified_split(rw_id_records, seed=42)

    # Cross-dataset hash leakage check
    combined_train = tn_splits["train"] + rw_splits["train"]
    combined_val = tn_splits["val"] + rw_splits["val"]
    combined_test = tn_splits["test"] + rw_splits["test"]
    assert {r["md5"] for r in combined_train}.isdisjoint({r["md5"] for r in combined_val})
    assert {r["md5"] for r in combined_train}.isdisjoint({r["md5"] for r in combined_test})
    assert {r["md5"] for r in combined_val}.isdisjoint({r["md5"] for r in combined_test})

    combined_splits = {
        "train": combined_train,
        "val": combined_val,
        "test": combined_test,
        "counts": {
            "total": len(combined_train) + len(combined_val) + len(combined_test),
            "train": len(combined_train),
            "val": len(combined_val),
            "test": len(combined_test),
            "by_class_total": dict(Counter(r["label"] for r in combined_train + combined_val + combined_test)),
        },
    }

    ood_payload = {
        "total": len(rw_ood_records),
        "by_subclass": dict(Counter(r["ood_subclass"] for r in rw_ood_records)),
        "records": rw_ood_records,
    }

    with open(SPLITS_DIR / "trashnet_splits.json", "w", encoding="utf-8") as f:
        json.dump(tn_splits, f, indent=2)
    with open(SPLITS_DIR / "realwaste_id_splits.json", "w", encoding="utf-8") as f:
        json.dump(rw_splits, f, indent=2)
    with open(SPLITS_DIR / "combined_splits.json", "w", encoding="utf-8") as f:
        json.dump(combined_splits, f, indent=2)
    with open(SPLITS_DIR / "realwaste_ood.json", "w", encoding="utf-8") as f:
        json.dump(ood_payload, f, indent=2)

    clutter_manifest = build_clutter_benchmark(combined_test, CLUTTER_DIR, seed=42)
    with open(SPLITS_DIR / "clutter_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(clutter_manifest, f, indent=2)

    summary = {
        "trashnet": {"duplicates_removed": tn_dups, **tn_splits["counts"]},
        "realwaste_id": {"duplicates_removed": rw_dups, **rw_splits["counts"]},
        "realwaste_ood": {"total": ood_payload["total"], "by_subclass": ood_payload["by_subclass"]},
        "combined": combined_splits["counts"],
        "clutter_benchmark": clutter_manifest["counts"],
    }
    with open(SPLITS_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
