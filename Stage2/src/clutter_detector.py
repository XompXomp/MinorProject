"""Foreground localization & clutter detection engines for the enclosed intake bay.

Implements and compares three strategies:
1. YOLOv8nDetector (Stage 1 baseline COCO detector)
2. YOLO11nDetector (Newer Ultralytics YOLO11n COCO detector)
3. HybridClutterDetector (YOLO11n + LAB-space enclosed-bay foreground segmentation)

HybridClutterDetector fixes Stage 1's key limitations:
- Detects empty intake bays (prevents false sorting on empty/shadow frames)
- Detects cluttered multi-item scenes even when COCO YOLO misses non-COCO waste
  (e.g., crumpled paper, aluminum foil, cardboard scraps)
- Produces a tight foreground crop when single-item is confirmed
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO


@dataclass
class ClutterDetectionResult:
    detector_name: str
    status: str  # "SINGLE_ITEM" | "CLUTTERED" | "EMPTY_BAY"
    num_yolo_boxes: int
    num_cv_components: int
    cluttered: bool
    empty_bay: bool
    primary_label: str
    primary_confidence: float
    fg_coverage_pct: float
    bbox_xyxy: Optional[List[float]]
    latency_ms: float

    def to_dict(self) -> dict:
        return asdict(self)


def _box_iou(a: List[float], b: List[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def _count_distinct_boxes(boxes_xyxy: np.ndarray, iou_thresh: float = 0.35) -> List[List[float]]:
    """Collapse heavily overlapping duplicate detections of the same object."""
    kept: List[List[float]] = []
    for box in boxes_xyxy.tolist():
        if all(_box_iou(box, prev) < iou_thresh for prev in kept):
            kept.append(box)
    return kept


def _crop_with_margin(img: Image.Image, bbox: Optional[List[float]], margin_frac: float = 0.08) -> Image.Image:
    if bbox is None:
        return img
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    mx = w * margin_frac
    my = h * margin_frac
    cx1 = max(0, int(round(x1 - mx)))
    cy1 = max(0, int(round(y1 - my)))
    cx2 = min(img.width, int(round(x2 + mx)))
    cy2 = min(img.height, int(round(y2 + my)))
    if (cx2 - cx1) < 24 or (cy2 - cy1) < 24:
        return img
    return img.crop((cx1, cy1, cx2, cy2))


def segment_enclosed_bay_foreground(img_rgb: np.ndarray) -> Tuple[List[List[float]], float]:
    """Segment foreground object(s) against a matte enclosed-bay background using LAB distance.

    Works on real enclosed intake bays AND avoids false triggers when the image is an
    already-cropped close-up item (where borders also contain the object).
    """
    h, w, _ = img_rgb.shape
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Estimate bay background color from a thin outer border ring (top/bottom/left/right 5%)
    bh = max(4, int(h * 0.05))
    bw = max(4, int(w * 0.05))
    border_pixels = np.concatenate(
        [
            lab[:bh, :, :].reshape(-1, 3),
            lab[-bh:, :, :].reshape(-1, 3),
            lab[:, :bw, :].reshape(-1, 3),
            lab[:, -bw:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_median = np.median(border_pixels, axis=0)
    border_mad = float(np.median(np.linalg.norm(border_pixels - bg_median, axis=1)))

    # If border itself is very heterogeneous (typical of already-cropped close-up datasets),
    # use gentle adaptive threshold so we don't hallucinate split parts of one item.
    dist = np.linalg.norm(lab - bg_median[None, None, :], axis=2)
    # Weight chroma difference slightly higher than pure luminance shadow shifts
    chroma_dist = np.linalg.norm(lab[:, :, 1:] - bg_median[None, None, 1:], axis=2)
    score_map = 0.65 * dist + 0.70 * chroma_dist

    thresh = max(18.0, min(42.0, 14.0 + 2.2 * border_mad))
    mask = (score_map > thresh).astype(np.uint8) * 255

    # Ignore extreme 2px frame edge artifacts
    mask[:2, :] = 0
    mask[-2:, :] = 0
    mask[:, :2] = 0
    mask[:, -2:] = 0

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

    fg_coverage = float(np.mean(mask > 0) * 100.0)
    num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    img_area = float(h * w)
    min_comp_area = img_area * 0.025  # >= 2.5% of frame area to be a real object
    boxes: List[List[float]] = []
    areas: List[float] = []

    for lbl in range(1, num_labels):
        x, y, cw, ch, area = stats[lbl]
        if area < min_comp_area:
            continue
        boxes.append([float(x), float(y), float(x + cw), float(y + ch)])
        areas.append(float(area))

    # Sort largest first & merge heavily overlapping boxes
    order = np.argsort(areas)[::-1]
    distinct: List[List[float]] = []
    for idx in order:
        cand = boxes[int(idx)]
        if all(_box_iou(cand, prev) < 0.25 for prev in distinct):
            distinct.append(cand)

    return distinct, fg_coverage


class YOLOBaseDetector:
    """Single-model Ultralytics YOLO detector (YOLOv8n or YOLO11n)."""

    def __init__(self, weights_path: Path, name: str, conf: float = 0.22) -> None:
        self.name = name
        self.model = YOLO(str(weights_path))
        self.conf = conf

    def detect(self, image: Image.Image) -> Tuple[ClutterDetectionResult, Image.Image]:
        img_rgb = image.convert("RGB")
        t0 = time.perf_counter()
        results = self.model.predict(source=img_rgb, conf=self.conf, verbose=False, imgsz=320)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        boxes = results[0].boxes if results else None
        if boxes is None or len(boxes) == 0:
            res = ClutterDetectionResult(
                detector_name=self.name,
                status="SINGLE_ITEM",  # Baseline cannot distinguish empty bay from unknown object
                num_yolo_boxes=0,
                num_cv_components=0,
                cluttered=False,
                empty_bay=False,
                primary_label="none",
                primary_confidence=0.0,
                fg_coverage_pct=0.0,
                bbox_xyxy=None,
                latency_ms=round(latency_ms, 2),
            )
            return res, img_rgb

        confs = boxes.conf.cpu().numpy()
        xyxys = boxes.xyxy.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        order = np.argsort(confs)[::-1]
        distinct = _count_distinct_boxes(xyxys[order], iou_thresh=0.35)

        best_idx = int(order[0])
        best_box = [round(float(v), 1) for v in xyxys[best_idx]]
        best_conf = round(float(confs[best_idx]), 4)
        best_label = str(self.model.names.get(int(cls_ids[best_idx]), "unknown"))
        cluttered = len(distinct) > 1

        res = ClutterDetectionResult(
            detector_name=self.name,
            status="CLUTTERED" if cluttered else "SINGLE_ITEM",
            num_yolo_boxes=len(distinct),
            num_cv_components=0,
            cluttered=cluttered,
            empty_bay=False,
            primary_label=best_label,
            primary_confidence=best_conf,
            fg_coverage_pct=0.0,
            bbox_xyxy=best_box,
            latency_ms=round(latency_ms, 2),
        )
        crop = img_rgb if cluttered else _crop_with_margin(img_rgb, best_box)
        return res, crop


class HybridClutterDetector:
    """Ideal Stage 2 foreground detector: YOLO11n + LAB enclosed-bay CV segmentation."""

    def __init__(self, weights_path: Path, conf: float = 0.22) -> None:
        self.name = "Hybrid-YOLO11n+CV"
        self.model = YOLO(str(weights_path))
        self.conf = conf

    def detect(self, image: Image.Image) -> Tuple[ClutterDetectionResult, Image.Image]:
        img_rgb = image.convert("RGB")
        np_rgb = np.asarray(img_rgb)

        t0 = time.perf_counter()
        results = self.model.predict(source=img_rgb, conf=self.conf, verbose=False, imgsz=320)
        cv_boxes, fg_cov = segment_enclosed_bay_foreground(np_rgb)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        boxes = results[0].boxes if results else None
        yolo_boxes: List[List[float]] = []
        best_label = "none"
        best_conf = 0.0
        best_yolo_box: Optional[List[float]] = None

        if boxes is not None and len(boxes) > 0:
            confs = boxes.conf.cpu().numpy()
            xyxys = boxes.xyxy.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)
            order = np.argsort(confs)[::-1]
            yolo_boxes = _count_distinct_boxes(xyxys[order], iou_thresh=0.35)
            best_idx = int(order[0])
            best_yolo_box = [round(float(v), 1) for v in xyxys[best_idx]]
            best_conf = round(float(confs[best_idx]), 4)
            best_label = str(self.model.names.get(int(cls_ids[best_idx]), "unknown"))

        # Decision rules:
        # 1. Empty bay: no YOLO detections and foreground coverage < 1.5%
        if len(yolo_boxes) == 0 and fg_cov < 1.5 and len(cv_boxes) == 0:
            res = ClutterDetectionResult(
                detector_name=self.name,
                status="EMPTY_BAY",
                num_yolo_boxes=0,
                num_cv_components=0,
                cluttered=False,
                empty_bay=True,
                primary_label="empty",
                primary_confidence=0.0,
                fg_coverage_pct=round(fg_cov, 2),
                bbox_xyxy=None,
                latency_ms=round(latency_ms, 2),
            )
            return res, img_rgb

        # 2. Cluttered: >=2 distinct YOLO objects OR >=2 distinct CV foreground components
        cluttered = (len(yolo_boxes) >= 2) or (len(cv_boxes) >= 2)
        chosen_box = best_yolo_box if best_yolo_box is not None else (
            [round(v, 1) for v in cv_boxes[0]] if len(cv_boxes) == 1 else None
        )

        res = ClutterDetectionResult(
            detector_name=self.name,
            status="CLUTTERED" if cluttered else "SINGLE_ITEM",
            num_yolo_boxes=len(yolo_boxes),
            num_cv_components=len(cv_boxes),
            cluttered=cluttered,
            empty_bay=False,
            primary_label=best_label if best_yolo_box is not None else ("foreground_blob" if chosen_box else "none"),
            primary_confidence=best_conf,
            fg_coverage_pct=round(fg_cov, 2),
            bbox_xyxy=chosen_box,
            latency_ms=round(latency_ms, 2),
        )
        crop = img_rgb if cluttered else _crop_with_margin(img_rgb, chosen_box)
        return res, crop
