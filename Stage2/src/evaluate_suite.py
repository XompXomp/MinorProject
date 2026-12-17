"""Comprehensive Stage 2 Evaluation Suite (Experiments 1-6).

Runs strictly offline on trained checkpoints, cached OpenCLIP, Qdrant, and held-out
TrashNet + RealWaste ID + RealWaste OOD + 300-frame Clutter Benchmark.
Outputs structured JSON/CSV metrics into Stage2/reports/metrics/.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as T

from calibration import softmax_np
from clutter_detector import HybridClutterDetector, YOLOBaseDetector
from esp32_protocol import SmartBinController
from hybrid_pipeline import BackboneRunner, PipelineConfig, SmartWastePipeline
from jev_engine import JEVDiscriminativeEngine
from models import ARCH_SPECS, CLASSES, CLASS_TO_IDX, load_checkpoint
from qdrant_engine import QdrantVectorEngine
from train import WasteImageDataset, build_transforms, collect_outputs
from vlm_engine import OpenCLIPVLMEngine

STAGE2_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = STAGE2_ROOT / "data" / "splits"
CKPT_DIR = STAGE2_ROOT / "weights" / "checkpoints"
WEIGHTS_DIR = STAGE2_ROOT / "weights"
ONNX_DIR = WEIGHTS_DIR / "onnx"
HF_HOME = WEIGHTS_DIR / "hf"
TORCH_HOME = WEIGHTS_DIR / "torch"
RULES_PATH = STAGE2_ROOT / "config" / "disposal_rules.json"
METRICS_DIR = STAGE2_ROOT / "reports" / "metrics"
QDRANT_DIR = STAGE2_ROOT / "qdrant_db"

os.environ["TORCH_HOME"] = str(TORCH_HOME)
os.environ["HF_HOME"] = str(HF_HOME)
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
torch.set_num_threads(8)

SLOTS_ORDER = ["Plastic", "Paper/Cardboard", "Metal", "Glass", "General/Uncertain"]
CLASS_TO_SLOT_IDX = {0: 0, 1: 1, 2: 1, 3: 2, 4: 3, 5: 4}  # 6 classes -> 5 physical slots (0..4)


def to_slot_labels(arr: np.ndarray) -> np.ndarray:
    return np.array([CLASS_TO_SLOT_IDX[int(v)] for v in arr], dtype=np.int64)


def contamination_cost_for_item(true_is_ood: bool, true_slot: int, pred_slot: int) -> float:
    if true_is_ood or true_slot == 4:
        return 0.0 if pred_slot == 4 else 5.0
    if pred_slot == true_slot:
        return 0.0
    if pred_slot == 4:
        return 1.0
    return 3.0


def eval_single_image_latency(model: torch.nn.Module, n_runs: int = 50) -> float:
    x = torch.randn(1, 3, 224, 224)
    with torch.inference_mode():
        for _ in range(5):
            model.forward_with_embedding(x)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            model.forward_with_embedding(x)
        return round((time.perf_counter() - t0) * 1000.0 / n_runs, 2)


def run_exp1_architecture_benchmark(vlm: OpenCLIPVLMEngine) -> dict:
    """Experiment 1: Compare all 5 trained TrashNet architectures + OpenCLIP zero-shot."""
    print("\n[EXP 1] Benchmarking 5 TrashNet models + OpenCLIP zero-shot...")
    with open(SPLITS_DIR / "trashnet_splits.json", "r", encoding="utf-8") as f:
        tn_splits = json.load(f)

    _, eval_tf = build_transforms()
    test_ds = WasteImageDataset(tn_splits["test"], eval_tf)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    rows = []
    cal_details = {}
    cms = {}

    for arch_name in ARCH_SPECS:
        ckpt_path = CKPT_DIR / f"trashnet_{arch_name}.pt"
        model, meta = load_checkpoint(ckpt_path, device="cpu")
        logits, _embs, y_true = collect_outputs(model, test_loader, "cpu")
        y_pred = np.argmax(logits, axis=1)

        acc = float(accuracy_score(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        per_cls_f1 = f1_score(y_true, y_pred, average=None, labels=list(range(6)), zero_division=0)

        y_true_s = to_slot_labels(y_true)
        y_pred_s = to_slot_labels(y_pred)
        slot_acc = float(accuracy_score(y_true_s, y_pred_s))
        slot_f1 = float(f1_score(y_true_s, y_pred_s, average="macro", zero_division=0))
        avg_cost = float(
            np.mean([contamination_cost_for_item(False, int(ts), int(ps)) for ts, ps in zip(y_true_s, y_pred_s)])
        )
        lat_ms = eval_single_image_latency(model)
        size_mb = round(ckpt_path.stat().st_size / 1e6, 2)

        row = {
            "model": ARCH_SPECS[arch_name]["label"],
            "arch_key": arch_name,
            "domain": "TrashNet",
            "params_m": round(meta["total_params"] / 1e6, 2),
            "ckpt_mb": size_mb,
            "cpu_latency_ms": lat_ms,
            "acc_6cls": round(acc, 4),
            "macro_f1_6cls": round(macro_f1, 4),
            "slot_acc_5": round(slot_acc, 4),
            "slot_f1_5": round(slot_f1, 4),
            "avg_contam_cost": round(avg_cost, 4),
            "optimal_T": meta["optimal_temperature"],
            "ece_before": meta["test_calibration"]["ece_before"],
            "ece_after": meta["test_calibration"]["ece_after"],
            "nll_before": meta["test_calibration"]["nll_before"],
            "nll_after": meta["test_calibration"]["nll_after"],
        }
        for idx, cname in enumerate(CLASSES):
            row[f"f1_{cname}"] = round(float(per_cls_f1[idx]), 4)
        rows.append(row)

        cal_details[arch_name] = meta["test_calibration"]
        cms[arch_name] = {
            "cm_6": confusion_matrix(y_true, y_pred, labels=list(range(6))).tolist(),
            "cm_5": confusion_matrix(y_true_s, y_pred_s, labels=list(range(5))).tolist(),
        }

    # Add OpenCLIP ViT-B-32 zero-shot on exact same TrashNet test split
    vlm_preds, vlm_lats = [], []
    y_true_vlm = [int(r["label_idx"]) for r in tn_splits["test"]]
    for r in tn_splits["test"]:
        res = vlm.predict(Image.open(STAGE2_ROOT / r["path"]))
        vlm_preds.append(CLASS_TO_IDX[res.predicted_class])
        vlm_lats.append(res.latency_ms)
    vlm_preds_arr = np.asarray(vlm_preds)
    y_true_arr = np.asarray(y_true_vlm)
    vlm_s_true = to_slot_labels(y_true_arr)
    vlm_s_pred = to_slot_labels(vlm_preds_arr)
    per_cls_vlm = f1_score(y_true_arr, vlm_preds_arr, average=None, labels=list(range(6)), zero_division=0)
    vlm_row = {
        "model": "OpenCLIP ViT-B-32 (Zero-Shot)",
        "arch_key": "openclip_vit_b32",
        "domain": "TrashNet (Zero-Shot)",
        "params_m": 151.28,
        "ckpt_mb": 0.0,
        "cpu_latency_ms": round(float(np.mean(vlm_lats)), 2),
        "acc_6cls": round(float(accuracy_score(y_true_arr, vlm_preds_arr)), 4),
        "macro_f1_6cls": round(float(f1_score(y_true_arr, vlm_preds_arr, average="macro")), 4),
        "slot_acc_5": round(float(accuracy_score(vlm_s_true, vlm_s_pred)), 4),
        "slot_f1_5": round(float(f1_score(vlm_s_true, vlm_s_pred, average="macro")), 4),
        "avg_contam_cost": round(
            float(np.mean([contamination_cost_for_item(False, int(ts), int(ps)) for ts, ps in zip(vlm_s_true, vlm_s_pred)])),
            4,
        ),
        "optimal_T": 1.0,
        "ece_before": None,
        "ece_after": None,
        "nll_before": None,
        "nll_after": None,
    }
    for idx, cname in enumerate(CLASSES):
        vlm_row[f"f1_{cname}"] = round(float(per_cls_vlm[idx]), 4)
    rows.append(vlm_row)

    df = pd.DataFrame(rows)
    df.to_csv(METRICS_DIR / "exp1_architecture_benchmark.csv", index=False)
    out = {"table": rows, "calibration_details": cal_details, "confusion_matrices": cms}
    with open(METRICS_DIR / "exp1_architecture_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def extract_features_for_records(
    runner: BackboneRunner, records: List[dict]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    logits_list, probs_list, embs_list = [], [], []
    for r in records:
        img = Image.open(STAGE2_ROOT / r["path"])
        logits, cal_p, emb, _ = runner.infer(img)
        logits_list.append(logits)
        probs_list.append(cal_p)
        embs_list.append(emb)
    return np.stack(logits_list), np.stack(probs_list), np.stack(embs_list)


def run_exp2_multidomain_eval(
    winner_arch: str,
    runner: BackboneRunner,
    jev: JEVDiscriminativeEngine,
    qdrant: QdrantVectorEngine,
) -> dict:
    """Evaluate Multi-Domain Winner on Combined, TrashNet-only, and RealWaste-ID-only test sets."""
    print(f"\n[EXP 2] Evaluating Multi-Domain {winner_arch} & Baseline MobileNetV3-Small across domains...")
    with open(SPLITS_DIR / "combined_splits.json", "r", encoding="utf-8") as f:
        comb_splits = json.load(f)
    with open(SPLITS_DIR / "trashnet_splits.json", "r", encoding="utf-8") as f:
        tn_splits = json.load(f)
    with open(SPLITS_DIR / "realwaste_id_splits.json", "r", encoding="utf-8") as f:
        rw_splits = json.load(f)

    # Also evaluate TrashNet-only baseline MobileNetV3-Small on both TrashNet and RealWaste ID
    base_runner = BackboneRunner(CKPT_DIR / "trashnet_mobilenet_v3_small.pt")

    domain_results = {}
    for split_label, recs in [
        ("combined_test", comb_splits["test"]),
        ("trashnet_test", tn_splits["test"]),
        ("realwaste_id_test", rw_splits["test"]),
    ]:
        y_true = np.array([int(r["label_idx"]) for r in recs])
        _, cal_p, embs = extract_features_for_records(runner, recs)
        y_pred_clf = np.argmax(cal_p, axis=1)
        y_pred_jev = np.array([CLASS_TO_IDX[jev.predict(embs[i], cal_p[i]).predicted_class] for i in range(len(recs))])
        y_pred_qd = np.array([CLASS_TO_IDX[qdrant.query(embs[i], top_k=11).predicted_class] for i in range(len(recs))])

        _, base_p, _ = extract_features_for_records(base_runner, recs)
        y_pred_base = np.argmax(base_p, axis=1)

        domain_results[split_label] = {
            "count": len(recs),
            "baseline_mobilenet_v3_small": {
                "acc_6": round(float(accuracy_score(y_true, y_pred_base)), 4),
                "f1_6": round(float(f1_score(y_true, y_pred_base, average="macro")), 4),
                "slot_f1_5": round(float(f1_score(to_slot_labels(y_true), to_slot_labels(y_pred_base), average="macro")), 4),
                "cm_6": confusion_matrix(y_true, y_pred_base, labels=list(range(6))).tolist(),
                "cm_5": confusion_matrix(to_slot_labels(y_true), to_slot_labels(y_pred_base), labels=list(range(5))).tolist(),
            },
            "winner_clf": {
                "acc_6": round(float(accuracy_score(y_true, y_pred_clf)), 4),
                "f1_6": round(float(f1_score(y_true, y_pred_clf, average="macro")), 4),
                "slot_f1_5": round(float(f1_score(to_slot_labels(y_true), to_slot_labels(y_pred_clf), average="macro")), 4),
                "cm_6": confusion_matrix(y_true, y_pred_clf, labels=list(range(6))).tolist(),
                "cm_5": confusion_matrix(to_slot_labels(y_true), to_slot_labels(y_pred_clf), labels=list(range(5))).tolist(),
            },
            "winner_jev_fused": {
                "acc_6": round(float(accuracy_score(y_true, y_pred_jev)), 4),
                "f1_6": round(float(f1_score(y_true, y_pred_jev, average="macro")), 4),
                "slot_f1_5": round(float(f1_score(to_slot_labels(y_true), to_slot_labels(y_pred_jev), average="macro")), 4),
                "cm_6": confusion_matrix(y_true, y_pred_jev, labels=list(range(6))).tolist(),
                "cm_5": confusion_matrix(to_slot_labels(y_true), to_slot_labels(y_pred_jev), labels=list(range(5))).tolist(),
            },
            "winner_qdrant_knn": {
                "acc_6": round(float(accuracy_score(y_true, y_pred_qd)), 4),
                "f1_6": round(float(f1_score(y_true, y_pred_qd, average="macro")), 4),
                "slot_f1_5": round(float(f1_score(to_slot_labels(y_true), to_slot_labels(y_pred_qd), average="macro")), 4),
            },
        }

    with open(METRICS_DIR / "exp2_multidomain_eval.json", "w", encoding="utf-8") as f:
        json.dump(domain_results, f, indent=2)
    return domain_results


def run_exp3_risk_coverage_ood(
    runner: BackboneRunner,
    jev: JEVDiscriminativeEngine,
    qdrant: QdrantVectorEngine,
) -> dict:
    """Experiment 3: Risk-Coverage sweep & True OOD (Food/Vegetation/Textile) contamination prevention."""
    print("\n[EXP 3] Running Risk-Coverage & OOD (Food Organics, Vegetation, Textile) Sweep...")
    with open(SPLITS_DIR / "combined_splits.json", "r", encoding="utf-8") as f:
        comb_test = json.load(f)["test"]
    with open(SPLITS_DIR / "realwaste_ood.json", "r", encoding="utf-8") as f:
        ood_recs = json.load(f)["records"]

    # Build combined ID + OOD evaluation array
    eval_items = []
    for r in comb_test:
        eval_items.append({"rec": r, "is_ood": False, "true_slot": CLASS_TO_SLOT_IDX[int(r["label_idx"])]})
    for r in ood_recs:
        eval_items.append({"rec": r, "is_ood": True, "true_slot": 4})

    raw_logits_all, cal_p_all, embs_all = extract_features_for_records(runner, [x["rec"] for x in eval_items])
    raw_p_all = softmax_np(raw_logits_all, temperature=1.0)

    records_scores = []
    for i, item in enumerate(eval_items):
        jev_r = jev.predict(embs_all[i], cal_p_all[i])
        qd_r = qdrant.query(embs_all[i], top_k=11)
        raw_p = raw_p_all[i]
        raw_sorted = np.sort(raw_p)[::-1]
        raw_conf = float(raw_sorted[0])
        raw_pred_slot = CLASS_TO_SLOT_IDX[int(np.argmax(raw_p))]

        agree = jev_r.predicted_class == qd_r.predicted_class
        fused_conf = 0.65 * jev_r.confidence + 0.35 * qd_r.confidence
        fused_margin = (0.65 * jev_r.margin + 0.35 * qd_r.margin) if agree else min(0.08, 0.65 * jev_r.margin)
        max_cos = max(jev_r.max_proto_cosine, qd_r.mean_top3_cosine)
        pred_slot = CLASS_TO_SLOT_IDX[CLASS_TO_IDX[jev_r.predicted_class]]

        records_scores.append(
            {
                "is_ood": item["is_ood"],
                "true_slot": item["true_slot"],
                "raw_conf": raw_conf,
                "raw_pred_slot": raw_pred_slot,
                "jev_conf": jev_r.confidence,
                "jev_margin": jev_r.margin,
                "proto_cos": jev_r.max_proto_cosine,
                "qd_cos": qd_r.mean_top3_cosine,
                "fused_conf": fused_conf,
                "fused_margin": fused_margin,
                "max_cos": max_cos,
                "pred_slot": pred_slot,
            }
        )

    df = pd.DataFrame(records_scores)
    y_ood = df["is_ood"].astype(int).values

    # OOD AUROC for candidate rejection signals (higher score = more ID, so invert for OOD label)
    auroc_scores = {}
    roc_curves = {}
    for col, label in [
        ("raw_conf", "Raw Softmax Max-Prob"),
        ("jev_conf", "Calibrated JEV Confidence"),
        ("jev_margin", "JEV Top-1/Top-2 Margin"),
        ("proto_cos", "JEV Prototype Cosine"),
        ("qd_cos", "Qdrant Top-3 Cosine"),
    ]:
        auroc = float(roc_auc_score(y_ood, -df[col].values))
        fpr, tpr, _ = roc_curve(y_ood, -df[col].values)
        auroc_scores[label] = round(auroc, 4)
        # Subsample ROC points for compact JSON
        step = max(1, len(fpr) // 60)
        roc_curves[label] = {
            "auroc": round(auroc, 4),
            "fpr": [round(float(x), 4) for x in fpr[::step]] + [1.0],
            "tpr": [round(float(x), 4) for x in tpr[::step]] + [1.0],
        }

    # Combined score: fused_conf * clip(max_cos, 0, 1)
    comb_signal = df["fused_conf"].values * np.clip(df["max_cos"].values, 0.0, 1.0)
    auroc_comb = float(roc_auc_score(y_ood, -comb_signal))
    fpr, tpr, _ = roc_curve(y_ood, -comb_signal)
    step = max(1, len(fpr) // 60)
    auroc_scores["JEV+Qdrant (Conf x Cosine)"] = round(auroc_comb, 4)
    roc_curves["JEV+Qdrant (Conf x Cosine)"] = {
        "auroc": round(auroc_comb, 4),
        "fpr": [round(float(x), 4) for x in fpr[::step]] + [1.0],
        "tpr": [round(float(x), 4) for x in tpr[::step]] + [1.0],
    }

    # Sweep thresholds (tau) to plot Accepted-Error & Contamination-Rate vs Rejection-Rate
    sweep_rows = []
    taus = [0.0, 0.45, 0.52, 0.58, 0.65, 0.72, 0.78, 0.85, 0.90]
    for method in ["raw_softmax", "jev_margin_gate", "jev_qdrant_cosine_gate"]:
        for tau in taus:
            if method == "raw_softmax":
                accepted = df["raw_conf"].values >= tau
                chosen_slots = np.where(accepted, df["raw_pred_slot"].values, 4)
            elif method == "jev_margin_gate":
                accepted = (df["jev_conf"].values >= tau) & (df["jev_margin"].values >= max(0.0, (tau - 0.40) * 0.35))
                chosen_slots = np.where(accepted, df["pred_slot"].values, 4)
            else:
                cos_thr = 0.0 if tau == 0.0 else min(0.68, 0.40 + 0.25 * tau)
                margin_thr = 0.0 if tau == 0.0 else 0.12
                accepted = (df["fused_conf"].values >= tau) & (df["fused_margin"].values >= margin_thr) & (df["max_cos"].values >= cos_thr)
                chosen_slots = np.where(accepted, df["pred_slot"].values, 4)

            # Evaluate only on accepted recyclable sorts (slots 0..3) and overall
            acc_recyc_mask = accepted & (chosen_slots != 4)
            n_acc = int(np.sum(accepted))
            n_acc_recyc = int(np.sum(acc_recyc_mask))
            rej_rate = float(1.0 - np.mean(accepted))

            if n_acc > 0:
                acc_err = float(np.mean(chosen_slots[accepted] != df["true_slot"].values[accepted]))
            else:
                acc_err = 0.0

            # Contamination rate = % of OOD/Trash items mistakenly sent to a recyclable slot (0..3)
            non_recyc_mask = (df["is_ood"].values) | (df["true_slot"].values == 4)
            contam_rate = float(np.mean(chosen_slots[non_recyc_mask] != 4))
            # Accepted recyclable precision (how pure the recyclable bins stay)
            recyc_purity = float(np.mean(chosen_slots[acc_recyc_mask] == df["true_slot"].values[acc_recyc_mask])) if n_acc_recyc > 0 else 1.0
            avg_cost = float(
                np.mean([
                    contamination_cost_for_item(bool(o), int(ts), int(ps))
                    for o, ts, ps in zip(df["is_ood"].values, df["true_slot"].values, chosen_slots)
                ])
            )

            sweep_rows.append(
                {
                    "method": method,
                    "tau": tau,
                    "coverage": round(1.0 - rej_rate, 4),
                    "rejection_rate": round(rej_rate, 4),
                    "accepted_error_rate": round(acc_err, 4),
                    "recyclable_purity": round(recyc_purity, 4),
                    "ood_trash_contamination_rate": round(contam_rate, 4),
                    "avg_contamination_cost": round(avg_cost, 4),
                }
            )

    pd.DataFrame(sweep_rows).to_csv(METRICS_DIR / "exp3_risk_coverage_ood.csv", index=False)
    out = {"auroc_scores": auroc_scores, "roc_curves": roc_curves, "sweep": sweep_rows}
    with open(METRICS_DIR / "exp3_risk_coverage_ood.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def run_exp4_qdrant_fewshot(winner_arch: str) -> dict:
    """Experiment 4: Qdrant k-NN sweep & Zero-Retraining Few-Shot Domain Adaptation on RealWaste."""
    print("\n[EXP 4] Running Qdrant k-NN sweep & Few-Shot Domain Adaptation (Zero Retraining)...")
    tn_ckpt = CKPT_DIR / f"trashnet_{winner_arch}.pt"
    tn_runner = BackboneRunner(tn_ckpt)

    with open(SPLITS_DIR / "trashnet_splits.json", "r", encoding="utf-8") as f:
        tn_splits = json.load(f)
    with open(SPLITS_DIR / "realwaste_id_splits.json", "r", encoding="utf-8") as f:
        rw_splits = json.load(f)

    # Extract TrashNet train & test embeddings once
    _, _, tn_train_embs = extract_features_for_records(tn_runner, tn_splits["train"])
    _, _, tn_test_embs = extract_features_for_records(tn_runner, tn_splits["test"])
    tn_test_y = np.array([int(r["label_idx"]) for r in tn_splits["test"]])

    qd_mem = QdrantVectorEngine(vector_dim=tn_runner.embed_dim, class_names=CLASSES, storage_path=None)
    qd_mem.index_batch(
        [(r["sample_id"], r["label"], tn_train_embs[i], "trashnet") for i, r in enumerate(tn_splits["train"])],
        recreate=True,
    )

    k_sweep = []
    for k in [1, 3, 5, 11, 15, 21]:
        preds = [CLASS_TO_IDX[qd_mem.query(tn_test_embs[i], top_k=k).predicted_class] for i in range(len(tn_test_y))]
        preds_arr = np.asarray(preds)
        k_sweep.append(
            {
                "k": k,
                "acc_6": round(float(accuracy_score(tn_test_y, preds_arr)), 4),
                "macro_f1_6": round(float(f1_score(tn_test_y, preds_arr, average="macro")), 4),
                "slot_f1_5": round(float(f1_score(to_slot_labels(tn_test_y), to_slot_labels(preds_arr), average="macro")), 4),
            }
        )

    # Few-shot domain shift test: TrashNet-trained backbone evaluated on RealWaste ID test
    _, rw_test_cal_p, rw_test_embs = extract_features_for_records(tn_runner, rw_splits["test"])
    rw_test_y = np.array([int(r["label_idx"]) for r in rw_splits["test"]])
    _, _, rw_train_embs = extract_features_for_records(tn_runner, rw_splits["train"])

    # Baseline linear head zero-shot on RealWaste (trained on TrashNet only)
    head_preds = np.argmax(rw_test_cal_p, axis=1)
    head_acc = float(accuracy_score(rw_test_y, head_preds))
    head_f1 = float(f1_score(rw_test_y, head_preds, average="macro"))
    head_slot_f1 = float(f1_score(to_slot_labels(rw_test_y), to_slot_labels(head_preds), average="macro"))

    # Group RealWaste train indices by class
    by_cls: Dict[str, List[int]] = {c: [] for c in CLASSES}
    for i, r in enumerate(rw_splits["train"]):
        by_cls[r["label"]].append(i)

    rng = np.random.default_rng(42)
    fewshot_rows = []
    for shots in [0, 5, 10, 25, 50]:
        qd_adapt = QdrantVectorEngine(vector_dim=tn_runner.embed_dim, class_names=CLASSES, storage_path=None)
        batch = [(r["sample_id"], r["label"], tn_train_embs[i], "trashnet") for i, r in enumerate(tn_splits["train"])]
        if shots > 0:
            for c in CLASSES:
                idxs = by_cls[c]
                chosen = rng.choice(idxs, size=min(shots, len(idxs)), replace=False)
                for idx in chosen:
                    r = rw_splits["train"][int(idx)]
                    batch.append((r["sample_id"], r["label"], rw_train_embs[int(idx)], f"realwaste_k{shots}"))
        qd_adapt.index_batch(batch, recreate=True)

        preds = [CLASS_TO_IDX[qd_adapt.query(rw_test_embs[i], top_k=11).predicted_class] for i in range(len(rw_test_y))]
        preds_arr = np.asarray(preds)
        fewshot_rows.append(
            {
                "shots_per_class": shots,
                "total_added_vectors": shots * len(CLASSES),
                "acc_6": round(float(accuracy_score(rw_test_y, preds_arr)), 4),
                "macro_f1_6": round(float(f1_score(rw_test_y, preds_arr, average="macro")), 4),
                "slot_f1_5": round(float(f1_score(to_slot_labels(rw_test_y), to_slot_labels(preds_arr), average="macro")), 4),
            }
        )

    out = {
        "backbone": winner_arch,
        "k_sweep_trashnet": k_sweep,
        "trashnet_head_on_realwaste": {
            "acc_6": round(head_acc, 4),
            "macro_f1_6": round(head_f1, 4),
            "slot_f1_5": round(head_slot_f1, 4),
        },
        "fewshot_qdrant_adaptation": fewshot_rows,
    }
    with open(METRICS_DIR / "exp4_qdrant_fewshot.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def run_exp5_clutter_benchmark() -> dict:
    """Experiment 5: Compare YOLOv8n vs YOLO11n vs HybridClutterDetector on 300-frame benchmark."""
    print("\n[EXP 5] Benchmarking YOLOv8n vs YOLO11n vs Hybrid-YOLO11n+CV on 300-frame Clutter Benchmark...")
    with open(SPLITS_DIR / "clutter_benchmark.json", "r", encoding="utf-8") as f:
        frames = json.load(f)["frames"]

    detectors = [
        ("YOLOv8n-Only (Stage 1)", YOLOBaseDetector(WEIGHTS_DIR / "yolov8n.pt", "YOLOv8n-Only", conf=0.22)),
        ("YOLO11n-Only", YOLOBaseDetector(WEIGHTS_DIR / "yolo11n.pt", "YOLO11n-Only", conf=0.22)),
        ("Hybrid-YOLO11n+CV (Stage 2)", HybridClutterDetector(WEIGHTS_DIR / "yolo11n.pt", conf=0.22)),
    ]

    rows = []
    for name, det in detectors:
        y_gt_status, y_pred_status, lats = [], [], []
        for fr in frames:
            img = Image.open(STAGE2_ROOT / fr["path"]).convert("RGB")
            res, _crop = det.detect(img)
            y_gt_status.append(fr["ground_truth_status"])
            y_pred_status.append(res.status)
            lats.append(res.latency_ms)

        y_gt = np.asarray(y_gt_status)
        y_pr = np.asarray(y_pred_status)
        overall_acc = float(np.mean(y_gt == y_pr))

        gt_clut = (y_gt == "CLUTTERED").astype(int)
        pr_clut = (y_pr == "CLUTTERED").astype(int)
        clut_f1 = float(f1_score(gt_clut, pr_clut, zero_division=0))
        clut_rec = float(np.sum((gt_clut == 1) & (pr_clut == 1)) / max(1, np.sum(gt_clut == 1)))
        clut_prec = float(np.sum((gt_clut == 1) & (pr_clut == 1)) / max(1, np.sum(pr_clut == 1)))

        gt_emp = (y_gt == "EMPTY_BAY").astype(int)
        pr_emp = (y_pr == "EMPTY_BAY").astype(int)
        emp_rec = float(np.sum((gt_emp == 1) & (pr_emp == 1)) / max(1, np.sum(gt_emp == 1)))

        gt_sin = (y_gt == "SINGLE_ITEM").astype(int)
        pr_sin = (y_pr == "SINGLE_ITEM").astype(int)
        sin_rec = float(np.sum((gt_sin == 1) & (pr_sin == 1)) / max(1, np.sum(gt_sin == 1)))

        rows.append(
            {
                "detector": name,
                "overall_3class_acc": round(overall_acc, 4),
                "single_item_recall": round(sin_rec, 4),
                "clutter_precision": round(clut_prec, 4),
                "clutter_recall": round(clut_rec, 4),
                "clutter_f1": round(clut_f1, 4),
                "empty_bay_recall": round(emp_rec, 4),
                "avg_latency_ms": round(float(np.mean(lats)), 2),
            }
        )

    pd.DataFrame(rows).to_csv(METRICS_DIR / "exp5_clutter_benchmark.csv", index=False)
    with open(METRICS_DIR / "exp5_clutter_benchmark.json", "w", encoding="utf-8") as f:
        json.dump({"results": rows}, f, indent=2)
    return {"results": rows}


def apply_corruption(img: Image.Image, kind: str) -> Image.Image:
    rgb = img.convert("RGB")
    if kind == "clean":
        return rgb
    if kind == "low_light":
        return ImageEnhance.Brightness(rgb).enhance(0.55)
    if kind == "led_glare":
        arr = np.asarray(rgb).astype(np.float32)
        h, w, _ = arr.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        spot = np.exp(-(((xx - w * 0.42) ** 2 + (yy - h * 0.38) ** 2) / (2.0 * (0.28 * min(h, w)) ** 2)))
        arr = np.clip(arr * 1.15 + spot[:, :, None] * 95.0, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")
    if kind == "defocus_blur":
        return rgb.filter(ImageFilter.GaussianBlur(radius=2.2))
    if kind == "motion_blur":
        arr = np.asarray(rgb)
        k = np.zeros((9, 9), dtype=np.float32)
        k[4, :] = 1.0 / 9.0
        return Image.fromarray(cv2_filter(arr, k), mode="RGB")
    if kind == "occlusion_20pct":
        arr = np.asarray(rgb).copy()
        h, w, _ = arr.shape
        oh, ow = int(h * 0.45), int(w * 0.45)  # ~20% area
        arr[h // 2 - oh // 2 : h // 2 + oh // 2, w // 2 - ow // 2 : w // 2 + ow // 2] = 180
        return Image.fromarray(arr, mode="RGB")
    raise ValueError(kind)


def cv2_filter(arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.filter2D(arr, -1, kernel)


def run_exp6_pipeline_ablation_and_corruptions(
    pipeline: SmartWastePipeline,
) -> dict:
    """Experiment 6: End-to-End 6-Pipeline Ablation & Intake-Bay Corruption Stress Test."""
    print("\n[EXP 6] Running 6-Pipeline End-to-End Ablation & Corruption Stress Tests...")
    with open(SPLITS_DIR / "combined_splits.json", "r", encoding="utf-8") as f:
        comb_test = json.load(f)["test"]
    with open(SPLITS_DIR / "realwaste_ood.json", "r", encoding="utf-8") as f:
        ood_recs = json.load(f)["records"]

    # Deterministic stratified subsample for VLM-inclusive 6-pipeline comparison (420 ID + 180 OOD = 600 items)
    rng = np.random.default_rng(42)
    id_idxs = rng.choice(len(comb_test), size=min(420, len(comb_test)), replace=False)
    ood_idxs = rng.choice(len(ood_recs), size=min(180, len(ood_recs)), replace=False)
    eval_set = (
        [{"rec": comb_test[int(i)], "is_ood": False, "true_slot": CLASS_TO_SLOT_IDX[int(comb_test[int(i)]["label_idx"])]} for i in id_idxs]
        + [{"rec": ood_recs[int(i)], "is_ood": True, "true_slot": 4} for i in ood_idxs]
    )

    modes = [
        ("baseline_argmax", "1. Baseline Argmax (MobileNet/Winner Clf)"),
        ("jev_only", "2. JEV Discriminative Gate Only"),
        ("qdrant_only", "3. Qdrant Vector k-NN Gate Only"),
        ("vlm_only", "4. OpenCLIP VLM Zero-Shot Only"),
        ("jev_qdrant", "5. JEV + Qdrant Fusion Gate"),
        ("cascaded_hybrid", "6. Ideal Cascaded Hybrid (ONNX+JEV+Qdrant+VLM)"),
    ]

    ablation_rows = []
    for mode_key, label in modes:
        id_true, id_pred = [], []
        acc_true, acc_pred = [], []
        non_recyc_contam = []
        costs = []
        lats = []
        vlm_calls = 0
        accepted_count = 0

        for item in eval_set:
            img = Image.open(STAGE2_ROOT / item["rec"]["path"])
            out = pipeline.process_image(img, mode=mode_key, run_clutter=False, retry_count=1, update_fill=False)
            dec = out["controller"]["gate_decision"]
            pred_slot = int(dec["slot_id"]) - 1  # 0..4
            true_slot = int(item["true_slot"])
            is_ood = bool(item["is_ood"])

            lats.append(out["total_vision_ms"])
            if out["vlm_escalated"]:
                vlm_calls += 1
            if dec["accepted"]:
                accepted_count += 1
                acc_true.append(true_slot)
                acc_pred.append(pred_slot)
            if not is_ood:
                id_true.append(true_slot)
                id_pred.append(pred_slot)
            if is_ood or true_slot == 4:
                non_recyc_contam.append(1 if pred_slot != 4 else 0)
            costs.append(contamination_cost_for_item(is_ood, true_slot, pred_slot))

        ablation_rows.append(
            {
                "mode": mode_key,
                "pipeline_label": label,
                "eval_items": len(eval_set),
                "id_5slot_acc_including_fallback": round(float(accuracy_score(id_true, id_pred)), 4),
                "accepted_sort_accuracy": round(float(accuracy_score(acc_true, acc_pred)) if acc_true else 0.0, 4),
                "rejection_rate": round(float(1.0 - accepted_count / len(eval_set)), 4),
                "ood_trash_contamination_rate": round(float(np.mean(non_recyc_contam)), 4),
                "avg_contamination_cost": round(float(np.mean(costs)), 4),
                "vlm_escalation_rate": round(float(vlm_calls / len(eval_set)), 4),
                "amortized_vision_ms": round(float(np.mean(lats)), 2),
                "p95_vision_ms": round(float(np.percentile(lats, 95)), 2),
            }
        )

    # Corruption stress test on 240 ID test items comparing baseline_argmax vs cascaded_hybrid
    corr_idxs = rng.choice(len(comb_test), size=min(240, len(comb_test)), replace=False)
    corr_items = [comb_test[int(i)] for i in corr_idxs]
    corruptions = ["clean", "low_light", "led_glare", "defocus_blur", "motion_blur", "occlusion_20pct"]
    corruption_rows = []

    for c_name in corruptions:
        base_ok, hyb_acc_ok, hyb_rej, hyb_all_safe = [], [], [], []
        for r in corr_items:
            img = apply_corruption(Image.open(STAGE2_ROOT / r["path"]), c_name)
            true_slot = CLASS_TO_SLOT_IDX[int(r["label_idx"])]

            out_b = pipeline.process_image(img, mode="baseline_argmax", run_clutter=False, retry_count=1, update_fill=False)
            pred_b = int(out_b["controller"]["gate_decision"]["slot_id"]) - 1
            base_ok.append(1 if pred_b == true_slot else 0)

            out_h = pipeline.process_image(img, mode="cascaded_hybrid", run_clutter=False, retry_count=1, update_fill=False)
            dec_h = out_h["controller"]["gate_decision"]
            pred_h = int(dec_h["slot_id"]) - 1
            if dec_h["accepted"]:
                hyb_acc_ok.append(1 if pred_h == true_slot else 0)
                hyb_rej.append(0)
            else:
                hyb_rej.append(1)
            # Safe = either correctly sorted OR safely abstained to Slot 5
            hyb_all_safe.append(1 if (pred_h == true_slot or pred_h == 4) else 0)

        corruption_rows.append(
            {
                "corruption": c_name,
                "ungated_accuracy": round(float(np.mean(base_ok)), 4),
                "cascaded_accepted_accuracy": round(float(np.mean(hyb_acc_ok)) if hyb_acc_ok else 0.0, 4),
                "cascaded_fallback_rate": round(float(np.mean(hyb_rej)), 4),
                "cascaded_contamination_safe_rate": round(float(np.mean(hyb_all_safe)), 4),
            }
        )

    pd.DataFrame(ablation_rows).to_csv(METRICS_DIR / "exp6_pipeline_ablation.csv", index=False)
    pd.DataFrame(corruption_rows).to_csv(METRICS_DIR / "exp6_corruption_robustness.csv", index=False)
    out = {"pipeline_ablation": ablation_rows, "corruption_robustness": corruption_rows}
    with open(METRICS_DIR / "exp6_pipeline_ablation.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def build_production_engines(winner_arch: str, use_onnx: bool = True):
    """Build and persist the winning Multi-Domain backbone, JEV prototypes, and Qdrant index."""
    ckpt_path = CKPT_DIR / f"multidomain_{winner_arch}.pt"
    onnx_fp32 = ONNX_DIR / f"{winner_arch}_fp32.onnx"
    runner = BackboneRunner(ckpt_path, onnx_path=onnx_fp32 if (use_onnx and onnx_fp32.exists()) else None)

    with open(SPLITS_DIR / "combined_splits.json", "r", encoding="utf-8") as f:
        comb_train = json.load(f)["train"]

    print(f"\nIndexing {len(comb_train)} multi-domain training embeddings into JEV & persistent Qdrant...")
    _, _, train_embs = extract_features_for_records(runner, comb_train)
    by_cls: Dict[str, List[np.ndarray]] = {c: [] for c in CLASSES}
    qd_records = []
    for i, r in enumerate(comb_train):
        by_cls[r["label"]].append(train_embs[i])
        qd_records.append((r["sample_id"], r["label"], train_embs[i], r["source"]))

    jev = JEVDiscriminativeEngine(class_names=CLASSES, num_sub_prototypes=5, proto_temperature=16.0, fusion_alpha=0.70)
    jev.fit_prototypes(by_cls)
    with open(CKPT_DIR / f"jev_prototypes_{winner_arch}.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "arch_name": winner_arch,
                "num_sub_prototypes": 5,
                "proto_temperature": 16.0,
                "fusion_alpha": 0.70,
                "prototypes": jev.get_serialized_prototypes(),
            },
            f,
        )

    qdrant = QdrantVectorEngine(vector_dim=runner.embed_dim, class_names=CLASSES, storage_path=QDRANT_DIR)
    indexed = qdrant.index_batch(qd_records, recreate=True)
    print(f"Indexed {indexed} vectors into persistent Qdrant at {QDRANT_DIR}")
    return runner, jev, qdrant


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--winner", type=str, required=True, help="Winning edge architecture key")
    args = parser.parse_args()

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    vlm = OpenCLIPVLMEngine(hf_home=HF_HOME)

    # Exp 1: 5 TrashNet models + OpenCLIP zero-shot
    run_exp1_architecture_benchmark(vlm)

    # Build production JEV & persistent Qdrant from multi-domain winner
    runner, jev, qdrant = build_production_engines(args.winner, use_onnx=True)
    controller = SmartBinController(rules_path=RULES_PATH)
    clutter_det = HybridClutterDetector(WEIGHTS_DIR / "yolo11n.pt", conf=0.22)
    pipeline = SmartWastePipeline(
        backbone=runner,
        jev=jev,
        qdrant=qdrant,
        controller=controller,
        clutter_detector=clutter_det,
        vlm=vlm,
        config=PipelineConfig(),
    )

    # Exp 2-6
    run_exp2_multidomain_eval(args.winner, runner, jev, qdrant)
    run_exp3_risk_coverage_ood(runner, jev, qdrant)
    run_exp4_qdrant_fewshot(args.winner)
    run_exp5_clutter_benchmark()
    run_exp6_pipeline_ablation_and_corruptions(pipeline)

    print("\nAll Stage 2 evaluation experiments completed successfully!")


if __name__ == "__main__":
    main()
