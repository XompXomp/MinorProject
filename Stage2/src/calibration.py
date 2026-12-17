"""Post-hoc Temperature Scaling calibration & reliability metrics (ECE, NLL, Brier)."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize_scalar


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits.astype(np.float64) / max(float(temperature), 1e-4)
    scaled -= np.max(scaled, axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / np.sum(exp, axis=1, keepdims=True)


def compute_nll(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    probs = softmax_np(logits, temperature=temperature)
    idx = np.arange(len(labels))
    p_true = np.clip(probs[idx, labels], 1e-12, 1.0)
    return float(-np.mean(np.log(p_true)))


def compute_brier(probs: np.ndarray, labels: np.ndarray) -> float:
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(labels)), labels] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_ece(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> Tuple[float, List[dict]]:
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_info: List[dict] = []
    n = len(labels)

    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(mask))
        if count > 0:
            acc = float(np.mean(accuracies[mask]))
            conf = float(np.mean(confidences[mask]))
            ece += (count / n) * abs(acc - conf)
        else:
            acc = 0.0
            conf = 0.0
        bins_info.append(
            {
                "bin_low": round(float(lo), 4),
                "bin_high": round(float(hi), 4),
                "count": count,
                "avg_confidence": round(conf, 4),
                "avg_accuracy": round(acc, 4),
            }
        )
    return float(ece), bins_info


def fit_temperature_scaling(val_logits: np.ndarray, val_labels: np.ndarray) -> Dict[str, object]:
    """Fit scalar temperature T* >= 0.3 minimizing validation NLL."""
    res = minimize_scalar(
        lambda t: compute_nll(val_logits, val_labels, temperature=t),
        bounds=(0.3, 6.0),
        method="bounded",
    )
    opt_t = float(res.x)

    probs_before = softmax_np(val_logits, temperature=1.0)
    probs_after = softmax_np(val_logits, temperature=opt_t)

    ece_before, bins_before = compute_ece(probs_before, val_labels)
    ece_after, bins_after = compute_ece(probs_after, val_labels)

    return {
        "optimal_temperature": round(opt_t, 4),
        "val_nll_before": round(compute_nll(val_logits, val_labels, 1.0), 5),
        "val_nll_after": round(compute_nll(val_logits, val_labels, opt_t), 5),
        "val_brier_before": round(compute_brier(probs_before, val_labels), 5),
        "val_brier_after": round(compute_brier(probs_after, val_labels), 5),
        "val_ece_before": round(ece_before, 5),
        "val_ece_after": round(ece_after, 5),
        "bins_before": bins_before,
        "bins_after": bins_after,
    }


def evaluate_calibration(logits: np.ndarray, labels: np.ndarray, temperature: float) -> Dict[str, object]:
    probs_before = softmax_np(logits, temperature=1.0)
    probs_after = softmax_np(logits, temperature=temperature)
    ece_before, bins_before = compute_ece(probs_before, labels)
    ece_after, bins_after = compute_ece(probs_after, labels)
    return {
        "temperature": round(float(temperature), 4),
        "nll_before": round(compute_nll(logits, labels, 1.0), 5),
        "nll_after": round(compute_nll(logits, labels, temperature), 5),
        "brier_before": round(compute_brier(probs_before, labels), 5),
        "brier_after": round(compute_brier(probs_after, labels), 5),
        "ece_before": round(ece_before, 5),
        "ece_after": round(ece_after, 5),
        "bins_before": bins_before,
        "bins_after": bins_after,
    }
