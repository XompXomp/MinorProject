"""Generate 8 publication-quality 300-DPI figures from Stage 2 measured metrics."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STAGE2_ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = STAGE2_ROOT / "reports" / "metrics"
FIGURES_DIR = STAGE2_ROOT / "reports" / "figures"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFBF9",
    }
)

NAVY = "#16362E"
EMERALD = "#246B51"
BLUE = "#2563EB"
AMBER = "#D97706"
RED = "#DC2626"
SLATE = "#475569"
TEAL = "#0D9488"


def fig1_model_pareto() -> None:
    df = pd.read_csv(METRICS_DIR / "exp1_architecture_benchmark.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)

    # Left: Pareto scatter (CPU Latency vs 6-Class Macro-F1, excluding huge VLM on x-axis or log-scale)
    colors = [BLUE, TEAL, EMERALD, AMBER, NAVY, RED]
    for idx, row in df.iterrows():
        c = colors[idx % len(colors)]
        sz = max(70, min(420, float(row["params_m"]) * 12 + 70))
        ax1.scatter(
            row["cpu_latency_ms"],
            row["macro_f1_6cls"] * 100.0,
            s=sz,
            color=c,
            alpha=0.88,
            edgecolors="white",
            linewidth=1.5,
            zorder=4,
        )
        dx = 1.08 if row["cpu_latency_ms"] < 200 else 0.72
        dy = 0.9 if idx % 2 == 0 else -1.5
        ax1.annotate(
            f"{row['model']}\n({row['macro_f1_6cls']*100:.1f}%, {row['cpu_latency_ms']:.1f}ms)",
            xy=(row["cpu_latency_ms"], row["macro_f1_6cls"] * 100.0),
            xytext=(row["cpu_latency_ms"] * dx, row["macro_f1_6cls"] * 100.0 + dy),
            fontsize=8.2,
            color="#1E293B",
            fontweight="bold" if "ResNet" in str(row["model"]) else "normal",
        )

    ax1.set_xscale("log")
    ax1.set_xlabel("Single-Image Edge CPU Latency (ms, log scale)")
    ax1.set_ylabel("TrashNet Test 6-Class Macro-F1 (%)")
    ax1.set_title("(a) Accuracy–Latency Pareto Frontier (Bubble Size ~ Params)")
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)
    ax1.set_ylim(max(55, df["macro_f1_6cls"].min() * 100 - 6), 100)

    # Right: Grouped bar of 6-class Macro-F1 vs 5-slot Operational Macro-F1
    x = np.arange(len(df))
    w = 0.36
    b1 = ax2.bar(x - w / 2, df["macro_f1_6cls"] * 100.0, width=w, label="6-Class Macro-F1", color=NAVY)
    b2 = ax2.bar(x + w / 2, df["slot_f1_5"] * 100.0, width=w, label="5-Slot Operational Macro-F1", color=EMERALD)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    short_names = [m.replace(" (Zero-Shot)", "\n(Zero-Shot)").replace("-", "-\n") for m in df["model"]]
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, fontsize=8.0)
    ax2.set_ylabel("Score (%)")
    ax2.set_title("(b) 6-Class Material vs. 5-Compartment Operational F1")
    ax2.set_ylim(55, 103)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", frameon=True)

    fig.suptitle("Stage 2 Architecture Benchmark on Held-Out TrashNet Test Split", fontsize=13, fontweight="bold", color=NAVY)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGURES_DIR / "fig1_model_pareto.png", dpi=300)
    plt.close(fig)


def _plot_cm(ax, cm: np.ndarray, labels: list[str], title: str, cmap: str = "Greens") -> None:
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    norm = cm / row_sums
    ax.imshow(norm, interpolation="nearest", cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            pct = norm[i, j] * 100.0
            txt_col = "white" if norm[i, j] > 0.55 else "#0F172A"
            ax.text(j, i, f"{val}\n({pct:.0f}%)", ha="center", va="center", color=txt_col, fontsize=7.5)


def fig2_confusion_matrices() -> None:
    with open(METRICS_DIR / "exp2_multidomain_eval.json", "r", encoding="utf-8") as f:
        data = json.load(f)["combined_test"]

    cls_labels = ["Plastic", "Paper", "Cardboard", "Metal", "Glass", "Trash"]
    slot_labels = ["S1 Plastic", "S2 Paper/Card", "S3 Metal", "S4 Glass", "S5 General"]

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 10.2), dpi=300)
    _plot_cm(
        axes[0, 0],
        np.array(data["baseline_mobilenet_v3_small"]["cm_6"]),
        cls_labels,
        f"Stage 1 Baseline (TrashNet MobileNetV3-Small)\nCombined Test 6-Class Acc={data['baseline_mobilenet_v3_small']['acc_6']*100:.1f}%",
        cmap="Oranges",
    )
    _plot_cm(
        axes[0, 1],
        np.array(data["winner_jev_fused"]["cm_6"]),
        cls_labels,
        f"Stage 2 Winner (Multi-Domain JEV-Fused)\nCombined Test 6-Class Acc={data['winner_jev_fused']['acc_6']*100:.1f}%",
        cmap="Greens",
    )
    _plot_cm(
        axes[1, 0],
        np.array(data["baseline_mobilenet_v3_small"]["cm_5"]),
        slot_labels,
        f"Baseline 5-Slot Physical Mapping\n5-Slot Macro-F1={data['baseline_mobilenet_v3_small']['slot_f1_5']*100:.1f}%",
        cmap="Oranges",
    )
    _plot_cm(
        axes[1, 1],
        np.array(data["winner_jev_fused"]["cm_5"]),
        slot_labels,
        f"Stage 2 Winner 5-Slot Physical Mapping\n5-Slot Macro-F1={data['winner_jev_fused']['slot_f1_5']*100:.1f}%",
        cmap="Greens",
    )

    fig.suptitle("Multi-Domain Held-Out Confusion Matrices (TrashNet + RealWaste Combined Test)", fontsize=13, fontweight="bold", color=NAVY)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGURES_DIR / "fig2_confusion_matrices.png", dpi=300)
    plt.close(fig)


def fig3_calibration_reliability() -> None:
    with open(METRICS_DIR / "exp1_architecture_benchmark.json", "r", encoding="utf-8") as f:
        exp1 = json.load(f)
    df = pd.read_csv(METRICS_DIR / "exp1_architecture_benchmark.csv")
    df_trained = df[df["arch_key"] != "openclip_vit_b32"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=300)

    # Left: ECE Before vs After Temperature Scaling
    x = np.arange(len(df_trained))
    w = 0.35
    b1 = ax1.bar(x - w / 2, df_trained["ece_before"] * 100.0, width=w, label="Before Temp Scaling (T=1.0)", color=AMBER)
    b2 = ax1.bar(x + w / 2, df_trained["ece_after"] * 100.0, width=w, label="After Temp Scaling (T*)", color=EMERALD)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{r['model']}\n(T*={r['optimal_T']:.2f})" for _, r in df_trained.iterrows()], fontsize=8.0)
    ax1.set_ylabel("Expected Calibration Error — ECE (%) ↓")
    ax1.set_title("(a) Test ECE Reduction via Validation Temperature Scaling")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax1.legend()

    # Right: Reliability Diagram for top model (pick lowest ece_after or resnet18)
    best_arch = df_trained.sort_values("macro_f1_6cls", ascending=False).iloc[0]["arch_key"]
    cal = exp1["calibration_details"][best_arch]
    for key, label, col, marker in [
        ("bins_before", f"Uncalibrated (ECE={cal['ece_before']*100:.2f}%)", AMBER, "s"),
        ("bins_after", f"Calibrated T*={cal['temperature']:.2f} (ECE={cal['ece_after']*100:.2f}%)", EMERALD, "o"),
    ]:
        bins = [b for b in cal[key] if b["count"] > 0]
        confs = [b["avg_confidence"] for b in bins]
        accs = [b["avg_accuracy"] for b in bins]
        ax2.plot(confs, accs, marker=marker, linewidth=2.0, markersize=6, color=col, label=label)

    ax2.plot([0, 1], [0, 1], "--", color="#64748B", linewidth=1.2, label="Perfect Calibration")
    ax2.set_xlabel("Predicted Confidence")
    ax2.set_ylabel("Observed Accuracy")
    ax2.set_title(f"(b) Reliability Diagram ({best_arch})")
    ax2.set_xlim(0.25, 1.02)
    ax2.set_ylim(0.25, 1.02)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left")

    fig.suptitle("Confidence Calibration Analysis Before & After Temperature Scaling", fontsize=13, fontweight="bold", color=NAVY)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGURES_DIR / "fig3_calibration_reliability.png", dpi=300)
    plt.close(fig)


def fig4_risk_coverage_ood() -> None:
    with open(METRICS_DIR / "exp3_risk_coverage_ood.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    df = pd.DataFrame(data["sweep"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=300)

    for method, label, col, marker in [
        ("raw_softmax", "Raw Softmax Gate", AMBER, "^"),
        ("jev_margin_gate", "Calibrated JEV Margin Gate", BLUE, "s"),
        ("jev_qdrant_cosine_gate", "JEV + Qdrant Cosine Gate", EMERALD, "o"),
    ]:
        sub = df[df["method"] == method].sort_values("rejection_rate")
        ax1.plot(
            sub["rejection_rate"] * 100.0,
            sub["ood_trash_contamination_rate"] * 100.0,
            marker=marker,
            linewidth=2.2,
            color=col,
            label=f"{label} (Contam. %)",
        )

    ax1.set_xlabel("Fallback / Rejection Rate to Slot 5 (%)")
    ax1.set_ylabel("OOD/Trash -> Recyclable Contamination Rate (%) ↓")
    ax1.set_title("(a) Recyclable Stream Contamination vs. Slot-5 Abstention Rate")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=8.5)

    palette = [AMBER, BLUE, TEAL, SLATE, NAVY, EMERALD]
    for idx, (label, curve) in enumerate(data["roc_curves"].items()):
        ax2.plot(
            curve["fpr"],
            curve["tpr"],
            linewidth=2.0,
            color=palette[idx % len(palette)],
            label=f"{label} (AUROC={curve['auroc']:.3f})",
        )
    ax2.plot([0, 1], [0, 1], "--", color="#94A3B8", linewidth=1.2)
    ax2.set_xlabel("False Positive Rate (ID Rejected)")
    ax2.set_ylabel("True Positive Rate (OOD Caught)")
    ax2.set_title("(b) True OOD Detection ROC (Food Organics, Vegetation, Textile)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=8.0)

    fig.suptitle("Contamination Prevention & Out-of-Distribution Rejection Sweeps", fontsize=13, fontweight="bold", color=NAVY)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGURES_DIR / "fig4_risk_coverage_ood.png", dpi=300)
    plt.close(fig)


def fig5_qdrant_fewshot_adaptation() -> None:
    with open(METRICS_DIR / "exp4_qdrant_fewshot.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    with open(METRICS_DIR / "exp2_multidomain_eval.json", "r", encoding="utf-8") as f:
        exp2 = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=300)

    ks = [r["k"] for r in data["k_sweep_trashnet"]]
    acc6 = [r["acc_6"] * 100.0 for r in data["k_sweep_trashnet"]]
    sf1 = [r["slot_f1_5"] * 100.0 for r in data["k_sweep_trashnet"]]
    ax1.plot(ks, acc6, marker="o", linewidth=2.2, color=NAVY, label="6-Class Accuracy (%)")
    ax1.plot(ks, sf1, marker="s", linewidth=2.2, color=EMERALD, label="5-Slot Macro-F1 (%)")
    for k, a in zip(ks, acc6):
        ax1.text(k, a + 0.35, f"{a:.1f}%", ha="center", fontsize=8.0)
    ax1.set_xticks(ks)
    ax1.set_xlabel("Qdrant Top-k Neighbors")
    ax1.set_ylabel("Score (%)")
    ax1.set_title(f"(a) Qdrant Distance-Weighted k-NN Sweep ({data['backbone']})")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    fs = data["fewshot_qdrant_adaptation"]
    shots = [r["shots_per_class"] for r in fs]
    fs_acc = [r["acc_6"] * 100.0 for r in fs]
    fs_sf1 = [r["slot_f1_5"] * 100.0 for r in fs]
    head_acc = data["trashnet_head_on_realwaste"]["acc_6"] * 100.0
    oracle_acc = exp2["realwaste_id_test"]["winner_jev_fused"]["acc_6"] * 100.0

    ax2.plot(shots, fs_acc, marker="o", linewidth=2.4, color=BLUE, label="Qdrant Few-Shot Adaptation (6-Class Acc)")
    ax2.plot(shots, fs_sf1, marker="s", linewidth=2.2, color=TEAL, label="Qdrant Few-Shot Adaptation (5-Slot F1)")
    ax2.axhline(head_acc, linestyle="--", color=RED, linewidth=1.6, label=f"TrashNet Linear Head Only ({head_acc:.1f}%)")
    ax2.axhline(oracle_acc, linestyle=":", color=EMERALD, linewidth=1.8, label=f"Multi-Domain Fine-Tuned ({oracle_acc:.1f}%)")
    for s, a in zip(shots, fs_acc):
        ax2.text(s, a + 1.2, f"{a:.1f}%", ha="center", fontsize=8.0, color=BLUE)

    ax2.set_xticks(shots)
    ax2.set_xlabel("New RealWaste Reference Vectors Added per Class (Zero Retraining)")
    ax2.set_ylabel("RealWaste Test Performance (%)")
    ax2.set_title("(b) Zero-Retraining Domain Adaptation via Qdrant Upsert")
    ax2.set_ylim(max(20, head_acc - 10), 100)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=8.0)

    fig.suptitle("Qdrant Dynamic Vector Retrieval & Zero-Retraining Domain Adaptation", fontsize=13, fontweight="bold", color=NAVY)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGURES_DIR / "fig5_qdrant_fewshot_adaptation.png", dpi=300)
    plt.close(fig)


def fig6_clutter_benchmark() -> None:
    df = pd.read_csv(METRICS_DIR / "exp5_clutter_benchmark.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=300)

    metrics = ["overall_3class_acc", "single_item_recall", "clutter_f1", "empty_bay_recall"]
    metric_labels = ["Overall 3-State Acc", "Single-Item Recall", "Clutter F1", "Empty-Bay Recall"]
    x = np.arange(len(metrics))
    w = 0.25
    colors = [AMBER, BLUE, EMERALD]

    for i, (_, row) in enumerate(df.iterrows()):
        vals = [row[m] * 100.0 for m in metrics]
        bars = ax1.bar(x + (i - 1) * w, vals, width=w, label=row["detector"], color=colors[i % len(colors)])
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(metric_labels, fontsize=8.8)
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(0, 112)
    ax1.set_title("(a) 300-Frame Intake-Bay State Recognition")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=8.2)

    bars2 = ax2.barh(df["detector"], df["avg_latency_ms"], color=colors[: len(df)], height=0.45)
    for b in bars2:
        w_val = b.get_width()
        ax2.text(w_val + 0.5, b.get_y() + b.get_height() / 2, f"{w_val:.1f} ms", va="center", fontsize=9.0, fontweight="bold")
    ax2.set_xlabel("Average Detection Latency per Frame (ms)")
    ax2.set_title("(b) Foreground & Clutter Detector Latency")
    ax2.set_xlim(0, df["avg_latency_ms"].max() * 1.28)
    ax2.grid(True, axis="x", linestyle="--", alpha=0.4)

    fig.suptitle("Foreground Localization, Clutter Flagging & Empty-Bay Rejection Benchmark", fontsize=13, fontweight="bold", color=NAVY)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGURES_DIR / "fig6_clutter_benchmark.png", dpi=300)
    plt.close(fig)


def fig7_pipeline_ablation() -> None:
    df = pd.read_csv(METRICS_DIR / "exp6_pipeline_ablation.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.4), dpi=300)

    short_labels = [
        "1. Baseline\nArgmax",
        "2. JEV\nOnly",
        "3. Qdrant\nOnly",
        "4. OpenCLIP\nOnly",
        "5. JEV +\nQdrant",
        "6. Ideal\nHybrid",
    ]
    x = np.arange(len(df))
    w = 0.36
    b1 = ax1.bar(x - w / 2, df["accepted_sort_accuracy"] * 100.0, width=w, label="Accepted Sort Accuracy (%) ↑", color=EMERALD)
    b2 = ax1.bar(x + w / 2, df["ood_trash_contamination_rate"] * 100.0, width=w, label="OOD/Trash Contamination (%) ↓", color=RED)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=8.2)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_ylim(0, 112)
    ax1.set_title("(a) Recyclable Accuracy vs. Contamination Rate (600 ID+OOD Items)")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=8.3)

    colors = [SLATE, BLUE, TEAL, AMBER, NAVY, EMERALD]
    b3 = ax2.bar(x, df["amortized_vision_ms"], color=colors, width=0.52)
    for idx, b in enumerate(b3):
        h = b.get_height()
        esc = df.iloc[idx]["vlm_escalation_rate"] * 100.0
        ax2.text(b.get_x() + b.get_width() / 2, h + 2.0, f"{h:.1f}ms\n(VLM {esc:.0f}%)", ha="center", va="bottom", fontsize=7.6)

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=8.2)
    ax2.set_ylabel("Amortized Edge CPU Latency (ms)")
    ax2.set_ylim(0, df["amortized_vision_ms"].max() * 1.25)
    ax2.set_title("(b) Amortized Latency & Selective VLM Escalation Rate")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("End-to-End 6-Pipeline Ablation Study (Accuracy, Contamination & Compute)", fontsize=13, fontweight="bold", color=NAVY)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGURES_DIR / "fig7_pipeline_ablation.png", dpi=300)
    plt.close(fig)


def fig8_corruption_robustness() -> None:
    df = pd.read_csv(METRICS_DIR / "exp6_corruption_robustness.csv")
    fig, ax = plt.subplots(figsize=(11.2, 5.2), dpi=300)

    x = np.arange(len(df))
    w = 0.26
    b1 = ax.bar(x - w, df["ungated_accuracy"] * 100.0, width=w, label="Ungated Baseline Accuracy (%)", color=AMBER)
    b2 = ax.bar(x, df["cascaded_accepted_accuracy"] * 100.0, width=w, label="Cascaded Hybrid Accepted Accuracy (%)", color=EMERALD)
    b3 = ax.bar(x + w, df["cascaded_fallback_rate"] * 100.0, width=w, label="Safe Slot-5 Fallback Rate (%)", color=BLUE)

    for b in list(b1) + list(b2) + list(b3):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    pretty = {
        "clean": "Clean\nIntake",
        "low_light": "Low Light\n(-45%)",
        "led_glare": "LED Specular\nGlare",
        "defocus_blur": "Defocus\nBlur",
        "motion_blur": "Drop Motion\nBlur",
        "occlusion_20pct": "20% Center\nOcclusion",
    }
    ax.set_xticks(x)
    ax.set_xticklabels([pretty.get(c, c) for c in df["corruption"]], fontsize=9.0)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Intake-Bay Visual Degradation Stress Test: Ungated vs. Ideal Cascaded Hybrid")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=8.8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig8_corruption_robustness.png", dpi=300)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig1_model_pareto()
    fig2_confusion_matrices()
    fig3_calibration_reliability()
    fig4_risk_coverage_ood()
    fig5_qdrant_fewshot_adaptation()
    fig6_clutter_benchmark()
    fig7_pipeline_ablation()
    fig8_corruption_robustness()
    print(f"Generated all 8 figures in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
