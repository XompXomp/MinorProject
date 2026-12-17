"""Generate 4 publication-quality figures for the Minor Project Synopsis & Presentation."""
from __future__ import annotations

import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Wedge

# Eco-tech palette matching Dr. Maher Alrahhal's guide & modern hardware engineering
NAVY = "#16362E"       # Deep forest green
EMERALD = "#246B51"    # Primary emerald
MINT = "#E6EDDC"       # Soft mint fill
CREAM = "#F6F6EF"      # Warm cream background
WHITE = "#FFFFFF"
SLATE = "#334155"
MUTED = "#64748B"
LINE = "#94A3B8"
AMBER = "#B45309"
AMBER_BG = "#FEF3C7"
BLUE = "#1D4ED8"
BLUE_BG = "#EFF6FF"
PURPLE = "#6D28D9"
PURPLE_BG = "#F5F3FF"

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.unicode_minus"] = False


def draw_box(
    ax, x, y, w, h, title, subtitle="", fc=WHITE, ec=EMERALD, lw=1.6,
    title_color=NAVY, sub_color=SLATE, title_size=9.5, sub_size=7.8,
    radius=0.018, title_bold=True
):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    cx = x + w / 2.0
    if subtitle:
        ax.text(
            cx, y + h * 0.66, title, ha="center", va="center",
            fontsize=title_size, fontweight="bold" if title_bold else "normal",
            color=title_color, zorder=4
        )
        ax.text(
            cx, y + h * 0.30, subtitle, ha="center", va="center",
            fontsize=sub_size, color=sub_color, linespacing=1.25, zorder=4
        )
    else:
        ax.text(
            cx, y + h * 0.5, title, ha="center", va="center",
            fontsize=title_size, fontweight="bold" if title_bold else "normal",
            color=title_color, linespacing=1.25, zorder=4
        )
    return box


def draw_arrow(ax, x1, y1, x2, y2, color=NAVY, lw=1.6, style="-|>", rad=0.0, ls="-"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=13,
        linewidth=lw, color=color, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=2
    )
    ax.add_patch(arr)


def draw_polyline_arrow(ax, pts, color=NAVY, lw=1.7, ls="-", zorder=2):
    """Draw a clean multi-segment orthogonal/elbow path ending with an arrowhead."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, linewidth=lw, linestyle=ls, solid_capstyle="round", zorder=zorder)
    arr = FancyArrowPatch(
        pts[-2], pts[-1],
        arrowstyle="-|>", mutation_scale=13,
        linewidth=lw, color=color, linestyle=ls, zorder=zorder
    )
    ax.add_patch(arr)


def make_fig1_system_architecture() -> None:
    fig, ax = plt.subplots(figsize=(13.5, 7.6), dpi=300)
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Title banner
    ax.text(
        0.5, 0.965,
        "Proposed End-to-End Smart Waste Sorting Bin System Architecture",
        ha="center", va="center", fontsize=14, fontweight="bold", color=NAVY
    )
    ax.text(
        0.5, 0.932,
        "Separating Offline Model Preparation & Vector Indexing (Major Project) from Online Real-Time Edge Sorting",
        ha="center", va="center", fontsize=9.5, color=MUTED
    )

    # Zone 1: Offline Training & Indexing (Top)
    z1 = FancyBboxPatch(
        (0.03, 0.645), 0.94, 0.245,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor=BLUE_BG, edgecolor="#93C5FD", linewidth=1.5, linestyle="--", zorder=1
    )
    ax.add_patch(z1)
    ax.text(
        0.048, 0.870,
        "OFFLINE PREPARATION & MODEL SELECTION (Major Project Training & Indexing)",
        ha="left", va="center", fontsize=9.2, fontweight="bold", color=BLUE, zorder=4
    )

    draw_box(
        ax, 0.055, 0.675, 0.19, 0.155,
        "Multi-Source Datasets",
        "TrashNet (6 cls, 2,527 imgs)\nTACO (cluttered) & RealWaste\n+ Custom Bin-Camera Frames",
        fc=WHITE, ec="#60A5FA"
    )
    draw_box(
        ax, 0.295, 0.675, 0.19, 0.155,
        "Preprocessing &\nLeakage-Safe Split",
        "Stratified 70/15/15 Split\nLighting & Crop Augment.\n5-Slot Label Harmonization",
        fc=WHITE, ec="#60A5FA"
    )
    draw_box(
        ax, 0.535, 0.675, 0.21, 0.155,
        "Vision Model Candidates",
        "Baseline: MobileNetV3\nJEV Discriminative Gate\nYOLOv8n/11n + VLM Fallback",
        fc=WHITE, ec="#60A5FA"
    )
    draw_box(
        ax, 0.785, 0.675, 0.16, 0.155,
        "Qdrant Vector DB\n& Model Weights",
        "Local Reference\nEmbeddings + ONNX/\nNCNN Edge Weights",
        fc=WHITE, ec=BLUE, lw=1.8
    )

    draw_arrow(ax, 0.245, 0.752, 0.295, 0.752, color=BLUE)
    draw_arrow(ax, 0.485, 0.752, 0.535, 0.752, color=BLUE)
    draw_arrow(ax, 0.745, 0.752, 0.785, 0.752, color=BLUE)

    # Zone 2: Online Real-Time Smart Bin Operation (Bottom)
    z2 = FancyBboxPatch(
        (0.03, 0.045), 0.94, 0.535,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor=MINT, edgecolor="#86EFAC", linewidth=1.6, zorder=1
    )
    ax.add_patch(z2)
    ax.text(
        0.048, 0.558,
        "ONLINE REAL-TIME PHYSICAL SMART BIN OPERATION (Edge Compute + Mechatronic Actuation)",
        ha="left", va="center", fontsize=9.2, fontweight="bold", color=NAVY, zorder=4
    )

    # Row 1 inside Zone 2: Sensing -> Edge Vision -> Decision Gate -> Disposal Rules
    draw_box(
        ax, 0.055, 0.365, 0.175, 0.155,
        "1. Intake Sensing",
        "User Places Item in Bay\nIR / Ultrasonic Trigger\nCSI Camera + LED Ring",
        fc=WHITE, ec=EMERALD
    )
    draw_box(
        ax, 0.275, 0.365, 0.23, 0.155,
        "2. Edge Vision Pipeline",
        "Raspberry Pi 5 / Jetson\nYOLO Foreground Crop +\nDiscriminative / Qdrant / VLM",
        fc=WHITE, ec=EMERALD
    )
    draw_box(
        ax, 0.55, 0.365, 0.20, 0.155,
        "3. Confidence Gate",
        "Conf >= tau & Margin >= delta\nLow-Conf -> Re-scan (1x)\nor Slot 5 Fallback",
        fc=AMBER_BG, ec=AMBER
    )
    draw_box(
        ax, 0.79, 0.365, 0.155, 0.155,
        "4. Disposal Rules",
        "Local JSON Mapping\nClass -> Physical Slot\n(1 to 5) & Angle",
        fc=WHITE, ec=EMERALD
    )

    draw_arrow(ax, 0.23, 0.442, 0.275, 0.442, color=NAVY)
    draw_arrow(ax, 0.505, 0.442, 0.55, 0.442, color=NAVY)
    draw_arrow(ax, 0.75, 0.442, 0.79, 0.442, color=NAVY)

    # Link offline weights/Qdrant cleanly into top of Edge Vision Pipeline
    draw_polyline_arrow(
        ax, [(0.865, 0.675), (0.865, 0.612), (0.39, 0.612), (0.39, 0.528)],
        color=BLUE, lw=1.6, ls="--", zorder=4
    )
    ax.text(
        0.63, 0.625, "Deployed Edge Weights & Qdrant Reference Index",
        fontsize=8.1, color=BLUE, ha="center", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", fc=WHITE, ec="#93C5FD", lw=0.8), zorder=5
    )

    # Row 2 inside Zone 2: Hardware Actuation & Telemetry
    draw_box(
        ax, 0.055, 0.08, 0.25, 0.17,
        "5. ESP32 Actuator Controller",
        "UART / Serial Command from Edge CPU\nNEMA-17 Stepper + Hall Home Sensor\nMG996R Servo Intake Flap Drive",
        fc=WHITE, ec=NAVY, lw=1.8
    )
    draw_box(
        ax, 0.365, 0.08, 0.26, 0.17,
        "6. 5-Compartment Carousel",
        "S1 Plastic (0°) | S2 Paper (72°)\nS3 Metal (144°) | S4 Glass (216°)\nS5 General / Uncertain (288°)",
        fc=CREAM, ec=NAVY, lw=1.8
    )
    draw_box(
        ax, 0.685, 0.08, 0.26, 0.17,
        "7. Monitoring Dashboard",
        "Ultrasonic Bin Fill-Level Sensors\nSorted Item Log & Latency Telemetry\nUncertain-Item Human Review Queue",
        fc=PURPLE_BG, ec=PURPLE, lw=1.6
    )

    # Clean orthogonal elbow from Box 4 (Disposal Rules) through channel y=0.305 to Box 5 (ESP32)
    draw_polyline_arrow(
        ax, [(0.865, 0.365), (0.865, 0.308), (0.18, 0.308), (0.18, 0.258)],
        color=NAVY, lw=1.7, zorder=4
    )
    ax.text(
        0.52, 0.319, "Target Slot & Carousel Angle Command (Serial / UART)",
        fontsize=8.0, fontweight="bold", color=NAVY, ha="center",
        bbox=dict(boxstyle="round,pad=0.15", fc=MINT, ec="none"), zorder=5
    )

    draw_arrow(ax, 0.305, 0.165, 0.365, 0.165, color=NAVY)
    draw_arrow(ax, 0.625, 0.165, 0.685, 0.165, color=PURPLE)

    fig.tight_layout(pad=0.3)
    fig.savefig(ASSETS_DIR / "fig1_system_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_mechanical_bin_layout() -> None:
    fig = plt.figure(figsize=(13.8, 7.2), dpi=300)
    fig.patch.set_facecolor(WHITE)

    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.1], wspace=0.14)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    fig.suptitle(
        "Physical Smart Dustbin Mechanical Architecture & 5-Compartment Rotary Carousel",
        fontsize=13.5, fontweight="bold", color=NAVY, y=0.97
    )

    # --- Left Panel: Side Cross-Section ---
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 11.2)
    ax1.axis("off")
    ax1.set_title("A. Side Cross-Section (Sensing Bay + Actuation)", fontsize=11, fontweight="bold", color=EMERALD, pad=8)

    # Outer cylindrical body (wider for generous label padding)
    ax1.add_patch(FancyBboxPatch((0.9, 0.7), 8.2, 9.7, boxstyle="round,pad=0.05,rounding_size=0.25",
                                 facecolor="#F8FAFC", edgecolor=NAVY, linewidth=2.2))

    # Top enclosed inspection hood
    ax1.add_patch(FancyBboxPatch((1.2, 7.15), 7.6, 2.9, boxstyle="round,pad=0.04,rounding_size=0.18",
                                 facecolor=MINT, edgecolor=EMERALD, linewidth=1.6))
    ax1.text(5.0, 9.72, "Enclosed Vision Inspection Bay", ha="center", va="center", fontsize=9.6, fontweight="bold", color=NAVY)

    # Camera + LED ring
    ax1.add_patch(FancyBboxPatch((3.55, 8.75), 2.9, 0.56, boxstyle="round,pad=0.02,rounding_size=0.10",
                                 facecolor=NAVY, edgecolor=NAVY))
    ax1.text(5.0, 9.03, "CSI Camera + LED Ring", ha="center", va="center", fontsize=8.0, color=WHITE, fontweight="bold")

    # IR Presence sensor
    ax1.add_patch(FancyBboxPatch((1.45, 7.75), 2.15, 0.55, boxstyle="round,pad=0.02,rounding_size=0.08",
                                 facecolor=BLUE_BG, edgecolor=BLUE, linewidth=1.2))
    ax1.text(2.52, 8.02, "IR / Ultrasonic\nTrigger", ha="center", va="center", fontsize=7.5, color=BLUE, fontweight="bold")

    # Sample item on intake tray
    ax1.add_patch(FancyBboxPatch((4.1, 7.45), 1.8, 0.65, boxstyle="round,pad=0.02,rounding_size=0.10",
                                 facecolor=AMBER_BG, edgecolor=AMBER, linewidth=1.5))
    ax1.text(5.0, 7.77, "Waste Item", ha="center", va="center", fontsize=8.0, color=AMBER, fontweight="bold")

    # Flap note inside right side of inspection bay
    ax1.text(7.35, 7.95, "Servo Intake Flap\n(Opens After Align)", ha="center", va="center",
             fontsize=7.6, color=EMERALD, fontweight="bold")

    # Motorized intake flap / trapdoor in the gap between bay (y=7.15) and drum (y=6.15)
    ax1.plot([1.45, 4.70], [6.75, 6.75], color=NAVY, lw=4.5)
    ax1.plot([5.30, 8.40], [6.75, 6.32], color=EMERALD, lw=4.5, ls="--")

    # Middle rotating drum (5 compartments)
    ax1.add_patch(FancyBboxPatch((1.2, 2.3), 7.6, 3.8, boxstyle="round,pad=0.03,rounding_size=0.15",
                                 facecolor=CREAM, edgecolor=SLATE, linewidth=1.6))
    ax1.text(5.0, 5.75, "Rotating 5-Compartment Drum", ha="center", va="center", fontsize=9.4, fontweight="bold", color=NAVY)

    # Central shaft
    ax1.add_patch(patches.Rectangle((4.82, 1.9), 0.36, 3.55, facecolor=SLATE, edgecolor=NAVY))
    ax1.text(3.0, 3.9, "Active Aligned\nSlot Beneath\nDrop Chute", ha="center", va="center", fontsize=8.4, color=NAVY, fontweight="bold")
    ax1.text(7.0, 3.9, "Ultrasonic\nFill-Level\nSensors (x5)", ha="center", va="center", fontsize=8.4, color=SLATE, fontweight="bold")

    # Bottom motor + electronics bay
    ax1.add_patch(FancyBboxPatch((1.2, 0.95), 7.6, 1.05, boxstyle="round,pad=0.03,rounding_size=0.12",
                                 facecolor="#E2E8F0", edgecolor=NAVY, linewidth=1.4))
    ax1.text(5.0, 1.48, "NEMA-17 Stepper + Hall Home Sensor\nRaspberry Pi 5 / Jetson + ESP32 Controller Bay", ha="center", va="center",
             fontsize=8.0, fontweight="bold", color=NAVY, linespacing=1.35)

    # --- Right Panel: Top-Down 5-Slot Carousel ---
    ax2.set_xlim(-1.45, 1.45)
    ax2.set_ylim(-1.45, 1.45)
    ax2.set_aspect("equal")
    ax2.axis("off")
    ax2.set_title("B. Top-Down 5-Compartment Rotary Carousel (72° Indexing)", fontsize=11, fontweight="bold", color=EMERALD, pad=8)

    slot_specs = [
        (1, "Slot 1\nPlastic\n(0°)", "#DBEAFE", "#1D4ED8"),
        (2, "Slot 2\nPaper &\nCardboard\n(72°)", "#FEF3C7", "#B45309"),
        (3, "Slot 3\nMetal\n(144°)", "#E2E8F0", "#334155"),
        (4, "Slot 4\nGlass\n(216°)", "#D1FAE5", "#047857"),
        (5, "Slot 5\nGeneral /\nUncertain\n(288°)", "#F3F4F6", "#4B5563"),
    ]

    for idx, (sid, label, fc, ec) in enumerate(slot_specs):
        center_deg = 90.0 - idx * 72.0
        theta1 = center_deg - 36.0
        theta2 = center_deg + 36.0
        wedge = Wedge((0, 0), 1.08, theta1, theta2, width=0.80, facecolor=fc, edgecolor=ec, linewidth=2.0)
        ax2.add_patch(wedge)
        rad = math.radians(center_deg)
        tx, ty = 0.70 * math.cos(rad), 0.70 * math.sin(rad)
        ax2.text(tx, ty, label, ha="center", va="center", fontsize=8.6, fontweight="bold", color=NAVY)

    hub = patches.Circle((0, 0), 0.28, facecolor=NAVY, edgecolor=WHITE, linewidth=2.0, zorder=5)
    ax2.add_patch(hub)
    ax2.text(0, 0, "Stepper\nShaft\n(Home 0°)", ha="center", va="center", fontsize=7.5, fontweight="bold", color=WHITE, zorder=6)

    ax2.annotate(
        "Fixed Intake Chute\n(Target Alignment Zone)",
        xy=(0, 1.09), xytext=(0, 1.32),
        ha="center", va="center", fontsize=8.6, fontweight="bold", color=EMERALD,
        arrowprops=dict(arrowstyle="-|>", color=EMERALD, lw=2.0)
    )

    fig.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.04, wspace=0.10)
    fig.savefig(ASSETS_DIR / "fig2_mechanical_bin_layout.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_gantt_timeline() -> None:
    fig, ax = plt.subplots(figsize=(13.2, 6.4), dpi=300)
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor("#FAFDF9")

    tasks = [
        ("1. Hardware & Camera Procurement + CAD", 1, 3, EMERALD),
        ("2. Dataset Prep (TrashNet/TACO) & Bin Camera Capture", 2, 4, BLUE),
        ("3. Vision Pipeline (Baseline, JEV, YOLO, Qdrant, VLM)", 4, 5, NAVY),
        ("4. Mechanical Assembly, ESP32 Stepper/Servo & Camera Mount", 6, 5, EMERALD),
        ("5. End-to-End Hardware Testing, Clutter & Calibration", 9, 4, AMBER),
        ("6. Companion Web Dashboard & Local Disposal Rules UI", 11, 3, PURPLE),
        ("7. GitHub Release, Final Thesis (Ch. 1–5) & Conf. Paper", 13, 4, NAVY),
    ]

    y_pos = list(range(len(tasks) - 1, -1, -1))
    for y, (name, start, dur, color) in zip(y_pos, tasks):
        ax.barh(y, dur, left=start - 1, height=0.56, color=color, edgecolor=NAVY, linewidth=0.9, alpha=0.92, zorder=3)
        end_w = start + dur - 1
        ax.text(
            start - 1 + dur / 2.0, y,
            f"W{start}–W{end_w}",
            ha="center", va="center", color=WHITE, fontsize=8.8, fontweight="bold", zorder=4
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([t[0] for t in tasks], fontsize=9.6, fontweight="bold", color=NAVY)
    ax.set_xticks(range(0, 17))
    ax.set_xticklabels([f"W{i}" if i > 0 else "Start" for i in range(0, 17)], fontsize=8.8, color=SLATE)
    ax.set_xlim(0, 16)
    ax.set_ylim(-0.6, len(tasks) - 0.15)
    ax.grid(axis="x", linestyle="--", alpha=0.45, color=LINE, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(LINE)
    ax.spines["bottom"].set_color(LINE)

    milestones = [
        (5, "M1: Data & CAD Ready", 6.45),
        (10, "M2: Bin Hardware Integrated", 6.45),
        (13, "M3: Live Lab Eval Done", 6.45),
        (16, "M4: Thesis & GitHub", 6.45),
    ]
    for wk, mlabel, my in milestones:
        ax.axvline(wk, color=AMBER, linestyle=":", linewidth=1.3, zorder=2)
        ax.text(wk - 0.15, my, mlabel, rotation=0, ha="right", va="bottom",
                fontsize=7.6, fontweight="bold", color=AMBER,
                bbox=dict(boxstyle="round,pad=0.18", fc=AMBER_BG, ec=AMBER, lw=0.7))

    ax.set_title(
        "Next-Semester Major Project Implementation Roadmap (16 Weeks)",
        fontsize=13.5, fontweight="bold", color=NAVY, pad=26
    )
    ax.set_xlabel("Major Project Timeline (Weeks 1–16)", fontsize=10, fontweight="bold", color=SLATE, labelpad=8)

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "fig3_gantt_timeline.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4_decision_flow() -> None:
    fig, ax = plt.subplots(figsize=(13.5, 6.8), dpi=300)
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5, 0.96,
        "Confidence-Gated Vision & Actuation Decision Pipeline",
        ha="center", va="center", fontsize=13.5, fontweight="bold", color=NAVY
    )
    ax.text(
        0.5, 0.923,
        "Preventing Recyclable Stream Contamination via Margin Gating, Re-Scan Prompting, and Safe Slot-5 Fallback",
        ha="center", va="center", fontsize=9.3, color=MUTED
    )

    # Row 1: Trigger -> Capture -> Vision -> Confidence Gate
    draw_box(ax, 0.03, 0.67, 0.16, 0.17, "1. Proximity\nTrigger", "IR / Ultrasonic detects\nitem in intake bay", fc=MINT, ec=EMERALD)
    draw_box(ax, 0.225, 0.67, 0.175, 0.17, "2. Capture &\nYOLO Detect", "LED on, capture frame,\nforeground crop + clutter", fc=WHITE, ec=EMERALD)
    draw_box(ax, 0.435, 0.67, 0.21, 0.17, "3. Vision Classification", "Discriminative (JEV) /\nQdrant Vector Search /\nOptional VLM Fallback", fc=BLUE_BG, ec=BLUE)
    draw_box(ax, 0.68, 0.655, 0.29, 0.20, "4. Confidence & Margin Gate", "Accept ONLY if:\nConf >= tau  AND  (Top1 - Top2) >= delta\nAND single non-cluttered object", fc=AMBER_BG, ec=AMBER, lw=1.9)

    draw_arrow(ax, 0.19, 0.755, 0.225, 0.755, color=NAVY)
    draw_arrow(ax, 0.40, 0.755, 0.435, 0.755, color=NAVY)
    draw_arrow(ax, 0.645, 0.755, 0.68, 0.755, color=NAVY)

    # YES branch (Left side, clean orthogonal channel at y=0.585)
    draw_box(ax, 0.04, 0.31, 0.23, 0.17, "YES: Local Disposal\nRules Lookup", "Map class -> Slot 1..5\n& target carousel angle", fc=MINT, ec=EMERALD, lw=1.7)
    draw_box(ax, 0.32, 0.31, 0.25, 0.17, "Motorized Alignment", "ESP32 drives stepper to\nshortest angular delta\n& verifies Hall/limit", fc=WHITE, ec=NAVY, lw=1.7)
    draw_box(ax, 0.04, 0.065, 0.53, 0.155, "Open Intake Flap -> Drop Item -> Close Flap -> Log Telemetry", "Update dashboard fill-level & per-class sorting log; return to IDLE", fc=CREAM, ec=EMERALD, lw=1.6)

    # Clean orthogonal elbow from Gate bottom-left down to y=0.585, over to Box YES, and down
    draw_polyline_arrow(
        ax, [(0.74, 0.655), (0.74, 0.585), (0.155, 0.585), (0.155, 0.488)],
        color=EMERALD, lw=1.9, zorder=4
    )
    ax.text(
        0.44, 0.596, "PASS (Accepted Prediction)", fontsize=8.8, fontweight="bold", color=EMERALD, ha="center",
        bbox=dict(boxstyle="round,pad=0.2", fc=MINT, ec=EMERALD, lw=0.8), zorder=5
    )

    draw_arrow(ax, 0.27, 0.395, 0.32, 0.395, color=NAVY)
    draw_arrow(ax, 0.445, 0.31, 0.445, 0.22, color=NAVY)

    # NO branch (Right side)
    draw_box(ax, 0.65, 0.33, 0.32, 0.165, "NO: Uncertain / Cluttered\nRetry Count == 0 ?", "Check if user can re-present\nitem cleanly once", fc=AMBER_BG, ec=AMBER, lw=1.7)
    draw_box(ax, 0.625, 0.065, 0.165, 0.155, "Retry (1x Max)", "LED/UI prompt:\n'Reposition item'", fc=WHITE, ec=BLUE, lw=1.5)
    draw_box(ax, 0.815, 0.065, 0.16, 0.155, "Safe Fallback\nSlot 5 (288°)", "Route to General /\nUncertain + Flag", fc="#FEE2E2", ec="#B91C1C", lw=1.7)

    draw_arrow(ax, 0.85, 0.655, 0.85, 0.495, color=AMBER, lw=1.9)
    ax.text(0.875, 0.58, "FAIL", fontsize=8.8, fontweight="bold", color=AMBER)

    draw_polyline_arrow(ax, [(0.74, 0.33), (0.74, 0.285), (0.708, 0.285), (0.708, 0.228)], color=BLUE, lw=1.6)
    ax.text(0.67, 0.275, "Yes", fontsize=8.2, fontweight="bold", color=BLUE, ha="center")

    draw_polyline_arrow(ax, [(0.87, 0.33), (0.87, 0.285), (0.895, 0.285), (0.895, 0.228)], color="#B91C1C", lw=1.6)
    ax.text(0.928, 0.275, "No (Escalate)", fontsize=8.0, fontweight="bold", color="#B91C1C", ha="center")

    # Clean retry loop routed strictly through the open central corridor (x=0.595) up to Box 2!
    draw_polyline_arrow(
        ax, [(0.625, 0.142), (0.595, 0.142), (0.595, 0.545), (0.312, 0.545), (0.312, 0.662)],
        color=BLUE, lw=1.6, ls="--", zorder=4
    )
    ax.text(
        0.595, 0.41, "Re-capture\nLoop", fontsize=7.6, fontweight="bold", color=BLUE, ha="center",
        bbox=dict(boxstyle="round,pad=0.15", fc=WHITE, ec=BLUE, lw=0.7), zorder=5
    )

    fig.tight_layout(pad=0.3)
    fig.savefig(ASSETS_DIR / "fig4_decision_flow.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_system_architecture()
    make_fig2_mechanical_bin_layout()
    make_fig3_gantt_timeline()
    make_fig4_decision_flow()
    print("Generated all 4 figures in", ASSETS_DIR)
