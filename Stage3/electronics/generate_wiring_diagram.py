"""Generate clean, publication-grade schematic block & wiring diagram (SVG + PNG)."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT_DIR = Path(__file__).resolve().parent
OUT_PNG = OUT_DIR / "smart_bin_wiring_diagram.png"
OUT_SVG = OUT_DIR / "smart_bin_wiring_diagram.svg"


def box(ax, x, y, w, h, title, lines, fc="#ffffff", ec="#16362e", title_bg="#16362e"):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.18,rounding_size=0.35", fc=fc, ec=ec, lw=1.8, zorder=2)
    ax.add_patch(patch)
    hdr = FancyBboxPatch((x, y + h - 0.85), w, 0.85, boxstyle="round,pad=0.05,rounding_size=0.25", fc=title_bg, ec=ec, lw=1.2, zorder=3)
    ax.add_patch(hdr)
    ax.text(x + w / 2, y + h - 0.42, title, ha="center", va="center", color="white", fontweight="bold", fontsize=8.5, zorder=4)
    for i, ln in enumerate(lines):
        ax.text(x + 0.35, y + h - 1.35 - i * 0.48, ln, ha="left", va="center", color="#1e293b", fontsize=7.2, family="monospace", zorder=4)


def wire(ax, pts, color="#334155", lw=1.8, label="", lx=0, ly=0, ls="-"):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=1, solid_capstyle="round")
    ax.annotate("", xy=(xs[-1], ys[-1]), xytext=(xs[-2], ys[-2]), arrowprops=dict(arrowstyle="->", color=color, lw=lw), zorder=1)
    if label:
        ax.text(lx, ly, label, fontsize=6.6, color=color, fontweight="bold", bbox=dict(fc="#f8faf8", ec="none", pad=0.8), zorder=5)


def main() -> None:
    fig, ax = plt.subplots(figsize=(14, 8.2), dpi=240)
    fig.patch.set_facecolor("#f8faf8")
    ax.set_facecolor("#f8faf8")
    ax.set_xlim(0, 28)
    ax.set_ylim(0, 16)
    ax.axis("off")

    ax.text(14, 15.35, "Smart Waste Sorting Bin — Stage 3 Power Tree, ESP32 Pinout & Protection Schematic",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color="#16362e")
    ax.text(14, 14.8, "Isolated 5.1V Logic / 5.5V Servo Bucks  |  5x HC-SR04 (1k/2k 1% Dividers)  |  GT2 4:1 NEMA-17 + TMC2209  |  Star GND",
            ha="center", va="center", fontsize=8.5, color="#475569")

    # Power blocks (Left column)
    box(ax, 0.8, 10.6, 5.2, 3.2, "12V 10A PSU (120W)", [
        "+12V Main -> 8A Fuse",
        "Star GND Return Block",
        "Peak Load: 54.05 W",
        "Headroom: 2.22x",
    ], title_bg="#9a3412", ec="#9a3412")

    box(ax, 0.8, 6.2, 5.2, 3.2, "Buck #1 (XL4015)", [
        "12V -> 5.5V / 3.0A+",
        "Servo + NeoPixel Rail",
        "+1000uF Low-ESR Cap",
        "L>=6.3uH, Isat>=4.3A",
    ], title_bg="#b45309", ec="#b45309")

    box(ax, 0.8, 1.8, 5.2, 3.4, "Buck #2 (XL4015)", [
        "12V -> 5.1V / 5.0A",
        "RPi 5 + ESP32 Rail",
        "LC: 4.7uH + 47uF",
        "+RC Snub 188uF/0.32R",
    ], title_bg="#1d4ed8", ec="#1d4ed8")

    # Center-left: Raspberry Pi 5
    box(ax, 8.2, 1.8, 5.6, 3.4, "Raspberry Pi 5 (8 GB)", [
        "ONNX MobileNetV3-Large",
        "YOLO11n + Qdrant + UI",
        "CSI Cam (90° DFOV)",
        "UART2: 3.3V 115200 8N1",
    ], title_bg="#16362e")

    # Center: ESP32 DevKit v1
    box(ax, 9.2, 6.4, 7.2, 7.2, "ESP32 DevKit v1 (WROOM-32)", [
        "RX2  GPIO16  <- RPi TX",
        "TX2  GPIO17  -> RPi RX",
        "STEP GPIO18  -> TMC2209",
        "DIR  GPIO19  -> TMC2209",
        "EN   GPIO21  -> TMC2209 (!)",
        "PWM  GPIO13  -> MG996R",
        "DATA GPIO27  -> NeoPixel",
        "TRIG GPIO25  -> 5x HC-SR04",
        "ECHO GPIO32,33,34,35,26",
        "HALL GPIO36  <- 10k PU",
        "IR   GPIO39  <- 10k PU",
    ], fc="#edf4ec", title_bg="#246b51", ec="#16362e")

    # Right column: Actuators & Sensors
    box(ax, 19.6, 10.6, 7.5, 3.2, "TMC2209 + NEMA-17 (4:1 GT2)", [
        "VMOT: 12V + 100uF/25V",
        "VIO: 3.3V  |  1/16 uStep",
        "12,800 steps/rev (2560/slot)",
        "EN: 10k pull-up (safe boot)",
    ], title_bg="#334155")

    box(ax, 19.6, 6.8, 7.5, 2.9, "MG996R Flap + NeoPixel Ring", [
        "Servo: 5.5V Isolated + 1000uF",
        "Stall: 2.5A | 0.98 N*m @5.5V",
        "LEDs: 16x WS2812B + 330R Din",
    ], title_bg="#b45309")

    box(ax, 19.6, 1.8, 7.5, 4.1, "Sensors + Protection", [
        "5x HC-SR04 (5V VCC, shared TRIG)",
        "ECHO -> 1k/2k 1% (3.30-3.35V!)",
        "S1:G32 S2:G33 S3:G34 S4:G35 S5:G26",
        "Hall 0deg (A3144) -> G36 + 10k PU",
        "IR Break-Beam     -> G39 + 10k PU",
    ], title_bg="#0f766e")

    # Power wires routed cleanly OUTSIDE the ESP32 logic block (no deceptive pass-through!)
    wire(ax, [(6.0, 13.3), (7.0, 13.3), (7.0, 14.15), (18.4, 14.15), (18.4, 12.9), (19.6, 12.9)],
         color="#dc2626", lw=2.2, label="12V VMOT (routed around logic)", lx=10.6, ly=14.35)
    wire(ax, [(3.4, 10.6), (3.4, 9.4)], color="#dc2626", lw=2.2, label="12V", lx=3.55, ly=9.95)
    wire(ax, [(0.8, 12.2), (0.35, 12.2), (0.35, 3.5), (0.8, 3.5)], color="#dc2626", lw=2.2)
    wire(ax, [(6.0, 7.9), (7.2, 7.9), (7.2, 5.75), (18.8, 5.75), (18.8, 8.2), (19.6, 8.2)],
         color="#d97706", lw=2.0, label="5.5V Iso (Servo+LED)", lx=11.6, ly=5.95)
    wire(ax, [(6.0, 3.5), (8.2, 3.5)], color="#2563eb", lw=2.2, label="5.1V", lx=6.7, ly=3.75)
    wire(ax, [(7.1, 3.5), (7.1, 7.1), (9.2, 7.1)], color="#2563eb", lw=1.8, label="5V->LC", lx=7.25, ly=5.3)

    # Logic/Control wires
    wire(ax, [(11.0, 5.2), (11.0, 6.4)], color="#16362e", lw=2.0, label="UART2 (CRC-16)", lx=11.2, ly=5.75)
    wire(ax, [(16.4, 11.4), (19.6, 11.4)], color="#334155", lw=1.8, label="STEP/DIR/EN", lx=16.6, ly=11.65)
    wire(ax, [(16.4, 9.0), (19.6, 9.0)], color="#b45309", lw=1.8, label="PWM + LED", lx=16.8, ly=9.25)
    wire(ax, [(16.4, 7.2), (18.2, 7.2), (18.2, 4.4), (19.6, 4.4)], color="#0f766e", lw=1.8, label="TRIG/ECHO/HALL/IR", lx=16.5, ly=5.0)

    # Footer Legend
    ax.text(14, 0.75, "Safety Note: All GNDs tie at one star-ground block. Never power MG996R from ESP32/RPi 5V pins. Avoid GPIO 0/2/12/15 (strapping) and 6-11 (flash).",
            ha="center", va="center", fontsize=8.0, style="italic", color="#475569")

    plt.tight_layout()
    fig.savefig(OUT_PNG, dpi=240, bbox_inches="tight")
    fig.savefig(OUT_SVG, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_PNG} and {OUT_SVG}")


if __name__ == "__main__":
    main()
