"""Generate 2D laser-cut flat panel DXF layout for the Smart Waste Sorting Bin.

Produces Stage3/cad/laser_cut_panels.dxf on clean layers:
  CUT_OUTER      — Exterior profiles (Red)
  CUT_INNER      — Chute, bores, slots, HC-SR04 holes (Blue)
  ENGRAVE_LABELS — Part titles & slot angle markers (Green)
"""
from __future__ import annotations

import math
from pathlib import Path
import ezdxf

OUT_DXF = Path(__file__).resolve().parent / "laser_cut_panels.dxf"

OUTER_R = 230.0
DRUM_R = 212.0
BEARING_BOSS_ID = 60.0
GT2_CENTER_DIST = 148.0
NEMA17_BOLT_SPAN = 31.0
NEMA17_PILOT_DIA = 22.4

CHUTE_CX = 115.0
CHUTE_RADIAL_LEN = 150.0
CHUTE_TANGENTIAL_W = 170.0
FLAP_LEN = 146.0
FLAP_W = 166.0

US_HOLE_DIA = 16.0
US_HOLE_PITCH = 26.0
US_NOMINAL_R = 140.0
SLOT1_US_X = 165.0
SLOT1_US_Y = 105.0

DIVIDER_LEN = 195.0   # 212 - 17 mm
DIVIDER_H = 310.0


def add_rect(msp, cx, cy, w, h, layer):
    x0, y0 = cx - w / 2.0, cy - h / 2.0
    x1, y1 = cx + w / 2.0, cy + h / 2.0
    msp.add_lwpolyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], close=True, dxfattribs={"layer": layer})


def add_label(msp, x, y, text, height=12.0):
    msp.add_text(text, height=height, dxfattribs={"layer": "ENGRAVE_LABELS"}).set_placement((x, y))


def main() -> None:
    doc = ezdxf.new("R2010")
    doc.layers.add("CUT_OUTER", color=1)
    doc.layers.add("CUT_INNER", color=5)
    doc.layers.add("ENGRAVE_LABELS", color=3)
    msp = doc.modelspace()

    # Panel 1: base_plate (460 mm dia) centered at (250, 250)
    bx, by = 250.0, 250.0
    msp.add_circle((bx, by), OUTER_R, dxfattribs={"layer": "CUT_OUTER"})
    msp.add_circle((bx, by), BEARING_BOSS_ID / 2.0, dxfattribs={"layer": "CUT_INNER"})
    msp.add_circle((bx - GT2_CENTER_DIST, by), NEMA17_PILOT_DIA / 2.0, dxfattribs={"layer": "CUT_INNER"})
    for sx in (-NEMA17_BOLT_SPAN / 2.0, NEMA17_BOLT_SPAN / 2.0):
        for sy in (-NEMA17_BOLT_SPAN / 2.0, NEMA17_BOLT_SPAN / 2.0):
            add_rect(msp, bx - GT2_CENTER_DIST + sx, by + sy, 9.4, 3.4, "CUT_INNER")
    msp.add_circle((bx - OUTER_R + 18.0, by), 6.0, dxfattribs={"layer": "CUT_INNER"})
    add_label(msp, bx - 95, by - 160, "BASE PLATE (8mm Acrylic/MDF)")

    # Panel 2: mid_deck (460 mm dia) centered at (760, 250)
    mx, my = 760.0, 250.0
    msp.add_circle((mx, my), OUTER_R, dxfattribs={"layer": "CUT_OUTER"})
    add_rect(msp, mx + CHUTE_CX, my, CHUTE_RADIAL_LEN, CHUTE_TANGENTIAL_W, "CUT_INNER")
    for i in range(5):
        ang_deg = i * 72.0
        rad = math.radians(ang_deg)
        if i == 0:
            ux, uy = SLOT1_US_X, SLOT1_US_Y
        else:
            ux = US_NOMINAL_R * math.cos(rad)
            uy = US_NOMINAL_R * math.sin(rad)
        tangent_rad = rad + math.pi / 2.0
        for s_sign in (-0.5, 0.5):
            hx = mx + ux + s_sign * US_HOLE_PITCH * math.cos(tangent_rad)
            hy = my + uy + s_sign * US_HOLE_PITCH * math.sin(tangent_rad)
            msp.add_circle((hx, hy), US_HOLE_DIA / 2.0, dxfattribs={"layer": "CUT_INNER"})
        add_label(msp, mx + ux - 18, my + uy + 14, f"S{i+1} {int(ang_deg)}deg", height=8.0)
    add_rect(msp, mx - 195.0, my, 24.0, 38.0, "CUT_INNER")
    add_label(msp, mx - 110, my - 160, "MID DECK (8mm) + 5x HC-SR04")

    # Panel 3: carousel_turntable (424 mm dia) centered at (1250, 250)
    cx, cy = 1250.0, 250.0
    msp.add_circle((cx, cy), DRUM_R, dxfattribs={"layer": "CUT_OUTER"})
    msp.add_circle((cx, cy), 4.0, dxfattribs={"layer": "CUT_INNER"})
    for i in range(5):
        ang_deg = 36.0 + i * 72.0
        rad = math.radians(ang_deg)
        x0, y0 = cx + 19.0 * math.cos(rad), cy + 19.0 * math.sin(rad)
        x1, y1 = cx + DRUM_R * math.cos(rad), cy + DRUM_R * math.sin(rad)
        msp.add_line((x0, y0), (x1, y1), dxfattribs={"layer": "ENGRAVE_LABELS"})
        mid_ang = math.radians(i * 72.0)
        add_label(msp, cx + 110 * math.cos(mid_ang) - 18, cy + 110 * math.sin(mid_ang), f"SLOT {i+1}", height=10.0)
    add_label(msp, cx - 105, cy - 150, "CAROUSEL TURNTABLE (6mm)")

    # Panel 4: trapdoor_flap (146 x 166 mm) at (1580, 250)
    add_rect(msp, 1580.0, 250.0, FLAP_LEN, FLAP_W, "CUT_OUTER")
    add_label(msp, 1515.0, 145.0, "TRAPDOOR FLAP (4mm)")

    # Panels 5-9: 5x divider_fin panels (195 x 310 mm) laid out on row Y = 700
    for i in range(5):
        px = 130.0 + i * 215.0
        py = 700.0
        add_rect(msp, px, py, DIVIDER_LEN, DIVIDER_H, "CUT_OUTER")
        add_label(msp, px - 58.0, py, f"DIVIDER FIN #{i+1}\n(195x310x4mm)", height=10.0)

    # Outer sheet border annotation (1750 x 920 mm nested sheet)
    add_label(msp, 20.0, 885.0, "SMART WASTE SORTING BIN — LASER-CUT FLAT PANELS (UNITS: MM, 4-8mm ACRYLIC / BIRCH PLY)", height=16.0)
    doc.saveas(OUT_DXF)
    print(f"Saved DXF: {OUT_DXF} ({OUT_DXF.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
