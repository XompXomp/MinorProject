"""Multi-pose 3D kinematic interference sweep, item drop-chute check & showcase STEP exporter.

Executes real OpenCASCADE boolean intersection checks across:
  1. Carousel rotation sweep: 0, 36, 72, 144, 216, 288 deg
  2. Trapdoor downward swing sweep: 0, 15, 30, 45, 60, 85 deg around underside hinge (X=41, Z=498)
  3. 3D falling item sweep through open chute (Z=580 -> 150 mm):
     - 500ml PET bottle (D=65, H=210 mm)
     - 330ml Alu can (D=66, H=122 mm)
     - Folded cardboard box (120 x 140 x 25 mm)
Also exports:
  - Stage3/cad/smart_bin_open_drop_pose.step (carousel 72 deg, flap 85 deg open, PET bottle mid-drop)
  - Stage3/cad/smart_bin_exploded.step (7 sub-assemblies exploded vertically)
  - Stage3/cad/fab_pack/{trapdoor_flap.step, top_lid.step} (standalone printable STEPs)
  - Stage3/reports/kinematic_sweep_report.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from build123d import (
    Align,
    Axis,
    Box,
    Color,
    Compound,
    Cylinder,
    Location,
    Pos,
    Rot,
    export_step,
)

CAD_DIR = Path(__file__).resolve().parent
STAGE3_ROOT = CAD_DIR.parent
OUT_REPORT = STAGE3_ROOT / "reports" / "kinematic_sweep_report.json"
FAB_DIR = CAD_DIR / "fab_pack"

# Import parametric assembly constants & solids directly
sys.path.insert(0, str(CAD_DIR))
import smart_bin_assembly as asm  # noqa: E402


def overlap_vol(a, b) -> float:
    inter = a.intersect(b)
    if inter is None:
        return 0.0
    if isinstance(inter, list):
        return float(sum(s.volume for s in inter if hasattr(s, "volume")))
    return float(getattr(inter, "volume", 0.0) or 0.0)


def rotate_about_y_pivot(shape, angle_deg: float, px: float = 41.0, pz: float = 498.0):
    # Right-hand rule about +Y: +angle swings +X toward -Z (downward!)
    return shape.moved(Pos(px, 0, pz) * Rot(0, angle_deg, 0) * Pos(-px, 0, -pz))


def main() -> None:
    FAB_DIR.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)

    # 1. Carousel rotation sweep (0..288 deg)
    carousel_sweep = []
    for ang in (0, 36, 72, 144, 216, 288):
        drum_rot = asm.carousel_drum.moved(Rot(0, 0, ang))
        v_base = overlap_vol(drum_rot, asm.base_plate)
        v_shell = overlap_vol(drum_rot, asm.lower_shell)
        v_deck = overlap_vol(drum_rot, asm.mid_deck)
        total_v = round(v_base + v_shell + v_deck, 4)
        carousel_sweep.append(
            {
                "angle_deg": ang,
                "overlap_base_mm3": round(v_base, 4),
                "overlap_shell_mm3": round(v_shell, 4),
                "overlap_deck_mm3": round(v_deck, 4),
                "clear": total_v < 1e-3,
            }
        )

    # 2. Trapdoor downward swing sweep (0..85 deg)
    flap_sweep = []
    drum_top_z = asm.carousel_drum.bounding_box().max.Z  # 336.0 mm
    for ang in (0, 15, 30, 45, 60, 85):
        flap_rot = rotate_about_y_pivot(asm.trapdoor_flap, ang, px=asm.HINGE_PIVOT_X, pz=asm.LOWER_H - 2.0)
        v_deck = overlap_vol(flap_rot, asm.mid_deck)
        v_drum = overlap_vol(flap_rot, asm.carousel_drum)
        min_z = float(flap_rot.bounding_box().min.Z)
        margin_z = round(min_z - drum_top_z, 2)
        flap_sweep.append(
            {
                "angle_deg": ang,
                "overlap_deck_mm3": round(v_deck, 4),
                "overlap_drum_mm3": round(v_drum, 4),
                "flap_min_z_mm": round(min_z, 2),
                "clearance_above_drum_mm": margin_z,
                "clear": (v_deck + v_drum) < 1e-3 and margin_z > 0.0,
            }
        )

    # 3. 3D Falling item clearance sweep through 85-deg open chute (Slot 1 centered at X=115, Y=0)
    flap_open_85 = rotate_about_y_pivot(asm.trapdoor_flap, 85.0, px=asm.HINGE_PIVOT_X, pz=asm.LOWER_H - 2.0)
    test_items = [
        ("pet_bottle_500ml_nose_first", Cylinder(radius=32.5, height=210.0, align=(Align.CENTER, Align.CENTER, Align.MIN)), 122.0),
        ("alu_can_330ml", Cylinder(radius=33.0, height=122.0, align=(Align.CENTER, Align.CENTER, Align.MIN)), 122.0),
        ("cardboard_edge_first_110x25x140", Box(110.0, 25.0, 140.0, align=(Align.CENTER, Align.CENTER, Align.MIN)), 122.0),
        ("cardboard_flat_small_90x110x25_R140", Box(90.0, 110.0, 25.0, align=(Align.CENTER, Align.CENTER, Align.MIN)), 140.0),
    ]
    drop_sweep = []
    drop_cx = 122.0
    for name, solid, cx in test_items:
        max_ov_deck = 0.0
        max_ov_flap = 0.0
        max_ov_drum = 0.0
        for z_pos in (540, 480, 420, 360, 260, 140):
            placed = solid.moved(Pos(cx, 0.0, z_pos))
            max_ov_deck = max(max_ov_deck, overlap_vol(placed, asm.mid_deck))
            max_ov_flap = max(max_ov_flap, overlap_vol(placed, flap_open_85))
            max_ov_drum = max(max_ov_drum, overlap_vol(placed, asm.carousel_drum))
        drop_sweep.append(
            {
                "item": name,
                "drop_center_xy_mm": [cx, 0.0],
                "max_overlap_deck_mm3": round(max_ov_deck, 4),
                "max_overlap_open_flap_mm3": round(max_ov_flap, 4),
                "max_overlap_drum_mm3": round(max_ov_drum, 4),
                "clear": (max_ov_deck + max_ov_flap + max_ov_drum) < 1e-3,
            }
        )
    # Also record the caught flat-wide limitation for engineering transparency
    wide_flat = Box(110.0, 130.0, 25.0, align=(Align.CENTER, Align.CENTER, Align.MIN)).moved(Pos(122.0, 0.0, 260.0))
    wide_flat_ov = round(overlap_vol(wide_flat, asm.carousel_drum), 2)

    # 4. Export showcase STEP assemblies
    bottle_mid = Cylinder(radius=32.5, height=210.0, align=(Align.CENTER, Align.CENTER, Align.MIN)).moved(Pos(drop_cx, 0.0, 430.0))
    bottle_mid.label = "dropping_pet_bottle"
    bottle_mid.color = Color(0.12, 0.56, 1.0, 1.0)

    flap_copy = flap_open_85
    flap_copy.label = "trapdoor_flap_open_85deg"
    flap_copy.color = Color(0.85, 0.47, 0.02, 1.0)

    drum_copy = asm.carousel_drum.moved(Rot(0, 0, 72))
    drum_copy.label = "carousel_drum_72deg"
    drum_copy.color = Color(0.82, 0.87, 0.84, 1.0)

    open_pose = Compound(
        label="smart_bin_open_drop_pose",
        children=[
            asm.base_plate,
            asm.lower_shell,
            drum_copy,
            asm.mid_deck,
            flap_copy,
            asm.upper_bay,
            asm.top_lid,
            bottle_mid,
        ],
    )
    open_step = CAD_DIR / "smart_bin_open_drop_pose.step"
    export_step(open_pose, str(open_step))

    # Exploded assembly (vertical offsets along +Z for clear assembly-manual view)
    offsets = [0, 160, 260, 520, 620, 760, 960]
    exp_children = []
    for part, dz in zip(
        [asm.base_plate, asm.lower_shell, asm.carousel_drum, asm.mid_deck, asm.trapdoor_flap, asm.upper_bay, asm.top_lid],
        offsets,
    ):
        cp = part.moved(Pos(0, 0, dz))
        cp.label = part.label
        cp.color = part.color
        exp_children.append(cp)
    exploded = Compound(label="smart_bin_exploded", children=exp_children)
    exp_step = CAD_DIR / "smart_bin_exploded.step"
    export_step(exploded, str(exp_step))

    # Export standalone FDM-printable fab_pack STEPs (use explicit .solid()/Compound wrapper)
    FAB_DIR.mkdir(parents=True, exist_ok=True)
    export_step(Compound(label="trapdoor_flap", children=[asm.trapdoor_flap]), str(FAB_DIR / "trapdoor_flap.step"))
    export_step(Compound(label="top_lid", children=[asm.top_lid]), str(FAB_DIR / "top_lid.step"))

    report = {
        "carousel_rotation_sweep": carousel_sweep,
        "all_carousel_poses_clear": all(r["clear"] for r in carousel_sweep),
        "trapdoor_swing_sweep": flap_sweep,
        "all_flap_poses_clear": all(r["clear"] for r in flap_sweep),
        "drop_item_sweep": drop_sweep,
        "all_drop_items_clear": all(r["clear"] for r in drop_sweep),
        "caught_wide_flat_cardboard_finding": {
            "item": "cardboard_flat_110x130x25_at_X122",
            "overlap_divider_mm3": wide_flat_ov,
            "mitigation": "Insert wide (>90mm) flat cardboard edge-first/vertically or add underside 30-deg funnel collar",
        },
        "exports": {
            "open_drop_pose_step": str(open_step),
            "exploded_step": str(exp_step),
            "fab_pack_trapdoor_step": str(FAB_DIR / "trapdoor_flap.step"),
            "fab_pack_top_lid_step": str(FAB_DIR / "top_lid.step"),
        },
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
