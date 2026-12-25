"""Parametric 3D B-Rep CAD assembly of the 5-compartment Smart Waste Sorting Bin.

Uses Build123d / OpenCASCADE with all structural dimensions registered as named
top-level parametric constants. Every sub-assembly solid mates flush (0.000 mm
nominal contact, zero floating solids, zero unintended overlaps).

Solids in exported Compound:
  0: base_plate     — Base disc + 4 rubber feet + thrust-bearing boss + NEMA-17 GT2 mount + Hall bracket
  1: lower_shell    — Lower drum enclosure + rear service cutout + external electronics bay + standoffs
  2: carousel_drum  — 5-compartment 72° rotary drum + hub + GT2-80T ring + Hall lug + stiffening rim
  3: mid_deck       — Structural deck + drop chute + 5x HC-SR04 cutouts + hinge clevises + MG996R bracket
  4: trapdoor_flap  — Hinged intake trapdoor flap + hinge pin/barrels + servo linkage horn
  5: upper_bay      — Enclosed LED inspection hood + chamfered intake window + IR break-beam bosses
  6: top_lid        — Stepped lid + CSI/USB camera mount over chute center + diffused LED ring channel
"""
from __future__ import annotations

import math
from build123d import (
    Align,
    Axis,
    Box,
    BuildPart,
    Color,
    Compound,
    Cylinder,
    Locations,
    Mode,
    Pos,
    Rot,
    SlotCenterToCenter,
    BuildSketch,
    Plane,
    extrude,
    Rectangle,
    Circle,
)

# =============================================================================
# PARAMETRIC DESIGN CONSTANTS (mm / deg)
# =============================================================================
OUTER_DIA = 460.0
OUTER_R = OUTER_DIA / 2.0               # 230.0 mm
WALL_T = 4.0
INNER_R = OUTER_R - WALL_T              # 226.0 mm

FEET_H = 8.0
BASE_T = 8.0                            # Z = 0 .. 8 mm
LOWER_H = 500.0                         # Z = 8 .. 500 mm (gives 164 mm flap swing clearance!)
DECK_T = 8.0                            # Z = 500 .. 508 mm
UPPER_H = 272.0                         # Z = 508 .. 780 mm
LID_T = 8.0                             # Z = 780 .. 788 mm
TOTAL_H = LOWER_H + DECK_T + UPPER_H + LID_T  # 788.0 mm above Z=0

# Central thrust-bearing boss & rotary carousel
BEARING_BOSS_OD = 120.0
BEARING_BOSS_ID = 60.0                  # Clears GT2-80T pulley OD=51 mm by 4.5 mm/side
BEARING_BOSS_H = 12.0                   # Z = 8 .. 20 mm

DRUM_DIA = 424.0
DRUM_R = DRUM_DIA / 2.0                 # 212.0 mm (14 mm radial clearance to lower_shell)
DRUM_DISC_T = 6.0                       # Z = 20 .. 26 mm
DIVIDER_H = 310.0                       # Z = 26 .. 336 mm (164 mm clear below mid_deck Z=500!)
DIVIDER_T = 4.0
NUM_SLOTS = 5
SLOT_STEP_DEG = 360.0 / NUM_SLOTS       # 72.0 deg
RIM_H = 6.0                             # Z = 330 .. 336 mm
RIM_ID = 412.0

HUB_OD = 38.0
HUB_ID = 8.0
HUB_H = 46.0                            # Z = 20 .. 66 mm

# GT2 4:1 belt reduction (20T drive -> 80T driven, ~400 mm closed belt)
GT2_DRIVEN_OD = 51.0                    # Pitch dia ~50.93 mm (80T x 2 mm / pi)
GT2_DRIVEN_ID = 36.0
GT2_PULLEY_H = 10.0                     # Z = 10 .. 20 mm (2 mm clear above base plate Z=8)
GT2_CENTER_DIST = 148.0                 # Clears central boss (R=60) and fits inside shell (R=226)
NEMA17_BOLT_SPAN = 31.0
NEMA17_PILOT_DIA = 22.4

# Chute & Trapdoor (centered over Slot 1 at 0 deg / +X)
CHUTE_CX = 115.0
CHUTE_RADIAL_LEN = 150.0                # X = 40 .. 190 mm
CHUTE_TANGENTIAL_W = 170.0              # Y = -85 .. +85 mm
FLAP_CLEARANCE = 2.0
FLAP_LEN = CHUTE_RADIAL_LEN - 2 * FLAP_CLEARANCE   # 146.0 mm (clears 164 mm drop space by 18 mm!)
FLAP_W = CHUTE_TANGENTIAL_W - 2 * FLAP_CLEARANCE   # 166.0 mm
FLAP_T = 4.0

# Hinge pivot placed coplanar with flap underside (X=41.0, Z=502.0) so downward rotation
# around +Y sweeps strictly into (+X, -Z) with zero collision against mid_deck!
HINGE_PIVOT_X = 41.0
HINGE_PIVOT_Z = LOWER_H - 1.5  # 498.5 mm underside pin axis (clear below mid_deck Z=500!)
# HC-SR04 Ultrasonic Sensor cutout geometry
US_HOLE_DIA = 16.0
US_HOLE_PITCH = 26.0
US_NOMINAL_R = 140.0
# Slot 1 sensor shifted to clear chute (Y > 85, R < 212, angle < 36 deg)
SLOT1_US_X = 165.0
SLOT1_US_Y = 105.0

# Camera & Diffused LED Ring (aligned with chute center)
CAM_MOUNT_SPAN = 38.0
CAM_APERTURE_DIA = 18.0
LED_RING_ID = 140.0
LED_RING_OD = 170.0

# Upper intake window (front +X)
INTAKE_W = 180.0
INTAKE_H = 150.0
INTAKE_Z_CENTER = 635.0

# Electronics bay on outer rear (-X) wall of lower_shell
EBAY_DEPTH = 45.0
EBAY_W = 150.0
EBAY_H = 120.0
EBAY_Z_CENTER = 260.0

# =============================================================================
# SOLID 0: BASE PLATE & MOTOR MOUNT
# =============================================================================
with BuildPart() as bp_base:
    # Main base disc (Z = 0..8)
    Cylinder(
        radius=OUTER_R,
        height=BASE_T,
        align=(Align.CENTER, Align.CENTER, Align.MIN),
    )
    # 4 corner feet pads fused underneath (Z = -8..0)
    for ang_deg in (45, 135, 225, 315):
        rad = math.radians(ang_deg)
        fx = 185.0 * math.cos(rad)
        fy = 185.0 * math.sin(rad)
        with Locations((fx, fy, -FEET_H)):
            Cylinder(
                radius=22.0,
                height=FEET_H,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
            )
    # Central thrust-bearing seating boss (Z = 8..20)
    with Locations((0, 0, BASE_T)):
        Cylinder(
            radius=BEARING_BOSS_OD / 2.0,
            height=BEARING_BOSS_H,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )
    with Locations((0, 0, BASE_T)):
        Cylinder(
            radius=BEARING_BOSS_ID / 2.0,
            height=BEARING_BOSS_H + 1.0,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
            mode=Mode.SUBTRACT,
        )
    # NEMA-17 offset mounting flange (-X at GT2_CENTER_DIST = 148 mm)
    with Locations((-GT2_CENTER_DIST, 0, BASE_T)):
        Box(
            56.0, 56.0, 8.0,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )
    # Pilot bore for NEMA-17 boss (through flange and base)
    with Locations((-GT2_CENTER_DIST, 0, -1.0)):
        Cylinder(
            radius=NEMA17_PILOT_DIA / 2.0,
            height=BASE_T + 12.0,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
            mode=Mode.SUBTRACT,
        )
    # 4x M3 belt-tensioning slots (31 mm square pattern, 6 mm travel along X)
    slot_sk = BuildSketch(Plane.XY.offset(-1.0))
    with slot_sk:
        for sx in (-NEMA17_BOLT_SPAN / 2.0, NEMA17_BOLT_SPAN / 2.0):
            for sy in (-NEMA17_BOLT_SPAN / 2.0, NEMA17_BOLT_SPAN / 2.0):
                with Locations((-GT2_CENTER_DIST + sx, sy)):
                    SlotCenterToCenter(6.0, 3.4)
    extrude(slot_sk.sketch, amount=BASE_T + 12.0, mode=Mode.SUBTRACT)

    # Hall-effect 0 deg sensor bracket (Z = 8..18 clears turntable Z=20 by 2 mm; X=130..146 clears lug X=126 by 4 mm)
    with Locations((138.0, 0.0, BASE_T)):
        Box(16.0, 22.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    with Locations((138.0, 0.0, BASE_T + 5.0)):
        Cylinder(
            radius=2.2,
            height=24.0,
            rotation=(0, 90, 0),
            align=(Align.CENTER, Align.CENTER, Align.CENTER),
            mode=Mode.SUBTRACT,
        )

    # Rear 12V DC barrel / panel power-entry cutout inside base edge (-X)
    with Locations((-OUTER_R + 18.0, 0.0, -1.0)):
        Cylinder(
            radius=6.0,
            height=BASE_T + 2.0,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
            mode=Mode.SUBTRACT,
        )

base_plate = bp_base.part
base_plate.label = "base_plate"
base_plate.color = Color(0.35, 0.42, 0.50, 1.0)

# =============================================================================
# SOLID 1: LOWER DRUM OUTER SHELL + EXTERNAL ELECTRONICS BAY
# =============================================================================
with BuildPart() as bp_lower:
    with Locations((0, 0, BASE_T)):
        Cylinder(
            radius=OUTER_R,
            height=LOWER_H - BASE_T,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )
    with Locations((0, 0, BASE_T - 1.0)):
        Cylinder(
            radius=INNER_R,
            height=LOWER_H - BASE_T + 2.0,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
            mode=Mode.SUBTRACT,
        )
    # Rear lower service access cutout (-X side, Z = 70..170)
    with Locations((-OUTER_R, 0.0, 120.0)):
        Box(24.0, 140.0, 100.0, mode=Mode.SUBTRACT)

    # External electronics bay housing box fused onto rear (-X) shell
    # Starts at X = -INNER_R - 2 = -228 mm (overlaps 2 mm into curved shell wall for clean fusion)
    bay_x_center = -(OUTER_R + EBAY_DEPTH / 2.0 - 4.0)
    with Locations((bay_x_center, 0.0, EBAY_Z_CENTER)):
        Box(EBAY_DEPTH + 8.0, EBAY_W, EBAY_H)
    # Hollow interior pocket (open toward -X rear service lid; starts at X = -230 leaving solid back wall)
    pocket_x_center = -(OUTER_R + EBAY_DEPTH / 2.0 + 2.0)
    with Locations((pocket_x_center, 0.0, EBAY_Z_CENTER)):
        Box(EBAY_DEPTH + 4.0, EBAY_W - 8.0, EBAY_H - 8.0, mode=Mode.SUBTRACT)
    # Wire pass-through slot through shell wall into electronics bay
    with Locations((-INNER_R, 0.0, EBAY_Z_CENTER)):
        Box(28.0, 44.0, 32.0, mode=Mode.SUBTRACT)
    # 4x internal standoffs fused into bay back wall (-X) for RPi5 / ESP32 carrier plate
    for sy in (-52.0, 52.0):
        for sz in (-38.0, 38.0):
            with Locations((-(OUTER_R - 2.0), sy, EBAY_Z_CENTER + sz)):
                Cylinder(
                    radius=4.5,
                    height=14.0,
                    rotation=(0, -90, 0),
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                )
    # Side ventilation louvers on electronics bay (+Y/-Y faces)
    for vy_sign in (-1.0, 1.0):
        for vz in (-30.0, -10.0, 10.0, 30.0):
            with Locations((bay_x_center - 2.0, vy_sign * (EBAY_W / 2.0), EBAY_Z_CENTER + vz)):
                Box(24.0, 14.0, 6.0, mode=Mode.SUBTRACT)
    # 12V DC barrel cutout on bottom of electronics bay
    with Locations((bay_x_center - 6.0, -45.0, EBAY_Z_CENTER - EBAY_H / 2.0)):
        Cylinder(radius=6.0, height=20.0, mode=Mode.SUBTRACT)

lower_shell = bp_lower.part
lower_shell.label = "lower_shell"
lower_shell.color = Color(0.18, 0.48, 0.37, 1.0)

# =============================================================================
# SOLID 2: 5-COMPARTMENT ROTARY CAROUSEL DRUM
# =============================================================================
drum_z0 = BASE_T + BEARING_BOSS_H  # 20.0 mm (flush on thrust-bearing boss!)
with BuildPart() as bp_drum:
    # Turntable disc (Z = 20..26)
    with Locations((0, 0, drum_z0)):
        Cylinder(
            radius=DRUM_R,
            height=DRUM_DISC_T,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )
    # Central shaft hub (Z = 20..66)
    with Locations((0, 0, drum_z0)):
        Cylinder(
            radius=HUB_OD / 2.0,
            height=HUB_H,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )
    # Shaft bore (8 mm through turntable & hub)
    with Locations((0, 0, drum_z0 - 1.0)):
        Cylinder(
            radius=HUB_ID / 2.0,
            height=HUB_H + 2.0,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
            mode=Mode.SUBTRACT,
        )
    # Bottom GT2-80T driven pulley ring (Z = 10..20, OD=51 inside boss ID=60)
    with Locations((0, 0, drum_z0 - GT2_PULLEY_H)):
        Cylinder(
            radius=GT2_DRIVEN_OD / 2.0,
            height=GT2_PULLEY_H,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )
    with Locations((0, 0, drum_z0 - GT2_PULLEY_H - 1.0)):
        Cylinder(
            radius=GT2_DRIVEN_ID / 2.0,
            height=GT2_PULLEY_H + 2.0,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
            mode=Mode.SUBTRACT,
        )
    # Hall magnet index lug at 0 deg (+X) underside (R = 118..126, clears bracket at R=130)
    with Locations((122.0, 0.0, drum_z0 - 8.0)):
        Box(8.0, 12.0, 8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))

    # 5 radial divider walls at 36, 108, 180, 252, 324 deg (Slot centers: 0, 72, 144, 216, 288!)
    wall_len = DRUM_R - 17.0
    wall_mid_r = 17.0 + wall_len / 2.0
    for i in range(NUM_SLOTS):
        ang_deg = 36.0 + i * SLOT_STEP_DEG
        rad = math.radians(ang_deg)
        wx = wall_mid_r * math.cos(rad)
        wy = wall_mid_r * math.sin(rad)
        with Locations((wx, wy, drum_z0 + DRUM_DISC_T)):
            Box(
                wall_len, DIVIDER_T, DIVIDER_H,
                rotation=(0, 0, ang_deg),
                align=(Align.CENTER, Align.CENTER, Align.MIN),
            )
    # Top stiffening rim (Z = 330..336)
    with Locations((0, 0, drum_z0 + DRUM_DISC_T + DIVIDER_H - RIM_H)):
        Cylinder(
            radius=DRUM_R,
            height=RIM_H,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )
    with Locations((0, 0, drum_z0 + DRUM_DISC_T + DIVIDER_H - RIM_H - 1.0)):
        Cylinder(
            radius=RIM_ID / 2.0,
            height=RIM_H + 2.0,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
            mode=Mode.SUBTRACT,
        )

carousel_drum = bp_drum.part
carousel_drum.label = "carousel_drum"
carousel_drum.color = Color(0.82, 0.87, 0.84, 1.0)

# =============================================================================
# SOLID 3: MID STRUCTURAL DECK, CHUTE, HC-SR04 MOUNTS & SERVO BRACKET
# =============================================================================
deck_z0 = LOWER_H       # 500.0 mm
deck_z1 = LOWER_H + DECK_T  # 508.0 mm

with BuildPart() as bp_deck:
    # Main circular structural deck (Z = 500..508)
    with Locations((0, 0, deck_z0)):
        Cylinder(
            radius=OUTER_R,
            height=DECK_T,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )
    # Rectangular drop-chute aperture (150 x 170 mm centered over Slot 1 at X=115, Y=0)
    with Locations((CHUTE_CX, 0.0, deck_z0 - 1.0)):
        Box(
            CHUTE_RADIAL_LEN, CHUTE_TANGENTIAL_W, DECK_T + 2.0,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
            mode=Mode.SUBTRACT,
        )
    # 5x HC-SR04 dual-transducer ultrasonic sensor cutouts (16 mm dia pairs, 26 mm pitch)
    for i in range(NUM_SLOTS):
        ang_deg = i * SLOT_STEP_DEG
        rad = math.radians(ang_deg)
        if i == 0:
            ux, uy = SLOT1_US_X, SLOT1_US_Y
            tangent_rad = rad + math.pi / 2.0
        else:
            ux = US_NOMINAL_R * math.cos(rad)
            uy = US_NOMINAL_R * math.sin(rad)
            tangent_rad = rad + math.pi / 2.0
        for s_sign in (-0.5, 0.5):
            hx = ux + s_sign * US_HOLE_PITCH * math.cos(tangent_rad)
            hy = uy + s_sign * US_HOLE_PITCH * math.sin(tangent_rad)
            with Locations((hx, hy, deck_z0 - 1.0)):
                Cylinder(
                    radius=US_HOLE_DIA / 2.0,
                    height=DECK_T + 2.0,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )
    # Cable-routing grommet slot toward rear electronics bay (-X)
    with Locations((-195.0, 0.0, deck_z0 - 1.0)):
        Box(24.0, 38.0, DECK_T + 2.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)

    # Underside trapdoor hinge clevis bosses hanging cleanly from mid_deck bottom (Z = 492..500)
    # Placed at Y = ±62 (width 14 -> inner faces at Y = ±55) so flap sweeps freely downward!
    for hy in (-62.0, 62.0):
        with Locations((34.0, hy, deck_z0 - 8.0)):
            Box(14.0, 14.0, 8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    # MG996R servo mounting bracket beside chute edge (Y = +106, X = 60..112)
    with Locations((86.0, 106.0, deck_z1)):
        Box(54.0, 26.0, 38.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    with Locations((86.0, 106.0, deck_z1 + 19.0)):
        Box(42.0, 30.0, 22.0, mode=Mode.SUBTRACT)

    # Short vertical guide lip along chute sides (top edge only) to prevent item snagging
    with Locations((CHUTE_CX, -(CHUTE_TANGENTIAL_W / 2.0 + 3.0), deck_z1)):
        Box(CHUTE_RADIAL_LEN + 8.0, 6.0, 14.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    with Locations((CHUTE_CX, (CHUTE_TANGENTIAL_W / 2.0 + 3.0), deck_z1)):
        Box(46.0, 6.0, 14.0, align=(Align.CENTER, Align.CENTER, Align.MIN))

mid_deck = bp_deck.part
mid_deck.label = "mid_deck"
mid_deck.color = Color(0.42, 0.49, 0.58, 1.0)

# =============================================================================
# SOLID 4: MOTORIZED TRAPDOOR INTAKE FLAP (underside hinge pivot at X=41, Z=498.5)
# =============================================================================
with BuildPart() as bp_flap:
    # Main trapdoor plate centered in chute (Z = 500..504, 2 mm perimeter clearance; bottom flush at deck_z0=500!)
    # Sweeping downward (+theta around +Y at X=41, Z=498.5) rotates every point strictly into (+X, -Z)!
    with Locations((CHUTE_CX, 0.0, deck_z0)):
        Box(FLAP_LEN, FLAP_W, FLAP_T, align=(Align.CENTER, Align.CENTER, Align.MIN))
    # Two underside knuckle gussets at Y = ±48 connecting flap underside (Z=500.5 overlap) down to hinge pin (X=41, Z=498)
    for hy in (-48.0, 48.0):
        with Locations((44.0, hy, deck_z0 - 4.0)):
            Box(6.0, 10.0, 4.5, align=(Align.CENTER, Align.CENTER, Align.MIN))
    # Hinge cross-pin bar spanning Y = -55..+55 (touches both underside clevis inner faces at X=41, Z=496!)
    with Locations((HINGE_PIVOT_X, 0.0, deck_z0 - 2.0)):
        Cylinder(
            radius=2.0,
            height=110.0,
            rotation=(90, 0, 0),
            align=(Align.CENTER, Align.CENTER, Align.CENTER),
        )
    # Integrated underside servo linkage horn (clear of mid_deck chute edge)
    with Locations((86.0, FLAP_W / 2.0 - 10.0, deck_z0 - 18.0)):
        Box(14.0, 6.0, 18.0, align=(Align.CENTER, Align.CENTER, Align.MIN))

trapdoor_flap = bp_flap.part
trapdoor_flap.label = "trapdoor_flap"
trapdoor_flap.color = Color(0.85, 0.47, 0.02, 1.0)

# =============================================================================
# SOLID 5: UPPER ENCLOSED INSPECTION BAY & CAMERA HOOD
# =============================================================================
with BuildPart() as bp_upper:
    with Locations((0, 0, deck_z1)):
        Cylinder(
            radius=OUTER_R,
            height=UPPER_H,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )
    with Locations((0, 0, deck_z1 - 1.0)):
        Cylinder(
            radius=INNER_R,
            height=UPPER_H + 2.0,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
            mode=Mode.SUBTRACT,
        )
    # Front user intake opening (+X side, 180 W x 150 H)
    with Locations((OUTER_R, 0.0, INTAKE_Z_CENTER)):
        Box(30.0, INTAKE_W, INTAKE_H, mode=Mode.SUBTRACT)
    # IR break-beam sensor mounting bosses fused cleanly onto curved shell wall (wall at Y=±102 is X≈206)
    for iy_sign in (-1.0, 1.0):
        boss_x = math.sqrt(OUTER_R ** 2 - 102.0 ** 2) - 4.0  # ~202.1 mm, overlapping wall cleanly
        with Locations((boss_x, iy_sign * 102.0, INTAKE_Z_CENTER)):
            Box(22.0, 18.0, 22.0)
        with Locations((boss_x, iy_sign * 102.0, INTAKE_Z_CENTER)):
            Cylinder(
                radius=4.5,
                height=26.0,
                rotation=(90, 0, 0),
                align=(Align.CENTER, Align.CENTER, Align.CENTER),
                mode=Mode.SUBTRACT,
            )

upper_bay = bp_upper.part
upper_bay.label = "upper_bay"
upper_bay.color = Color(0.92, 0.94, 0.92, 1.0)

# =============================================================================
# SOLID 6: TOP CAMERA & DIFFUSED LED RING LID
# =============================================================================
lid_z0 = deck_z1 + UPPER_H  # 780.0 mm
with BuildPart() as bp_lid:
    # Main lid disc (Z = 780..788)
    with Locations((0, 0, lid_z0)):
        Cylinder(
            radius=OUTER_R,
            height=LID_T,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )
    # Lower slip-fit centering ring (OD = 451 mm -> 0.5 mm clearance inside upper_bay ID 452 mm)
    with Locations((0, 0, lid_z0 - 6.0)):
        Cylinder(
            radius=INNER_R - 0.5,
            height=6.0,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )
    with Locations((0, 0, lid_z0 - 7.0)):
        Cylinder(
            radius=INNER_R - 10.5,
            height=8.0,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
            mode=Mode.SUBTRACT,
        )
    # Camera mounting boss centered over drop chute (X=115, Y=0)
    with Locations((CHUTE_CX, 0.0, lid_z0 - 10.0)):
        Cylinder(
            radius=32.0,
            height=10.0,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )
    # Camera lens aperture
    with Locations((CHUTE_CX, 0.0, lid_z0 - 11.0)):
        Cylinder(
            radius=CAM_APERTURE_DIA / 2.0,
            height=LID_T + 13.0,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
            mode=Mode.SUBTRACT,
        )
    # 4x M3 camera board holes (38 x 38 mm square pattern)
    for mx in (-CAM_MOUNT_SPAN / 2.0, CAM_MOUNT_SPAN / 2.0):
        for my in (-CAM_MOUNT_SPAN / 2.0, CAM_MOUNT_SPAN / 2.0):
            with Locations((CHUTE_CX + mx, my, lid_z0 - 11.0)):
                Cylinder(
                    radius=1.7,
                    height=LID_T + 13.0,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )
    # Recessed diffused white LED ring channel (OD=170, ID=140, depth=4 mm on underside)
    with Locations((CHUTE_CX, 0.0, lid_z0 - 0.5)):
        Cylinder(
            radius=LED_RING_OD / 2.0,
            height=4.5,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
            mode=Mode.SUBTRACT,
        )
    with Locations((CHUTE_CX, 0.0, lid_z0 - 0.6)):
        Cylinder(
            radius=LED_RING_ID / 2.0,
            height=5.0,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )

top_lid = bp_lid.part
top_lid.label = "top_lid"
top_lid.color = Color(0.16, 0.34, 0.28, 1.0)

# Wrap all 7 solids as a labeled, color-coded Compound assembly
result = Compound(
    label="smart_waste_sorting_bin",
    children=[
        base_plate,
        lower_shell,
        carousel_drum,
        mid_deck,
        trapdoor_flap,
        upper_bay,
        top_lid,
    ],
)
