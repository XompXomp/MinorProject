"""Build the 15-slide Minor Project Presentation (.pptx) for Smart Waste Sorting Bin."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
POC_REPORT = ROOT / "poc" / "outputs" / "feasibility_report.json"
OUT_PPTX = ROOT / "Smart_Waste_Sorting_Bin_Presentation.pptx"

# Eco-tech Palette
NAVY = RGBColor(0x16, 0x36, 0x2E)       # #16362E
EMERALD = RGBColor(0x24, 0x6B, 0x51)    # #246B51
LIME = RGBColor(0xDD, 0xED, 0x9A)       # #DDED9A
CREAM = RGBColor(0xF6, 0xF6, 0xEF)      # #F6F6EF
MINT = RGBColor(0xE8, 0xF1, 0xE5)       # #E8F1E5
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SLATE = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x52, 0x60, 0x6D)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
AMBER = RGBColor(0xB4, 0x53, 0x09)
AMBER_BG = RGBColor(0xFE, 0xF3, 0xC7)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)
BLUE_BG = RGBColor(0xEF, 0xF6, 0xFF)
RED_ACC = RGBColor(0xB9, 0x1C, 0x1C)
RED_BG = RGBColor(0xFE, 0xE2, 0xE2)

FONT = "Calibri"


def set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x, y, w, h, fc=WHITE, ec=None, lw=1.0, rounded=True):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shp.adjustments[0] = 0.04
    shp.fill.solid()
    shp.fill.fore_color.rgb = fc
    if ec is not None:
        shp.line.color.rgb = ec
        shp.line.width = Pt(lw)
    else:
        shp.line.fill.background()
    return shp


def add_text_box(slide, x, y, w, h, text="", size=14, bold=False, italic=False,
                 color=SLATE, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        r = p.add_run()
        r.text = text
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
    return tb


def add_bullets(tf, items: list[tuple[str, str]], size=13.5, space_after=7,
                lead_color=NAVY, body_color=SLATE):
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(space_after)
        p.line_spacing = 1.15
        if lead:
            r1 = p.add_run()
            r1.text = lead
            r1.font.name = FONT
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = lead_color
        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT
        r2.font.size = Pt(size)
        r2.font.color.rgb = body_color


def add_card(slide, x, y, w, h, title: str, items: list[tuple[str, str]],
             fc=WHITE, ec=BORDER, title_color=NAVY, accent_bar=EMERALD,
             title_size=15, body_size=12.5, space_after=6):
    add_rect(slide, x, y, w, h, fc=fc, ec=ec, lw=1.2, rounded=True)
    if accent_bar:
        add_rect(slide, x + 0.02, y + 0.02, w - 0.04, 0.07, fc=accent_bar, ec=None, rounded=False)
    add_text_box(slide, x + 0.16, y + 0.14, w - 0.32, 0.42, title,
                 size=title_size, bold=True, color=title_color)
    tb = add_text_box(slide, x + 0.16, y + 0.56, w - 0.32, h - 0.68)
    add_bullets(tb.text_frame, items, size=body_size, space_after=space_after)


def add_header_footer(slide, slide_num: int, total: int, section_tag: str, title: str, subtitle: str = ""):
    set_bg(slide, CREAM)
    # Top slim accent bar
    add_rect(slide, 0, 0, 13.333, 0.10, fc=NAVY, ec=None, rounded=False)
    # Eyebrow tag
    add_text_box(slide, 0.55, 0.20, 4.5, 0.28, section_tag.upper(),
                 size=10, bold=True, color=EMERALD)
    # Title
    add_text_box(slide, 0.55, 0.44, 11.8, 0.55, title,
                 size=24, bold=True, color=NAVY)
    if subtitle:
        add_text_box(slide, 0.55, 0.98, 12.1, 0.34, subtitle,
                     size=12.5, italic=True, color=MUTED)
    # Divider line
    line_y = 1.34 if subtitle else 1.08
    add_rect(slide, 0.55, line_y, 12.23, 0.025, fc=BORDER, ec=None, rounded=False)

    # Footer
    add_rect(slide, 0.55, 7.08, 12.23, 0.015, fc=BORDER, ec=None, rounded=False)
    add_text_box(slide, 0.55, 7.12, 9.5, 0.30,
                 "Vision-Guided Automated Smart Waste Sorting Bin  |  B.Tech. CSE Minor Project  |  Amity University Dubai",
                 size=9.5, color=MUTED)
    add_text_box(slide, 11.3, 7.12, 1.48, 0.30, f"{slide_num} / {total}",
                 size=10, bold=True, color=NAVY, align=PP_ALIGN.RIGHT)


def add_picture_fit(slide, img_path: Path, x, y, max_w, max_h):
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w_in = iw * ratio
    h_in = ih * ratio
    px = x + (max_w - w_in) / 2.0
    py = y + (max_h - h_in) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(px), Inches(py), width=Inches(w_in), height=Inches(h_in))


def add_notes(slide, text: str) -> None:
    notes_slide = slide.notes_slide
    notes_slide.notes_text_frame.text = text


def add_styled_pptx_table(slide, x, y, w, h, headers, rows, col_widths, font_size=10.5):
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shape.table
    for j, cw in enumerate(col_widths):
        tbl.columns[j].width = Inches(cw)

    # Header
    for j, htxt in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = htxt
        r.font.name = FONT
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for i, rvals in enumerate(rows):
        bg = WHITE if i % 2 == 0 else RGBColor(0xEE, 0xF3, 0xEE)
        for j, val in enumerate(rvals):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(font_size - 0.5)
            r.font.bold = (j == 0)
            r.font.color.rgb = NAVY if j == 0 else SLATE
    return tbl_shape


def build_presentation() -> None:
    with open(POC_REPORT, "r", encoding="utf-8") as f:
        poc_data = json.load(f)
    lat = poc_data["summary_latencies_ms"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]
    TOTAL = 15

    # =========================================================================
    # SLIDE 1: TITLE SLIDE
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    set_bg(s1, NAVY)
    add_rect(s1, 0, 0, 0.35, 7.5, fc=EMERALD, ec=None, rounded=False)
    add_rect(s1, 0.35, 0, 0.08, 7.5, fc=LIME, ec=None, rounded=False)

    add_rect(s1, 0.95, 0.72, 4.3, 0.42, fc=EMERALD, ec=LIME, lw=1.0, rounded=True)
    add_text_box(s1, 1.05, 0.76, 4.1, 0.34, "B.TECH. CSE  •  MINOR PROJECT SYNOPSIS",
                 size=11.5, bold=True, color=LIME, align=PP_ALIGN.CENTER)

    add_text_box(
        s1, 0.95, 1.48, 11.4, 1.65,
        "Vision-Guided Automated\nSmart Waste Sorting Bin",
        size=42, bold=True, color=WHITE
    )
    add_text_box(
        s1, 0.95, 3.25, 11.2, 0.85,
        "Design and Architecture of a Camera-Equipped 5-Compartment Motorized Segregation System\n"
        "Aligned with CSE Project Studio — Project #6 (Smart Waste Sorting)",
        size=18, color=LIME
    )

    add_rect(s1, 0.95, 4.45, 11.4, 0.025, fc=EMERALD, ec=None, rounded=False)

    add_card(
        s1, 0.95, 4.75, 5.55, 1.95,
        "Project Team",
        [
            ("• Meghraj Sharma ", "(ID: AUD21011)"),
            ("• Md Jawad Ahmed ", "(ID: AUD21267)"),
            ("• Programme: ", "B.Tech. Computer Science & Engineering"),
        ],
        fc=RGBColor(0x1E, 0x45, 0x3B), ec=EMERALD, title_color=LIME, accent_bar=None,
        title_size=14, body_size=13, space_after=6
    )
    # Fix text colors inside dark title cards
    for shp in s1.shapes:
        if shp.has_text_frame:
            for p in shp.text_frame.paragraphs:
                for r in p.runs:
                    if r.font.color.rgb == NAVY:
                        r.font.color.rgb = LIME
                    elif r.font.color.rgb == SLATE:
                        r.font.color.rgb = WHITE

    add_card(
        s1, 6.80, 4.75, 5.55, 1.95,
        "Supervision & Institution",
        [
            ("• Supervisor: ", "Dr. Maher Alrahhal"),
            ("• Institution: ", "Amity University Dubai (SEAID)"),
            ("• Date: ", "December 2026  (Build: Major Project Next Sem.)"),
        ],
        fc=RGBColor(0x1E, 0x45, 0x3B), ec=EMERALD, title_color=LIME, accent_bar=None,
        title_size=14, body_size=13, space_after=6
    )
    for shp in s1.shapes:
        if shp.has_text_frame:
            for p in shp.text_frame.paragraphs:
                for r in p.runs:
                    if r.font.color.rgb == NAVY:
                        r.font.color.rgb = LIME
                    elif r.font.color.rgb == SLATE:
                        r.font.color.rgb = WHITE

    add_notes(s1, "Welcome Dr. Maher and evaluation panel. Today Meghraj Sharma and Md Jawad Ahmed present our Minor Project synopsis for a physical, camera-equipped 5-compartment smart waste sorting dustbin. Everything in this Minor Project covers background, verified 2024-2026 Q1 research, physical & AI architecture, and a software-only sanity check—with camera procurement and hardware fabrication beginning next semester in the Major Project.")

    # =========================================================================
    # SLIDE 2: BACKGROUND & MOTIVATION
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    add_header_footer(s2, 2, TOTAL, "Chapter 1  •  Introduction",
                      "Background & Motivation: Why Automated Physical Sorting?",
                      "Eliminating point-of-disposal contamination through edge vision + mechatronic actuation")

    add_card(
        s2, 0.55, 1.55, 5.95, 5.25,
        "The Point-of-Disposal Contamination Crisis",
        [
            ("• Downstream Recycling Loss: ", "Mixing food residue or non-recyclables into clean plastic/paper batches causes entire loads to be rejected to landfill."),
            ("• Human Hesitation Fails: ", "In campuses and public indoor spaces, ambiguous packaging causes users to guess or drop items into the nearest bin."),
            ("• Sensor-Only Bins Fall Short: ", "Inductive/capacitive sensors detect metal or moisture but cannot separate clear PET plastic from glass or clean paper from trash."),
            ("• Passive Apps Aren't Enough: ", "Telling a user which bin to pick still relies on compliance; physical automated sorting removes human error."),
        ],
        title_size=16, body_size=13.5, space_after=10
    )

    add_card(
        s2, 6.80, 1.55, 5.98, 5.25,
        "Engineering Motivation & Opportunity",
        [
            ("• Edge Vision Maturity: ", "Compact detectors (YOLOv8/11) and lightweight CNNs now run in tens of milliseconds on Raspberry Pi 5 / Jetson edge boards."),
            ("• Industry-Grade AI Platform Experience: ", "Applying real-world production vision practices—discriminative gating, Qdrant vector search, and latency budgeting—to physical hardware."),
            ("• Adaptability Without Retraining: ", "Vector similarity matching lets campus operators register new bottles or cups instantly without retraining neural weights."),
            ("• Decoupled Local Policy: ", "Separating visual recognition from disposal mapping allows instant updates to UAE / campus recycling guidelines."),
        ],
        fc=MINT, ec=EMERALD, accent_bar=NAVY,
        title_size=16, body_size=13.5, space_after=10
    )

    add_notes(s2, "Highlight why physical source-level sorting matters more than passive classification apps. Mention our motivation from workplace AI vision platforms: real deployments need low latency, uncertainty gating, and updatable rules rather than a brittle classifier.")

    # =========================================================================
    # SLIDE 3: PROBLEM STATEMENT
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    add_header_footer(s3, 3, TOTAL, "Chapter 1  •  Problem Definition",
                      "Problem Statement: Limitations of Existing Smart Bins",
                      "Three core engineering gaps that motivate our physical confidence-gated design")

    cards_s3 = [
        ("1. No Contamination Safety Gate",
         [
             ("• Blind Argmax Actuation: ", "Typical smart bins force every item into a recyclable slot even at low confidence."),
             ("• High Batch Contamination: ", "A single misrouted wet/soiled item ruins clean plastic or paper compartments."),
             ("• Our Fix: ", "Strict confidence + margin gate with dedicated Slot-5 fallback."),
         ], AMBER_BG, AMBER),
        ("2. Lab-to-Bin Domain Shift",
         [
             ("• Clean vs. Real Lighting: ", "Models trained on TrashNet drop sharply under shadows, glare, and crushed items."),
             ("• Multi-Item Clutter: ", "Overlapping objects confuse whole-image classifiers."),
             ("• Our Fix: ", "Enclosed LED-lit camera bay + YOLO foreground crop & clutter check."),
         ], WHITE, EMERALD),
        ("3. Rigid Retraining & Rules",
         [
             ("• Fixed Closed-Set Labels: ", "Adding new packaging requires full dataset labeling and retraining."),
             ("• Coupled Destinations: ", "Hardcoding bin slots inside model heads breaks portability."),
             ("• Our Fix: ", "Qdrant prototype index + decoupled JSON local disposal table."),
         ], WHITE, NAVY),
    ]
    for idx, (ctitle, citems, cfc, cec) in enumerate(cards_s3):
        cx = 0.55 + idx * 4.18
        add_card(s3, cx, 1.62, 3.88, 4.15, ctitle, citems, fc=cfc, ec=cec, accent_bar=cec,
                 title_size=15, body_size=12.8, space_after=9)

    add_rect(s3, 0.55, 6.02, 12.23, 0.85, fc=NAVY, ec=EMERALD, lw=1.5, rounded=True)
    add_text_box(
        s3, 0.78, 6.12, 11.75, 0.65,
        "Core Engineering Goal:  Build a physical 5-compartment motorized dustbin that only opens a recyclable compartment "
        "when visual certainty is high—and safely abstains into Slot 5 whenever clutter or ambiguity is detected.",
        size=13.5, bold=True, color=LIME, valign=MSO_ANCHOR.MIDDLE
    )

    add_notes(s3, "Walk through the three core failures of existing prototypes: blind argmax routing, domain shift in uncontrolled lighting/clutter, and rigid closed-set retraining. Emphasize how our physical enclosed bay and Slot-5 gate directly solve them.")

    # =========================================================================
    # SLIDE 4: PROPOSED PHYSICAL SMART BIN & 5 COMPARTMENTS
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    add_header_footer(s4, 4, TOTAL, "Proposed Solution",
                      "The Physical Smart Bin: 5-Compartment Automated Sorting",
                      "End-to-end physical workflow from item placement to deterministic rotary drop")

    # Top workflow strip (5 steps)
    steps_s4 = [
        ("1. Present Item", "User places item\nin enclosed bay"),
        ("2. Sense & Capture", "IR trigger turns on\nLED + CSI camera"),
        ("3. Edge Vision Gate", "YOLO + classifier +\nconfidence/margin check"),
        ("4. Rotate Carousel", "ESP32 aligns target\nslot (72° steps)"),
        ("5. Flap Drop & Log", "Servo flap opens,\nitem drops, log saved"),
    ]
    for idx, (st, sb) in enumerate(steps_s4):
        sx = 0.55 + idx * 2.48
        add_rect(s4, sx, 1.55, 2.26, 1.35, fc=MINT if idx % 2 == 0 else WHITE, ec=EMERALD, lw=1.4, rounded=True)
        add_text_box(s4, sx + 0.1, 1.65, 2.06, 0.38, st, size=13, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
        add_text_box(s4, sx + 0.1, 2.08, 2.06, 0.70, sb, size=11.5, color=SLATE, align=PP_ALIGN.CENTER)
        if idx < 4:
            add_text_box(s4, sx + 2.24, 1.98, 0.26, 0.40, "→", size=18, bold=True, color=EMERALD, align=PP_ALIGN.CENTER)

    # Bottom 5 compartment cards
    add_text_box(s4, 0.55, 3.12, 12.2, 0.36, "Five Physical Rotary Compartments (72° Indexing)", size=15, bold=True, color=NAVY)
    slots = [
        ("Slot 1  •  0°", "Plastic", "PET bottles, clean cups,\nrigid plastic packaging\n(TrashNet: plastic)", BLUE_BG, BLUE),
        ("Slot 2  •  72°", "Paper / Cardboard", "Clean office sheets,\nflyers & folded boxes\n(paper + cardboard)", AMBER_BG, AMBER),
        ("Slot 3  •  144°", "Metal", "Aluminum drink cans,\nclean tin containers\n(TrashNet: metal)", RGBColor(0xE2, 0xE8, 0xF0), SLATE),
        ("Slot 4  •  216°", "Glass", "Intact glass bottles\nand glass jars\n(TrashNet: glass)", MINT, EMERALD),
        ("Slot 5  •  288°", "General / Uncertain", "Soiled trash + ALL\nlow-confidence rejects\n(Contamination shield)", RED_BG, RED_ACC),
    ]
    for idx, (ang, name, desc, fc, ec) in enumerate(slots):
        cx = 0.55 + idx * 2.48
        add_rect(s4, cx, 3.58, 2.28, 3.20, fc=fc, ec=ec, lw=1.8, rounded=True)
        add_text_box(s4, cx + 0.12, 3.72, 2.04, 0.35, ang, size=12, bold=True, color=ec, align=PP_ALIGN.CENTER)
        add_text_box(s4, cx + 0.12, 4.12, 2.04, 0.55, name, size=15.5, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
        add_rect(s4, cx + 0.35, 4.74, 1.58, 0.025, fc=ec, ec=None, rounded=False)
        add_text_box(s4, cx + 0.12, 4.92, 2.04, 1.65, desc, size=11.8, color=SLATE, align=PP_ALIGN.CENTER)

    add_notes(s4, "Emphasize that this IS the physical sorting machine: item enters the top bay, stays held by the closed servo flap while the vision brain classifies it, the carousel rotates at most 144 degrees to align the right bin underneath, and only then does the flap open. Slot 5 acts as both general waste and our contamination safety net.")

    # =========================================================================
    # SLIDE 5: RESEARCH QUESTIONS, AIM & OBJECTIVES
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    add_header_footer(s5, 5, TOTAL, "Chapter 1  •  Research Plan",
                      "Research Questions, Aim & Measurable Objectives",
                      "Connecting physical hardware goals with rigorous edge-AI evaluation")

    add_card(
        s5, 0.55, 1.55, 5.75, 5.25,
        "Research Questions & Overall Aim",
        [
            ("• Primary RQ1: ", "How effectively can a camera-equipped 5-compartment motorized bin achieve accurate real-time sorting while minimizing contamination via confidence gating?"),
            ("• RQ2 (Vision Selection): ", "Which pipeline (MobileNetV3, JEV discriminative model, YOLO, Qdrant, VLM) gives the best accuracy–latency–compute trade-off on edge hardware?"),
            ("• RQ3 (Robustness & Rules): ", "How reliably does the system reject clutter/unfamiliar items while keeping disposal rules decoupled?"),
            ("• Overall Aim: ", "Design, build (Major Project), and validate an automated smart dustbin with companion monitoring dashboard."),
        ],
        fc=MINT, ec=EMERALD, accent_bar=NAVY, title_size=15.5, body_size=12.8, space_after=9
    )

    add_card(
        s5, 6.58, 1.55, 6.20, 5.25,
        "Five Measurable Objectives",
        [
            ("1. Mechatronic Design: ", "Enclosed camera + LED bay, servo flap, and NEMA-17 5-slot carousel (72° indexing)."),
            ("2. Leakage-Free Datasets: ", "Harmonize TrashNet, TACO, RealWaste, and next-semester bin-camera captures (70/15/15 split)."),
            ("3. Edge Vision Pipeline: ", "Benchmark candidates & implement confidence + top-1/top-2 margin gating."),
            ("4. Decoupled Rules & UI: ", "Configurable local JSON disposal mapping + web dashboard for fill levels & logs."),
            ("5. Live Hardware Validation: ", "Evaluate per-class F1, rejection trade-off, cycle latency, and 150+ physical drop tests."),
        ],
        fc=WHITE, ec=BORDER, accent_bar=EMERALD, title_size=15.5, body_size=12.8, space_after=9
    )

    add_notes(s5, "Summarize our research questions and 5 measurable objectives. Notice how each objective maps cleanly to a concrete Major Project deliverable next semester.")

    # =========================================================================
    # SLIDE 6: LITERATURE REVIEW — 2024–2026 Q1 RESEARCH
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    add_header_footer(s6, 6, TOTAL, "Chapter 2  •  Literature Review",
                      "Thematic Review of Verified 2024–2026 Q1 Research",
                      "10 SJR-verified Q1 journal papers (2024–2025) + foundational datasets & physical apparatus context")

    themes = [
        ("Theme A: Cluttered Detection",
         [
             ("• Zhao et al. (2024, Waste Mgmt Q1): ", "Improved YOLOX-S handles multi-target overlapping waste [1]."),
             ("• Yudin et al. (2024, EAAI Q1): ", "WaRP dataset (>10k imgs, 28 classes) for conveyor detection [5]."),
             ("• Mewada et al. (2024, IEEE Access Q1): ", "YOLOv8-x mAP improves 0.395→0.463 with transfer learning in clutter [8]."),
         ], BLUE_BG, BLUE),
        ("Theme B: Fusion & Adaptation",
         [
             ("• Sayem et al. (2025, NCA Q1): ", "Dual-stream + GELAN-E achieves 83.11% cls acc, 63% mAP@50 [7]."),
             ("• Shami et al. (2025, Waste Mgmt Q1): ", "Federated continual learning hits 83.68% on 6 plastics [2]."),
             ("• Mewada et al. (2025, Recycling Q1): ", "OpenCLIP achieves 76.30% zero-shot on TrashNet [9]."),
         ], WHITE, EMERALD),
        ("Theme C: Hardware & Gaps",
         [
             ("• Almtireen et al. (2025, J. Supercomp Q2*): ", "YOLOv8 + 2-phase CNN + PLC reaches 86% mAP@50 on 3 classes [14]."),
             ("• Sirimewan et al. (2024, JEM Q1): ", "Wild lighting/occlusion hurts generalization [6]."),
             ("• Takeaway: ", "Controlled LED bay + margin gate + 5-slot fallback are missing in Q1 studies."),
         ], AMBER_BG, AMBER),
    ]
    for idx, (tt, ti, fc, ec) in enumerate(themes):
        add_card(s6, 0.55 + idx * 4.18, 1.55, 3.88, 5.25, tt, ti, fc=fc, ec=ec, accent_bar=ec,
                 title_size=15, body_size=12.4, space_after=10)

    add_notes(s6, "Point out that our literature review is organized thematically—not paper-by-paper summaries—and every core journal is verified Q1 on SCImago/SJR (2024-2025). Explain how Mewada 2024 shows clutter drops mAP below 0.50, proving why an enclosed intake bay plus YOLO clutter gating is needed.")

    # =========================================================================
    # SLIDE 7: LITERATURE MATRIX & RESEARCH GAP
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    add_header_footer(s7, 7, TOTAL, "Chapter 2  •  Comparison & Gap",
                      "Literature Comparison Matrix & Identified Research Gap",
                      "Evidence-backed comparison leading directly to our physical smart bin response")

    m_rows = [
        ["[1] Zhao et al. (2024)", "Waste Mgmt (Q1)", "Improved YOLOX-S", "Multi-target detection", "No physical bin / abstention"],
        ["[2] Shami et al. (2025)", "Waste Mgmt (Q1)", "Federated Continual Learning", "83.68% (6 plastics)", "Plastic-only; no hardware"],
        ["[4] Abdulkareem (2024)", "EAAI (Q1)", "Manifold Multi-Model Fusion", "Benchmark fusion + MCDA", "Heavy offline ensemble"],
        ["[7] Sayem et al. (2025)", "Neural Comp. Appl. (Q1)", "Dual-Stream + GELAN-E", "83.11% acc; 63% mAP@50", "No confidence-gated reject"],
        ["[8] Mewada et al. (2024)", "IEEE Access (Q1)", "YOLOv8-x Transfer Learning", "0.463 mAP (cluttered)", "Extreme clutter sensitivity"],
        ["[9] Mewada et al. (2025)", "Recycling (Q1)", "OpenCLIP Zero-Shot", "76.30% on TrashNet", "Lower accuracy; high compute"],
        ["[14] Almtireen (2025)*", "J. Supercomputing (Q2*)", "YOLOv8 + 2-Phase CNN + PLC", "90% P, 80% R, 86% mAP", "3 classes only; no fallback"],
    ]
    add_styled_pptx_table(
        s7, 0.55, 1.52, 12.23, 3.35,
        headers=["Study", "Journal (SJR)", "Core Method", "Reported Result", "Key Limitation"],
        rows=m_rows,
        col_widths=[2.05, 2.25, 2.65, 2.38, 2.90],
        font_size=10.5,
    )

    add_card(
        s7, 0.55, 5.05, 12.23, 1.85,
        "Four Concrete Gaps Addressed by Our Proposed Smart Bin",
        [
            ("• Gap 1 (Vision-Only vs. Closed-Loop Bin): ", "We pair edge vision directly with an enclosed camera bay + 5-slot motorized carousel.   "
             "• Gap 2 (No Safety Gate): We enforce confidence + margin thresholds + Slot-5 fallback."),
            ("• Gap 3 (Rigid Retraining): ", "We add a local Qdrant vector prototype index for instant packaging updates.   "
             "• Gap 4 (Coupled Policies): We isolate local disposal rules in an editable JSON table."),
        ],
        fc=MINT, ec=EMERALD, accent_bar=NAVY, title_size=14, body_size=12, space_after=6
    )

    add_notes(s7, "Walk through the verified matrix: highlight that no single study combines controlled intake lighting, YOLO clutter flagging, discriminative + Qdrant vector matching, confidence-gated abstention, and 5-compartment rotary actuation.")

    # =========================================================================
    # SLIDE 8: END-TO-END SYSTEM ARCHITECTURE
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    add_header_footer(s8, 8, TOTAL, "Chapter 3  •  System Architecture",
                      "End-to-End Hardware & Edge Vision System Architecture",
                      "Clean separation between Offline Model Preparation (Major Project) and Online Real-Time Bin Actuation")

    add_rect(s8, 0.55, 1.48, 12.23, 5.42, fc=WHITE, ec=BORDER, lw=1.2, rounded=True)
    add_picture_fit(s8, ASSETS / "fig1_system_architecture.png", 0.65, 1.54, 12.03, 5.30)

    add_notes(s8, "Explain Figure 1: Top dashed blue zone is offline training/indexing in the Major Project (TrashNet, TACO, RealWaste + local bin camera frames -> edge weights & Qdrant vector index). Bottom green zone is live operation inside the bin: IR trigger -> camera + LED -> Edge Vision Pipeline -> Confidence Gate -> Local Disposal Rules -> ESP32 Stepper/Servo -> Monitoring Dashboard.")

    # =========================================================================
    # SLIDE 9: PHYSICAL HARDWARE & MECHANICAL DESIGN
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    add_header_footer(s9, 9, TOTAL, "Chapter 3  •  Physical Hardware Design",
                      "Mechanical Bin Architecture & Planned Hardware BOM",
                      "Two-tier enclosed inspection bay + NEMA-17 5-compartment rotary carousel")

    add_rect(s9, 0.55, 1.50, 8.20, 5.38, fc=WHITE, ec=BORDER, lw=1.2, rounded=True)
    add_picture_fit(s9, ASSETS / "fig2_mechanical_bin_layout.png", 0.62, 1.56, 8.06, 5.26)

    add_card(
        s9, 8.95, 1.50, 3.83, 5.38,
        "Major Project Hardware Stack",
        [
            ("• Edge Brain: ", "Raspberry Pi 5 (8 GB) or Jetson Orin Nano."),
            ("• Camera + Light: ", "Wide-angle CSI/USB camera + diffused white LED ring."),
            ("• MCU Bridge: ", "ESP32 over UART/Serial."),
            ("• Rotary Drive: ", "NEMA-17 stepper + TMC2209 + Hall 0° home sensor."),
            ("• Intake Flap: ", "MG996R servo trapdoor."),
            ("• Sensing: ", "IR trigger + 5x HC-SR04 ultrasonic fill sensors."),
        ],
        fc=MINT, ec=EMERALD, accent_bar=NAVY, title_size=14.5, body_size=12.0, space_after=8
    )

    add_notes(s9, "Walk through the physical mechanics in Figure 2. Emphasize why the enclosed top inspection bay solves lighting and background clutter problems identified in the literature, and why the NEMA-17 stepper + Hall sensor guarantees accurate 72-degree slot alignment before the servo flap opens.")

    # =========================================================================
    # SLIDE 10: VISION BRAIN & CONFIDENCE-GATED DECISION LOGIC
    # =========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    add_header_footer(s10, 10, TOTAL, "Chapter 3  •  Vision & Control Logic",
                      "Edge Vision Pipeline & Confidence-Gated Actuation",
                      "Engineering selection across candidate engines + margin gating to prevent contamination")

    add_rect(s10, 0.55, 1.50, 7.95, 5.38, fc=WHITE, ec=BORDER, lw=1.2, rounded=True)
    add_picture_fit(s10, ASSETS / "fig4_decision_flow.png", 0.62, 1.56, 7.81, 5.26)

    add_card(
        s10, 8.70, 1.50, 4.08, 5.38,
        "Candidate Vision Modules",
        [
            ("• Baseline: ", "MobileNetV3-Small (fast closed-set transfer baseline)."),
            ("• Foreground & Clutter: ", "YOLOv8n/11n crops item & flags multi-object clutter."),
            ("• JEV Discriminative: ", "Calibrated scoring head computing top-1 & top-2 margin."),
            ("• Qdrant Vector DB: ", "Cosine k-NN (<2 ms) for zero-retrain packaging updates."),
            ("• VLM Fallback: ", "Optional OpenCLIP/SmolVLM only on escalated ambiguous frames."),
        ],
        fc=BLUE_BG, ec=BLUE, accent_bar=BLUE, title_size=14.5, body_size=12.0, space_after=8
    )

    add_notes(s10, "Explain the gating logic in Figure 4: an item is only routed to a recyclable slot if YOLO sees one item AND confidence >= tau AND (top1 - top2) >= delta. Otherwise, 1 retry prompt is given, and persistent uncertainty safely drops into Slot 5 (288 deg).")

    # =========================================================================
    # SLIDE 11: DATASETS & LOCAL DISPOSAL RULES
    # =========================================================================
    s11 = prs.slides.add_slide(blank_layout)
    add_header_footer(s11, 11, TOTAL, "Chapter 3  •  Data & Configuration",
                      "Datasets, Preprocessing & Decoupled Disposal Rules",
                      "Leakage-free preparation across 4 datasets + jurisdiction-independent JSON mapping")

    ds_rows = [
        ["TrashNet [11]", "2,527 images (6 classes)", "Primary single-item benchmark (plastic, paper, cardboard, metal, glass, trash)"],
        ["TACO [12]", "1,500+ cluttered scenes", "Multi-object clutter, background invariance & rejection stress testing"],
        ["RealWaste [13]", "4,752 real-world images", "Weathered, dented, and deformed recycling-facility material variants"],
        ["Custom Bin Dataset", "500+ frames (Major Proj.)", "Captured inside our physical LED-lit intake bay across all 5 slots + OOD items"],
    ]
    add_styled_pptx_table(
        s11, 0.55, 1.52, 12.23, 2.35,
        headers=["Dataset Source", "Scale", "Role in Major Project Pipeline"],
        rows=ds_rows,
        col_widths=[2.35, 2.45, 7.43],
        font_size=11,
    )

    add_card(
        s11, 0.55, 4.10, 5.95, 2.78,
        "Leakage-Free Preprocessing Protocol",
        [
            ("• Strict Split Order: ", "Stratified 70% train / 15% val / 15% test BEFORE any augmentation or Qdrant indexing."),
            ("• Class Imbalance: ", "Class-weighted loss & controlled oversampling for minority trash class (137 imgs)."),
            ("• Bay-Specific Augs: ", "Flips, +/-20° rotation, LED brightness jitter, partial occlusion."),
        ],
        fc=WHITE, ec=EMERALD, accent_bar=EMERALD, title_size=14.5, body_size=12.0, space_after=7
    )
    add_card(
        s11, 6.80, 4.10, 5.98, 2.78,
        "Decoupled Local Disposal Table (disposal_rules.json)",
        [
            ("• Material vs. Policy Separation: ", "Vision predicts material; JSON maps material -> physical slot & angle."),
            ("• TrashNet 6 -> 5 Slots: ", "paper + cardboard merge into Slot 2 (72°); trash + rejects -> Slot 5 (288°)."),
            ("• Portable Deployment: ", "Campus or municipal rules update via JSON edit without retraining."),
        ],
        fc=MINT, ec=EMERALD, accent_bar=NAVY, title_size=14.5, body_size=12.0, space_after=7
    )

    add_notes(s11, "Highlight strict split-before-augmentation to prevent data leakage (per Dr. Maher's guide), and show how TrashNet's 6 classes map cleanly into our 5 physical rotary compartments via disposal_rules.json.")

    # =========================================================================
    # SLIDE 12: PRELIMINARY SOFTWARE FEASIBILITY CHECK (POC)
    # =========================================================================
    s12 = prs.slides.add_slide(blank_layout)
    add_header_footer(s12, 12, TOTAL, "Minor Project PoC  •  Software Sanity Check",
                      "Preliminary Software Feasibility Check (poc/)",
                      "Verifying YOLO, Qdrant vector search, discriminative gating & motor state machine on CPU")

    # Prominent Scope Banner
    add_rect(s12, 0.55, 1.48, 12.23, 0.58, fc=AMBER_BG, ec=AMBER, lw=1.5, rounded=True)
    add_text_box(
        s12, 0.72, 1.54, 11.90, 0.46,
        "SCOPE NOTICE: Software-only sanity check on 6 synthetic test frames (no invented model accuracy). "
        "Camera procurement, real dataset training & physical bin testing begin next semester in the Major Project.",
        size=11.8, bold=True, color=AMBER, valign=MSO_ANCHOR.MIDDLE
    )

    poc_rows = [
        ["YOLOv8n Foreground Detection", f"{lat['avg_yolov8n_cpu_ms']:.2f} ms", "Real Ultralytics YOLOv8n bounding-box & clutter check"],
        ["MobileNetV3-Small Embedding", f"{lat['avg_mobilenetv3_embedding_cpu_ms']:.2f} ms", "576-d L2-normalized visual feature extraction"],
        ["Qdrant Vector Search (:memory:)", f"{lat['avg_qdrant_inmemory_knn_ms']:.2f} ms", "Real qdrant-client COSINE k-NN over 10 indexed vectors"],
        ["JEV Discriminative Gate", f"{lat['avg_jev_discriminative_gate_ms']:.2f} ms", "Softmax probability + top-1/top-2 margin threshold check"],
        ["Total Software Vision Pipeline", f"{lat['avg_total_software_pipeline_ms']:.2f} ms", "Well within real-time edge latency budget (< 100 ms vision)"],
    ]
    add_styled_pptx_table(
        s12, 0.55, 2.22, 7.65, 3.25,
        headers=["PoC Component (CPU)", "Measured Avg Latency", "Verified Behavior"],
        rows=poc_rows,
        col_widths=[2.55, 1.65, 3.45],
        font_size=10.5,
    )

    add_card(
        s12, 8.45, 2.22, 4.33, 4.62,
        "Verified End-to-End Routing",
        [
            ("• 5 Clear Class Frames: ", "Correctly mapped to S1 (0°), S2 (72°), S3 (144°), S4 (216°), S5 (288°)."),
            ("• Ambiguous Mixed Frame: ", "Rejected by margin gate -> routed safely to FALLBACK_SLOT_5 (288°)."),
            ("• Controller State Trace: ", "IDLE -> DETECTED -> CLASSIFYING -> ALIGNING -> OPEN_FLAP -> LOGGED."),
            ("• Next Semester Plan: ", "Replace synthetic fixtures with live CSI camera feed + physical NEMA-17/ESP32 test rig."),
        ],
        fc=MINT, ec=EMERALD, accent_bar=NAVY, title_size=14.5, body_size=12.0, space_after=8
    )

    add_rect(s12, 0.55, 5.68, 7.65, 1.16, fc=WHITE, ec=BORDER, lw=1.2, rounded=True)
    add_text_box(
        s12, 0.72, 5.78, 7.30, 0.96,
        "Key Finding from Feasibility Check:  Running YOLOv8n + MobileNetV3 + Qdrant cosine retrieval + "
        "discriminative margin gating takes only ~67.3 ms on CPU—leaving ample time for mechanical carousel rotation (< 1.5 s) "
        "in next semester's physical bin.",
        size=12.0, bold=False, color=NAVY, valign=MSO_ANCHOR.MIDDLE
    )

    add_notes(s12, "Be completely transparent here: these numbers (20.73 ms YOLO, 46.09 ms MobileNetV3, 0.49 ms Qdrant, 0.02 ms JEV gate, 67.33 ms total) are real measured CPU latencies from poc/run_feasibility_test.py on synthetic test frames to verify software feasibility and motor state machine logic. Emphasize that camera procurement and physical bin testing are planned for the Major Project.")

    # =========================================================================
    # SLIDE 13: EXPERIMENTAL EVALUATION PLAN (MAJOR PROJECT)
    # =========================================================================
    s13 = prs.slides.add_slide(blank_layout)
    add_header_footer(s13, 13, TOTAL, "Chapter 3  •  Evaluation Design",
                      "Experimental Design & Performance Measures (Major Project)",
                      "Fair single-split benchmarking plus physical hardware & clutter stress validation")

    ev_rows = [
        ["Per-Class F1 & Macro-F1", "Balanced precision-recall per slot (Slots 1–5)", "Exposes inter-class confusion (e.g., clear PET vs. glass)"],
        ["5x5 Confusion Matrix", "Slot-by-slot true vs. predicted error counts", "Pinpoints exact cross-contamination pathways"],
        ["Accepted-Error vs. Rejection", "Sweep tau (0.50–0.85) & margin delta (0.05–0.20)", "Quantifies contamination reduction from Slot-5 gating"],
        ["End-to-End Cycle Latency", "Capture + inference + shortest stepper angle + flap", "Targets < 2.5 s total physical user wait time"],
        ["Clutter & Live Hardware Tests", "TACO clutter + 150+ physical bin drop trials", "Verifies enclosed LED bay, Hall homing & flap mechanics"],
    ]
    add_styled_pptx_table(
        s13, 0.55, 1.55, 12.23, 3.55,
        headers=["Evaluation Dimension", "Experimental Protocol", "Why It Matters for Physical Sorting"],
        rows=ev_rows,
        col_widths=[2.75, 4.45, 5.03],
        font_size=11.0,
    )

    add_card(
        s13, 0.55, 5.30, 12.23, 1.55,
        "Fair Comparison Guarantee",
        [
            ("• Identical Splits & Hardware: ", "MobileNetV3 baseline, JEV discriminative model, YOLOv8n/11n, Qdrant k-NN, and VLM fallback will all be benchmarked on identical 70/15/15 held-out splits and the exact same edge compute board—alongside documented error examples."),
        ],
        fc=BLUE_BG, ec=BLUE, accent_bar=BLUE, title_size=14, body_size=12.5, space_after=4
    )

    add_notes(s13, "Explain how we evaluate both the vision brain and the physical bin next semester: Per-Class F1, confusion matrices, accepted-error vs rejection curves across threshold sweeps, end-to-end cycle latency, and 150+ physical drop trials.")

    # =========================================================================
    # SLIDE 14: NEXT-SEMESTER MAJOR PROJECT ROADMAP
    # =========================================================================
    s14 = prs.slides.add_slide(blank_layout)
    add_header_footer(s14, 14, TOTAL, "Chapter 3  •  Implementation Schedule",
                      "Next-Semester Major Project Roadmap (16 Weeks)",
                      "From hardware procurement & camera capture to physical testing, GitHub release & thesis")

    add_rect(s14, 0.55, 1.50, 12.23, 4.48, fc=WHITE, ec=BORDER, lw=1.2, rounded=True)
    add_picture_fit(s14, ASSETS / "fig3_gantt_timeline.png", 0.65, 1.56, 12.03, 4.36)

    add_rect(s14, 0.55, 6.12, 12.23, 0.78, fc=MINT, ec=EMERALD, lw=1.3, rounded=True)
    add_text_box(
        s14, 0.72, 6.18, 11.90, 0.66,
        "Major Project Milestones:   M1 (W5): Hardware procured & custom bin-camera data ready   •   "
        "M2 (W10): 5-slot physical bin & ESP32 integrated   •   M3 (W13): Live sorting eval & dashboard done   •   "
        "M4 (W16): GitHub, Thesis (Ch. 1–5) & Conf. Paper",
        size=11.5, bold=True, color=NAVY, valign=MSO_ANCHOR.MIDDLE
    )

    add_notes(s14, "Walk through the 16-week Major Project plan. Weeks 1-3 focus on procuring the camera, Raspberry Pi/Jetson, ESP32, and NEMA-17 parts while finalizing CAD; Weeks 2-10 build the dataset, vision pipeline, and physical bin; Weeks 9-16 complete physical testing, dashboard, GitHub, thesis, and conference paper.")

    # =========================================================================
    # SLIDE 15: SUMMARY, EXPECTED CONTRIBUTION & Q&A
    # =========================================================================
    s15 = prs.slides.add_slide(blank_layout)
    add_header_footer(s15, 15, TOTAL, "Conclusion  •  Deliverables & Q&A",
                      "Summary, Expected Contributions & Questions",
                      "Minor Project proposal complete — ready for Major Project physical build")

    add_card(
        s15, 0.55, 1.55, 5.95, 4.10,
        "Minor Project Deliverables (Completed)",
        [
            ("• Synopsis Document (.docx): ", "Chapters 1–3, abstract, and IEEE references [1]–[14] verified via SCImago/SJR (no invented results)."),
            ("• Reference Library (references.bib): ", "14 Zotero-ready BibTeX entries with verified DOIs."),
            ("• System & Mechanical Designs: ", "End-to-end architecture, 5-slot carousel schematic, decision flow & 16-week Gantt."),
            ("• Software Feasibility PoC (poc/): ", "Verified CPU execution of YOLOv8n + MobileNetV3 + Qdrant + JEV gating + simulated actuation."),
        ],
        fc=WHITE, ec=EMERALD, accent_bar=EMERALD, title_size=15, body_size=12.5, space_after=8
    )

    add_card(
        s15, 6.80, 1.55, 5.98, 4.10,
        "Expected Major Project Contributions",
        [
            ("• Physical Sorting Prototype: ", "Working camera-equipped 5-compartment automated dustbin."),
            ("• Contamination-Aware AI Brain: ", "Confidence & margin gating with safe Slot-5 abstention."),
            ("• Updatable Local Intelligence: ", "Qdrant prototype index + editable JSON disposal rules + companion web dashboard."),
            ("• Open Reproducibility: ", "Full GitHub repository, evaluated thesis (Ch. 1–5), and conference paper draft."),
        ],
        fc=MINT, ec=EMERALD, accent_bar=NAVY, title_size=15, body_size=12.5, space_after=8
    )

    add_rect(s15, 0.55, 5.88, 12.23, 0.98, fc=NAVY, ec=EMERALD, lw=1.5, rounded=True)
    add_text_box(
        s15, 0.75, 5.96, 11.83, 0.82,
        "Thank You!  Questions & Feedback Welcome\n"
        "Meghraj Sharma (AUD21011)  •  Md Jawad Ahmed (AUD21267)  •  Supervisor: Dr. Maher Alrahhal",
        size=15, bold=True, color=LIME, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE
    )

    add_notes(s15, "Recap what we delivered for the Minor Project (synopsis, verified Q1 references, mechanical/AI architecture, and software feasibility sanity check) and confirm that next semester we procure the camera and hardware to build and test the physical 5-compartment smart bin. Open the floor for Dr. Maher's questions.")

    prs.save(OUT_PPTX)
    print(f"Saved {TOTAL}-slide presentation to {OUT_PPTX}")


if __name__ == "__main__":
    build_presentation()
