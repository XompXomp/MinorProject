"""Build the Minor Project Synopsis (.docx) for Smart Waste Sorting Bin.

Follows Dr. Maher Alrahhal's CSE Project Studio guidelines:
- Title Page, Abstract (150-250 words, written last), Ch 1-3, IEEE References
- Verified 2024-2026 Q1 journals (SCImago/SJR) + foundational sources
- Zero invented results; future tense for Major Project implementation
- Transparent software-only feasibility check note from poc/outputs/feasibility_report.json
"""
from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
POC_REPORT = ROOT / "poc" / "outputs" / "feasibility_report.json"
OUT_DOCX = ROOT / "Smart_Waste_Sorting_Bin_Minor_Project_Synopsis.docx"

# Colors
C_NAVY = RGBColor(0x16, 0x36, 0x2E)     # #16362E
C_EMERALD = RGBColor(0x24, 0x6B, 0x51)  # #246B51
C_SLATE = RGBColor(0x2B, 0x34, 0x40)    # Body dark slate
C_MUTED = RGBColor(0x5B, 0x66, 0x70)
C_AMBER = RGBColor(0x9A, 0x5D, 0x23)

HEX_NAVY = "16362E"
HEX_EMERALD = "246B51"
HEX_MINT = "EDF4EC"
HEX_CREAM = "F6F8F5"
HEX_AMBER_BG = "FFF7E6"
HEX_BORDER = "CBD5E1"


def set_cell_shading(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=90, bottom=90, left=130, right=130) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for name, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{name}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, border_color=HEX_BORDER) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{HEX_NAVY}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="{HEX_NAVY}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def set_row_cant_split(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def set_repeat_header(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def add_page_number_field(run) -> None:
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def add_para(doc: Document, text: str = "", space_after=6, space_before=0, line_spacing=1.22,
             bold=False, italic=False, size=11, color=C_SLATE, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing
    if text:
        r = p.add_run(text)
        r.bold = bold
        r.italic = italic
        r.font.name = "Calibri"
        r.font.size = Pt(size)
        r.font.color.rgb = color
    return p


def add_chapter_heading(doc: Document, label: str, title: str, page_break=True) -> None:
    if page_break:
        doc.add_page_break()
    p_eyebrow = add_para(doc, label.upper(), space_before=4, space_after=2, bold=True, size=10,
                         color=C_EMERALD, align=WD_ALIGN_PARAGRAPH.LEFT)
    p_eyebrow.paragraph_format.keep_with_next = True

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(10)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    r.bold = True
    r.font.name = "Calibri"
    r.font.size = Pt(18)
    r.font.color.rgb = C_NAVY
    # Bottom accent border under chapter title
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="12" w:space="4" w:color="{HEX_EMERALD}"/></w:pBdr>'
    )
    p._p.get_or_add_pPr().append(pBdr)


def add_sec_heading(doc: Document, text: str, level: int = 2) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.keep_with_next = True
    if level == 2:
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(5)
        sz, col = 13.5, C_NAVY
    else:
        p.paragraph_format.space_before = Pt(9)
        p.paragraph_format.space_after = Pt(4)
        sz, col = 11.5, C_EMERALD
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Calibri"
    r.font.size = Pt(sz)
    r.font.color.rgb = col


def add_bullet(doc: Document, lead: str, body: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.18
    if lead:
        r1 = p.add_run(lead)
        r1.bold = True
        r1.font.name = "Calibri"
        r1.font.size = Pt(10.8)
        r1.font.color.rgb = C_NAVY
    r2 = p.add_run(body)
    r2.font.name = "Calibri"
    r2.font.size = Pt(10.8)
    r2.font.color.rgb = C_SLATE


def add_callout(doc: Document, title: str, body: str, bg_hex=HEX_MINT, border_hex=HEX_EMERALD) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl.columns[0].width = Inches(6.5)
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.5)
    set_cell_shading(cell, bg_hex)
    set_cell_margins(cell, top=110, bottom=110, left=160, right=150)
    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{border_hex}"/>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
        f'</w:tcBorders>'
    )
    tcPr.append(borders)
    set_row_cant_split(tbl.rows[0])

    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.18
    r1 = p.add_run(title + "\n")
    r1.bold = True
    r1.font.name = "Calibri"
    r1.font.size = Pt(10.5)
    r1.font.color.rgb = C_NAVY
    r2 = p.add_run(body)
    r2.font.name = "Calibri"
    r2.font.size = Pt(10.0)
    r2.font.color.rgb = C_SLATE

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]],
                     col_widths: list[float], caption: str = "", font_size: float = 9.0) -> None:
    if caption:
        pc = add_para(doc, caption, space_before=6, space_after=4, bold=True, size=10.0,
                      color=C_NAVY, align=WD_ALIGN_PARAGRAPH.LEFT)
        pc.paragraph_format.keep_with_next = True

    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borders(tbl)

    # Header row
    hdr_row = tbl.rows[0]
    set_repeat_header(hdr_row)
    set_row_cant_split(hdr_row)
    for j, h_text in enumerate(headers):
        cell = hdr_row.cells[j]
        cell.width = Inches(col_widths[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, HEX_NAVY)
        set_cell_margins(cell, top=85, bottom=85, left=100, right=100)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h_text)
        r.bold = True
        r.font.name = "Calibri"
        r.font.size = Pt(font_size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Data rows
    for i, row_vals in enumerate(rows):
        row = tbl.rows[i + 1]
        set_row_cant_split(row)
        bg = HEX_CREAM if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row_vals):
            cell = row.cells[j]
            cell.width = Inches(col_widths[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=70, bottom=70, left=100, right=100)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.12
            r = p.add_run(val)
            r.bold = (j == 0)
            r.font.name = "Calibri"
            r.font.size = Pt(font_size)
            r.font.color.rgb = C_NAVY if j == 0 else C_SLATE

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.35) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Inches(width_in))

    p_cap = add_para(doc, caption, space_before=0, space_after=8, italic=True, size=9.5,
                     color=C_MUTED, align=WD_ALIGN_PARAGRAPH.CENTER)


def build_synopsis() -> None:
    with open(POC_REPORT, "r", encoding="utf-8") as f:
        poc_data = json.load(f)
    lat = poc_data["summary_latencies_ms"]

    doc = Document()

    # Configure page setup
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    sec.top_margin = Inches(0.85)
    sec.bottom_margin = Inches(0.85)
    sec.left_margin = Inches(0.95)
    sec.right_margin = Inches(0.95)
    sec.different_first_page_header_footer = True

    # Running Header & Footer (Pages 2+)
    hdr = sec.header
    hp = hdr.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hp.add_run("B.Tech. CSE Minor Project Synopsis  |  Vision-Guided Automated Smart Waste Sorting Bin")
    hr.font.name = "Calibri"
    hr.font.size = Pt(8.5)
    hr.font.color.rgb = C_MUTED

    ftr = sec.footer
    fp = ftr.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    fr1 = fp.add_run("Amity University Dubai  •  Meghraj Sharma (AUD21011) & Md Jawad Ahmed (AUD21267)    |    Page ")
    fr1.font.name = "Calibri"
    fr1.font.size = Pt(8.5)
    fr1.font.color.rgb = C_MUTED
    fr_pg = fp.add_run()
    fr_pg.font.name = "Calibri"
    fr_pg.font.size = Pt(8.5)
    fr_pg.font.color.rgb = C_NAVY
    fr_pg.bold = True
    add_page_number_field(fr_pg)

    # Set default Normal style
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.font.color.rgb = C_SLATE

    # =========================================================================
    # 1. TITLE PAGE
    # =========================================================================
    add_para(doc, "AMITY UNIVERSITY DUBAI", space_before=18, space_after=2, bold=True, size=14,
             color=C_EMERALD, align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para(doc, "School of Engineering, Architecture and Interior Design\nDepartment of Computer Science and Engineering",
             space_before=0, space_after=28, size=11, color=C_MUTED, align=WD_ALIGN_PARAGRAPH.CENTER)

    add_para(doc, "MINOR PROJECT SYNOPSIS", space_before=10, space_after=14, bold=True, size=13,
             color=C_AMBER, align=WD_ALIGN_PARAGRAPH.CENTER)

    # Framed Title Box
    title_tbl = doc.add_table(rows=1, cols=1)
    title_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    title_tbl.autofit = False
    title_tbl.columns[0].width = Inches(6.4)
    tc = title_tbl.cell(0, 0)
    tc.width = Inches(6.4)
    set_cell_shading(tc, HEX_MINT)
    set_cell_margins(tc, top=220, bottom=220, left=220, right=220)
    tcPr = tc._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="18" w:space="0" w:color="{HEX_NAVY}"/>'
        f'<w:bottom w:val="single" w:sz="18" w:space="0" w:color="{HEX_NAVY}"/>'
        f'<w:left w:val="single" w:sz="6" w:space="0" w:color="{HEX_EMERALD}"/>'
        f'<w:right w:val="single" w:sz="6" w:space="0" w:color="{HEX_EMERALD}"/>'
        f'</w:tcBorders>'
    ))
    tp = tc.paragraphs[0]
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_before = Pt(0)
    tp.paragraph_format.space_after = Pt(6)
    tr1 = tp.add_run("Vision-Guided Automated Smart Waste Sorting Bin:\n")
    tr1.bold = True
    tr1.font.name = "Calibri"
    tr1.font.size = Pt(20)
    tr1.font.color.rgb = C_NAVY
    tr2 = tp.add_run("Design and Architecture of a Multi-Compartment Real-Time Waste Segregation System")
    tr2.bold = True
    tr2.font.name = "Calibri"
    tr2.font.size = Pt(14)
    tr2.font.color.rgb = C_EMERALD

    add_para(doc, "Aligned with CSE Project Studio — Project #6 (Smart Waste Sorting)",
             space_before=14, space_after=26, italic=True, size=10.5, color=C_MUTED, align=WD_ALIGN_PARAGRAPH.CENTER)

    # Metadata Grid
    meta_rows = [
        ["Programme", "Bachelor of Technology (B.Tech.) in Computer Science and Engineering"],
        ["Submitted By", "Meghraj Sharma (Student ID: AUD21011)\nMd Jawad Ahmed (Student ID: AUD21267)"],
        ["Project Supervisor", "Dr. Maher Alrahhal, Faculty of Computer Science and Engineering"],
        ["Institution", "Amity University Dubai, United Arab Emirates"],
        ["Semester & Phase", "Minor Project Synopsis (Implementation Scheduled for Major Project, Next Semester)"],
        ["Submission Date", "December 2026"],
    ]
    add_styled_table(
        doc,
        headers=["Project Attribute", "Details"],
        rows=meta_rows,
        col_widths=[2.1, 4.3],
        font_size=10.5,
    )

    add_para(
        doc,
        "Note on Academic Integrity: This Minor Project synopsis presents the background, verified 2024–2026 Q1 literature review, "
        "research gap, physical system architecture, and reproducible evaluation plan. No fabricated metrics or unverified experimental "
        "results are reported; full dataset training, camera procurement, physical dustbin assembly, and live hardware validation begin "
        "next semester in the Major Project.",
        space_before=18, space_after=0, italic=True, size=9.5, color=C_MUTED, align=WD_ALIGN_PARAGRAPH.CENTER
    )

    # =========================================================================
    # 2. ABSTRACT (Written Last, Single Connected Paragraph, 150-250 Words)
    # =========================================================================
    add_chapter_heading(doc, "Front Matter", "Abstract", page_break=True)
    # Word count check: keep strictly in 180-230 words
    abstract_text = (
        "Improper point-of-disposal waste segregation contaminates recyclable material streams and reduces recovery efficiency "
        "across urban and campus environments. This Minor Project proposes the design and architecture of a physical, camera-equipped "
        "smart waste sorting dustbin capable of automatically classifying single waste items and actuating a five-compartment rotary "
        "carousel aligned to Plastic (0°), Paper/Cardboard (72°), Metal (144°), Glass (216°), and General/Uncertain Fallback (288°). "
        "Rather than deploying a rigid closed-set classifier that misroutes unfamiliar or cluttered objects, the planned vision pipeline "
        "combines foreground object detection using YOLO, lightweight feature extraction, and an engineering selection across three "
        "recognition paradigms—a JEV-style discriminative decision model, Qdrant vector similarity matching for dynamic prototype "
        "updates, and a lightweight vision-language fallback—benchmarked against a MobileNetV3 baseline on TrashNet, TACO, RealWaste, "
        "and custom bin-camera frames. A strict confidence and top-1/top-2 margin gate triggers a single re-scan prompt or safely "
        "routes ambiguous items to the fifth fallback compartment before an ESP32 controller opens the motorized intake flap. While "
        "full training, camera acquisition, and physical bin testing begin next semester in the Major Project, a preliminary "
        "software-only feasibility check verified end-to-end execution of YOLOv8n, Qdrant vector search, discriminative gating, and "
        "simulated actuation. Expected contributions include a contamination-aware physical sorting prototype, an updatable local "
        "disposal mapping architecture, and a monitoring dashboard."
    )
    add_para(doc, abstract_text, space_before=6, space_after=12, line_spacing=1.30, size=11.0)

    add_para(
        doc,
        "Keywords: Smart Waste Sorting Bin, Automated Segregation, Edge Computer Vision, YOLO, Vector Similarity Search, "
        "Qdrant, Confidence Gating, Mechatronic Carousel.",
        space_before=4, space_after=16, bold=True, size=10.0, color=C_EMERALD, align=WD_ALIGN_PARAGRAPH.LEFT
    )

    # Synopsis Roadmap / List of Figures & Tables
    add_sec_heading(doc, "Synopsis Structure and Visual Assets Overview", level=2)
    toc_rows = [
        ["Chapter 1", "Introduction (Background, Motivation, Problem Statement, RQs, Aim & Objectives, Scope)"],
        ["Chapter 2", "Literature Review and Research Gap (Q1 Protocol, 4 Themes, Comparison Matrix, Research Gap)"],
        ["Chapter 3", "Proposed Methodology (Datasets, Physical Hardware & Vision Pipeline, Figures 1–4, Tools/BOM, Eval Plan, Timeline)"],
        ["References", "Verified IEEE References [1]–[14] (exported in references.bib for Zotero/Mendeley/EndNote)"],
        ["Figures", "Fig. 1 System Architecture | Fig. 2 Physical Bin & Carousel | Fig. 3 16-Week Gantt | Fig. 4 Decision Pipeline"],
    ]
    add_styled_table(doc, ["Section", "Coverage"], toc_rows, [1.5, 5.0], font_size=9.5)

    # =========================================================================
    # CHAPTER 1: INTRODUCTION
    # =========================================================================
    add_chapter_heading(doc, "Chapter 1", "Chapter 1: Introduction", page_break=True)

    add_sec_heading(doc, "1.1 Background", level=2)
    add_para(
        doc,
        "Rapid urbanization and rising consumption across university campuses, commercial complexes, and municipalities continue to "
        "increase municipal solid waste (MSW) volumes. Although material recovery facilities (MRFs) rely on industrial conveyors, "
        "optical sorters, and robotic pickers to reclaim plastics, paper, metals, and glass [1], [5], separation efficiency at "
        "downstream plants drops sharply when recyclables are mixed with food residue or non-recyclable trash at the point of disposal. "
        "Once clean paper, cardboard, or rigid plastic becomes cross-contaminated in a single mixed bin, entire batches are frequently "
        "downgraded to landfill or incineration. Source-level segregation—separating waste accurately the moment a user discards an "
        "item—therefore represents one of the highest-leverage interventions in sustainable waste management [9], [14]."
    )
    add_para(
        doc,
        "Conventional multi-bin recycling stations depend entirely on human compliance and visual literacy. In high-footfall public "
        "spaces, users often hesitate over ambiguous packaging (such as composite coffee cups, soiled paper, or unlabeled plastics) "
        "and dispose of items into the nearest bin regardless of signage. Early automated smart dustbins attempted to address this "
        "using simple hardware sensors—such as inductive proximity coils for metals, capacitive plates for moisture, or infrared "
        "detectors for fill-level alerts [14]. While low-cost, non-visual sensors cannot distinguish visually diverse materials such as "
        "clear PET plastic versus glass, dry cardboard versus coated paper, or contaminated versus clean packaging."
    )
    add_para(
        doc,
        "Recent advances in embedded computer vision and compact edge computing have enabled vision-guided waste sorting directly at "
        "the bin edge. Convolutional neural networks (CNNs) such as MobileNetV3 and real-time object detectors in the YOLO family can "
        "run locally on low-power single-board computers to localize and classify waste objects within tens of milliseconds [1], [7], [8]. "
        "Foundational datasets such as TrashNet [11], TACO [12], and RealWaste [13] provide standardized benchmarks for material "
        "classification and cluttered litter detection. Simultaneously, embedding-based vector databases and zero-shot vision-language "
        "models (VLMs) allow recognition systems to retrieve visually similar reference items or adapt to newly encountered packaging "
        "without retraining an entire network from scratch [9]. Integrating these vision capabilities with deterministic mechatronic "
        "actuation—specifically a camera-equipped enclosed intake bay positioned above a motorized multi-compartment carousel—offers "
        "a practical path toward reliable, self-sorting physical smart dustbins."
    )

    add_sec_heading(doc, "1.2 Motivation", level=2)
    add_para(
        doc,
        "The primary motivation for this project is to reduce recyclable contamination and human sorting errors on university campuses "
        "and public indoor spaces through a self-contained, physical automated sorting dustbin. Unlike mobile apps that merely tell a "
        "user which bin to choose, a physical bin that detects, classifies, aligns the correct internal compartment, and opens its "
        "intake flap automatically removes user hesitation and enforces consistent segregation."
    )
    add_para(
        doc,
        "A second, equally important engineering motivation comes from applied industry experience with production AI vision platforms. "
        "In real-world industrial vision deployments, accuracy on clean laboratory images is rarely sufficient on its own: systems must "
        "operate within tight latency and compute budgets on edge hardware, handle unfamiliar or partially occluded items gracefully, "
        "and allow operators to update recognition rules when new product packaging appears. Rather than treating waste classification "
        "as a purely theoretical academic exercise, this project applies practical discriminative gating, vector similarity indexing "
        "(Qdrant), and lightweight edge object detection directly to drive a tangible mechanical sorting bin—while keeping disposal "
        "guidance decoupled from model class labels so local campus or municipal recycling rules can be updated without retraining."
    )

    add_sec_heading(doc, "1.3 Problem Statement", level=2)
    add_para(
        doc,
        "Manual source separation fails due to user confusion and lack of immediate feedback, while existing prototype smart bins "
        "suffer from three critical technical limitations that restrict real-world deployment:"
    )
    add_bullet(
        doc,
        "1. Absence of Contamination-Safe Confidence Gating in Actuated Bins: ",
        "Most deep-learning smart bin prototypes blindly route every prediction to a recyclable compartment based solely on the "
        "argmax class output [14]. When presented with unfamiliar objects, poor lighting, or multi-item clutter, a forced closed-set "
        "prediction misroutes non-recyclables into clean plastic, paper, or metal compartments, causing costly batch contamination."
    )
    add_bullet(
        doc,
        "2. Domain Shift Between Clean Benchmarks and Real Bin Cameras: ",
        "Models trained solely on uniform-background benchmarks such as TrashNet [11] degrade sharply under cluttered scenes, "
        "specular reflections, crushed containers, or shadows inside a real physical intake bay [8], [12]."
    )
    add_bullet(
        doc,
        "3. Rigid Retraining Overhead and Coupled Disposal Rules: ",
        "Standard supervised CNN classifiers hardcode a fixed set of categories. Introducing a new campus container type or adapting "
        "to regional recycling rules requires collecting large labeled datasets and retraining weights from scratch, rather than "
        "updating a local vector reference index or configuration table [2], [9]."
    )
    add_para(
        doc,
        "Therefore, there is a clear need to design and build an integrated physical smart waste sorting bin that combines enclosed, "
        "controlled camera sensing and a motorized five-compartment rotary carousel with a low-latency, confidence-gated edge vision "
        "pipeline capable of abstaining safely into a dedicated fallback compartment whenever uncertainty or clutter is detected."
    )

    add_sec_heading(doc, "1.4 Research Questions", level=2)
    add_para(
        doc,
        "To guide the engineering design and next-semester empirical validation of the physical smart sorting bin, this project "
        "investigates one primary research question and two supporting operational questions:"
    )
    add_callout(
        doc,
        "Primary Research Question (RQ1):",
        "How effectively can a camera-equipped, five-compartment motorized smart waste bin achieve accurate real-time source "
        "segregation while minimizing recyclable stream contamination through confidence-gated vision and safe fallback routing?",
    )
    add_bullet(
        doc,
        "Supporting Question (RQ2 — Vision Brain Selection for Edge Actuation): ",
        "Among a lightweight CNN baseline (MobileNetV3), a JEV discriminative decision model, YOLO foreground detection, Qdrant "
        "vector similarity matching, and a lightweight VLM fallback, which vision architecture provides the best trade-off between "
        "per-class F1, accepted-error versus rejection rate, and edge inference latency under single-board computer constraints?"
    )
    add_bullet(
        doc,
        "Supporting Question (RQ3 — Robustness & Local Rules Decoupling): ",
        "How reliably does the proposed system handle cluttered scenes and unfamiliar objects (via TACO and live camera trials) "
        "while preserving modular mapping between detected material classes and locally configurable disposal compartments?"
    )

    add_sec_heading(doc, "1.5 Aim and Objectives", level=2)
    add_para(
        doc,
        "The overall aim of this project is to design, implement (in the Major Project), and validate an automated, camera-guided "
        "five-compartment physical smart waste sorting dustbin powered by a confidence-gated edge vision pipeline and supported by a "
        "real-time monitoring dashboard."
    )
    add_para(doc, "To achieve this aim, five measurable objectives are defined:", space_after=4)
    add_bullet(
        doc,
        "Objective 1 (Physical Bin & Mechatronic Architecture): ",
        "Design an enclosed top-intake camera inspection bay with diffused LED illumination, proximity trigger, servo-actuated intake "
        "flap, and a stepper-driven five-compartment rotary carousel (Plastic at 0°, Paper/Cardboard at 72°, Metal at 144°, Glass at "
        "216°, and General/Uncertain Fallback at 288°)."
    )
    add_bullet(
        doc,
        "Objective 2 (Dataset Curation & Leakage-Free Preparation): ",
        "Harmonize public datasets—TrashNet (2,527 images), TACO (cluttered scenes), and RealWaste—with a custom bin-camera dataset "
        "to be captured next semester using stratified, leakage-free splits mapped to the five physical compartments."
    )
    add_bullet(
        doc,
        "Objective 3 (Edge Vision Selection & Confidence Gating): ",
        "Develop and systematically evaluate candidate vision pipelines—MobileNetV3 baseline, JEV discriminative decision model, "
        "YOLOv8n/11n foreground localization, Qdrant vector similarity search, and optional VLM fallback—to select the optimal edge "
        "engine governed by confidence and top-1/top-2 margin thresholds."
    )
    add_bullet(
        doc,
        "Objective 4 (Decoupled Disposal Rules & Monitoring Dashboard): ",
        "Implement a configurable local disposal-guidance table separating visual material predictions from physical bin slots, "
        "paired with a companion web dashboard displaying fill levels, sorting logs, and flagged uncertain items."
    )
    add_bullet(
        doc,
        "Objective 5 (End-to-End Physical Hardware Validation): ",
        "Assemble and test the physical smart bin next semester, evaluating per-class F1, accepted-error vs. rejection trade-offs, "
        "end-to-end actuation latency, cluttered/unfamiliar rejection reliability, and live physical drop-test sorting accuracy."
    )

    add_sec_heading(doc, "1.6 Scope", level=2)
    add_para(
        doc,
        "This project focuses on indoor, dry-to-lightly-soiled single-item campus waste segregation across five physical compartments: "
        "(1) Plastic, (2) Paper/Cardboard, (3) Metal, (4) Glass, and (5) General/Uncertain Fallback. Users present one item at a time "
        "into the enclosed inspection bay; if multiple overlapping items or low-confidence predictions are detected, the system either "
        "requests a single re-presentation or routes the item safely into Slot 5 rather than attempting multi-arm robotic picking."
    )
    add_para(
        doc,
        "In strict accordance with the CSE Project Studio Minor-to-Major progression, this Minor Project semester delivers the "
        "research synopsis (Chapters 1–3), verified IEEE bibliography, system architecture, hardware/software specifications, and a "
        "software-only feasibility sanity check verifying core vision and control logic on CPU. Procurement of the physical camera "
        "module, 3D-printed/fabricated rotary drum chassis, ESP32 motor electronics, custom bin-camera data collection, full model "
        "training, and live physical sorting tests are scoped explicitly to next semester's Major Project."
    )

    # =========================================================================
    # CHAPTER 2: LITERATURE REVIEW AND RESEARCH GAP
    # =========================================================================
    add_chapter_heading(doc, "Chapter 2", "Chapter 2: Literature Review and Research Gap", page_break=True)

    add_sec_heading(doc, "2.1 Review Overview and Q1 Verification Protocol", level=2)
    add_para(
        doc,
        "A structured literature search was conducted across IEEE Xplore, ScienceDirect (Elsevier), SpringerLink, and MDPI using "
        "targeted query combinations including \"smart waste sorting\" AND \"deep learning\", \"waste classification\" AND "
        "(\"YOLO\" OR \"vision-language\" OR \"embedding\"), and \"automated waste segregation\" AND (\"TrashNet\" OR \"TACO\"). "
        "To satisfy the strict 36-month currency requirement (November 2023–December 2026), core comparative evidence was drawn from "
        "ten peer-reviewed journal articles published in 2024–2025 [1]–[10]. Every core journal's quartile ranking was independently "
        "checked using the SCImago Journal & Country Rank (SJR) portal (https://www.scimagojr.com/, 2024/2025 release data, verified "
        "December 2026), confirming Q1 standing in each journal's relevant engineering, AI, or waste-management category."
    )
    add_para(
        doc,
        "In addition to the ten Q1 core studies [1]–[10], three foundational dataset sources—TrashNet [11], TACO [12], and RealWaste "
        "[13]—and one recent 2025 physical segregation apparatus study published in The Journal of Supercomputing (SJR Q2) [14] are "
        "included strictly as supporting dataset and hardware-context references."
    )

    add_sec_heading(doc, "2.2 Thematic Literature Review", level=2)

    add_sec_heading(doc, "2.2.1 Theme 1: Object Detection and Segmentation in Cluttered Waste Streams", level=3)
    add_para(
        doc,
        "Real-world waste streams rarely resemble isolated, studio-lit photographs. Zhao et al. [1] addressed multi-target detection "
        "in complex recycling environments using an improved YOLOX-S architecture, demonstrating that anchor-free single-stage detectors "
        "can balance bounding-box localization accuracy and frame rate when multiple objects overlap. Similarly, Ranjbar et al. [3] "
        "proposed a real-time plastic waste segmentation framework targeting sustainable resource recovery, emphasizing pixel-level "
        "delineation for automated sorting machinery. Extending industrial applicability, Yudin et al. [5] introduced the WaRP dataset "
        "(over 10,000 conveyor images across 28 recyclable categories) and combined hierarchical detection with weakly supervised "
        "segmentation to separate densely packed items without expensive pixel-mask annotations."
    )
    add_para(
        doc,
        "However, studies evaluating detectors on heavily cluttered, real-world collection scenes reveal sharp accuracy drops relative "
        "to clean benchmarks. Mewada et al. [8] investigated contamination detection in crowded recycling truck hoppers using Faster "
        "R-CNN, Cascade R-CNN, Mask R-CNN, RetinaNet, and YOLOv8 variants; even with transfer learning boosting YOLOv8-x mAP from "
        "0.395 (from scratch) to 0.463, cluttered overlapping waste remained highly challenging. Sirimewan et al. [6] observed similar "
        "challenges for construction, renovation, and demolition waste \"in-the-wild,\" noting that occlusion, dust, and variable "
        "lighting degrade generalization. Collectively, these studies confirm that physical smart bins benefit from two complementary "
        "mitigations: (1) an enclosed inspection bay with controlled LED lighting to avoid extreme \"in-the-wild\" shadows, and (2) "
        "lightweight YOLO foreground localization to detect whether multiple objects are present before triggering actuation."
    )

    add_sec_heading(doc, "2.2.2 Theme 2: Representation Learning, Model Fusion, and Dynamic Adaptation", level=3)
    add_para(
        doc,
        "To improve classification reliability across visually similar materials (such as clear PET bottles versus glass jars or "
        "deformed aluminum cans), recent Q1 studies explore multi-stream representation learning, model fusion, and continual/zero-shot "
        "adaptation. Sayem et al. [7] evaluated a dual-stream feature aggregation network alongside a GELAN-E detector on 10,406 images "
        "spanning 28 recyclable classes, achieving 83.11% classification accuracy and 63% mAP@50. Abdulkareem et al. [4] introduced a "
        "manifold intelligent decision system that fuses and benchmarks multiple deep waste-sorting backbones through multi-criteria "
        "decision analysis, confirming that combining complementary feature representations reduces single-model bias. Nezerka et al. "
        "[10] further compared end-to-end CNNs against engineered visual feature extraction for waste fragments, illustrating the "
        "trade-off between compact discriminative feature heads and deep convolutional capacity."
    )
    add_para(
        doc,
        "A key practical limitation of standard supervised classifiers is adaptability to new packaging streams. Shami et al. [2] "
        "addressed privacy-preserving adaptation across recycling facilities via Federated Continual Learning (FCL) on six industrial "
        "plastic types, reporting 83.68% overall accuracy (74.8%–99.8% per class) without centralizing proprietary images. Taking "
        "adaptability further toward open-vocabulary recognition, Mewada et al. [9] evaluated zero-shot vision-language models "
        "(OpenCLIP ViT-L/14-336 and OWL-ViT) on TrashNet without task-specific training, obtaining 76.30% zero-shot accuracy. While "
        "zero-shot VLMs trail fine-tuned CNNs on fixed classes and impose higher compute cost, their embedding space inspires a hybrid "
        "edge strategy: using fast discriminative scoring or Qdrant vector similarity matching against local reference prototypes for "
        "everyday items, while reserving VLM reasoning or safe rejection for ambiguous edge cases."
    )

    add_sec_heading(doc, "2.2.3 Theme 3: Hardware-Integrated Smart Bins and Physical Sorting Apparatus", level=3)
    add_para(
        doc,
        "Relatively few recent journal papers bridge deep computer vision all the way to closed-loop physical mechanical sorting. "
        "As a relevant supporting apparatus study, Almtireen et al. [14] coupled a two-phase CNN and YOLOv8 vision pipeline with a "
        "Programmable Logic Controller (PLC) on a sorting apparatus handling plastic, metal, and paper, achieving 90% precision, "
        "80% recall, 86% mAP@50, and per-class sorting accuracies of 91% (plastic bottles), 88% (metal cans), and 75% (paper). "
        "Similarly, industrial conveyor studies [1], [3], [5] rely on high-power PLCs or overhead gantries unsuitable for compact, "
        "low-cost campus dustbins. Compact consumer/campus smart bins require low-cost microcontrollers (such as ESP32) paired with "
        "single-board edge computers (Raspberry Pi 5 or Jetson), a single-actuator multi-slot rotary carousel rather than multi-arm "
        "robotics, and strict fail-safe gating so uncertain predictions do not trigger mechanical mis-sorts."
    )

    add_sec_heading(doc, "2.2.4 Theme 4: Benchmark Datasets, Evaluation Metrics, and Deployment Gaps", level=3)
    add_para(
        doc,
        "Across the reviewed literature, TrashNet [11] (2,527 single-object images across six classes on uniform white backgrounds) "
        "remains the universal starting benchmark [9], while TACO [12] and RealWaste [13] introduce natural clutter, occlusion, and "
        "real-world material diversity. Critically, however, overall classification accuracy on balanced or uniform-background test "
        "sets obscures two failure modes vital for physical smart bins: (1) per-class F1 collapse on visually ambiguous materials "
        "(such as paper versus thin cardboard, or transparent plastic versus glass [14]), and (2) unmeasured contamination risk "
        "when an out-of-distribution object enters the bin. Evaluating accepted-error versus rejection rate alongside per-class F1 and "
        "end-to-end hardware cycle latency is therefore essential for realistic smart-bin assessment."
    )

    add_sec_heading(doc, "2.3 Literature Comparison Matrix and Q1 Evidence", level=2)
    q1_rows = [
        ["[1] Zhao et al. (2024)", "Waste Management", "SJR 2024/2025", "Waste Mgmt. & Disposal", "Q1 (SJR ~1.46–1.59)"],
        ["[2] Shami et al. (2025)", "Waste Management", "SJR 2024/2025", "Waste Mgmt. & Disposal", "Q1 (SJR ~1.46–1.59)"],
        ["[3] Ranjbar et al. (2025)", "Resources, Conservation & Recycling", "SJR 2024/2025", "Waste Mgmt. & Disposal", "Q1 (SJR ~2.54–2.63)"],
        ["[4] Abdulkareem et al. (2024)", "Eng. Appl. of Artif. Intell.", "SJR 2024/2025", "Artificial Intelligence", "Q1 (SJR ~1.65–1.78)"],
        ["[5] Yudin et al. (2024)", "Eng. Appl. of Artif. Intell.", "SJR 2024/2025", "Artificial Intelligence", "Q1 (SJR ~1.65–1.78)"],
        ["[6] Sirimewan et al. (2024)", "J. Environmental Management", "SJR 2024/2025", "Waste Mgmt. / Env. Eng.", "Q1 (SJR ~1.83–1.92)"],
        ["[7] Sayem et al. (2025)", "Neural Computing & Applications", "SJR 2024/2025", "Artificial Intelligence / SW", "Q1 (SJR ~1.01–1.07)"],
        ["[8] Mewada et al. (2024)", "IEEE Access", "SJR 2024/2025", "Computer Science (misc.)", "Q1 (SJR ~0.85–0.88)"],
        ["[9] Mewada et al. (2025)", "Recycling (MDPI)", "SJR 2024/2025", "Materials Science (misc.)", "Q1 (SJR ~0.96)"],
        ["[10] Nezerka et al. (2024)", "Expert Systems with Applications", "SJR 2024/2025", "Artificial Intelligence", "Q1 (SJR ~1.65+)"],
        ["[14] Almtireen et al. (2025)*", "The Journal of Supercomputing", "SJR 2024/2025", "CS / Hardware & Arch.", "Q2 (Supporting Apparatus)"],
    ]
    add_styled_table(
        doc,
        headers=["Study", "Journal", "Ranking System", "Relevant Category", "Quartile & Status"],
        rows=q1_rows,
        col_widths=[1.45, 1.65, 1.0, 1.25, 1.15],
        caption="Table 2.1: SCImago/SJR Journal Quartile Verification Evidence (Checked December 2026, scimagojr.com). *Supporting Q2 physical-apparatus study.",
        font_size=8.3,
    )

    lit_rows = [
        ["[1] Zhao et al., 2024", "Complex multi-target waste scenes", "Improved YOLOX-S detector", "mAP, precision, recall, FPS", "No physical bin actuation or confidence-abstention slot"],
        ["[2] Shami et al., 2025", "Industrial 6-class plastic stream", "Federated Continual Learning", "83.68% acc (74.8–99.8% cls)", "Plastic-only scope; no multi-material bin mechanics"],
        ["[3] Ranjbar et al., 2025", "Construction plastic waste streams", "Real-time pixel segmentation", "Real-time mAP & IoU", "Heavy segmentation; single broad material domain"],
        ["[4] Abdulkareem et al., 2024", "Benchmark waste image datasets", "Manifold multi-model fusion", "Acc, P, R, F1 + MCDA", "Offline ensemble complexity; lacks edge latency/hardware"],
        ["[5] Yudin et al., 2024", "WaRP (>10k imgs, 28 classes)", "Hierarchical det. + weak seg.", "Box mAP & seg. scores", "Industrial conveyor focus; not standalone smart dustbin"],
        ["[6] Sirimewan et al., 2024", "In-the-wild CRD waste images", "Deep CNNs in wild scenes", "Detection & classification", "Shows severe domain shift without controlled lighting"],
        ["[7] Sayem et al., 2025", "10,406 images, 28 classes", "Dual-stream net + GELAN-E", "83.11% cls acc; 63% mAP@50", "Still struggles on fine inter-class confusion without gate"],
        ["[8] Mewada et al., 2024", "Cluttered truck hopper waste", "YOLOv8-x + transfer learning", "mAP 0.395 -> 0.463", "Low mAP in extreme clutter; shows need for clean intake"],
        ["[9] Mewada et al., 2025", "TrashNet (6 classes, 2,527 imgs)", "OpenCLIP / OWL-ViT zero-shot", "76.30% avg zero-shot acc", "Lower accuracy than tuned edge models; higher compute"],
        ["[10] Nezerka et al., 2024", "Waste fragment images", "CNN vs. engineered features", "Classification comparison", "Narrow fragment domain; no dynamic vector updates"],
        ["[14] Almtireen et al., 2025*", "Custom (plastic, metal, paper)", "YOLOv8 + 2-phase CNN + PLC", "90% P, 80% R, 86% mAP@50", "3 classes only; PLC hardware; no rejection fallback slot"],
    ]
    add_styled_table(
        doc,
        headers=["Paper (Year)", "Dataset", "Core Method", "Reported Metrics / Findings", "Key Limitations Relevant to Our Bin"],
        rows=lit_rows,
        col_widths=[1.15, 1.25, 1.30, 1.35, 1.45],
        caption="Table 2.2: Thematic Literature Comparison Matrix of Reviewed 2024–2025 Studies.",
        font_size=8.2,
    )

    add_sec_heading(doc, "2.4 Research Gap and Proposed Project Response", level=2)
    add_para(
        doc,
        "Cross-examining Tables 2.1 and 2.2 reveals four concrete research and engineering gaps between published waste-vision models "
        "and deployable physical source-sorting dustbins:"
    )
    add_bullet(
        doc,
        "Gap 1 (Vision-Only Studies vs. Closed-Loop Physical Actuation): ",
        "Nine of the ten Q1 studies [1]–[10] evaluate offline vision models on static datasets without integrating camera lighting, "
        "intake-bay containment, or multi-compartment physical sorting actuation, while the PLC apparatus [14] covers only three "
        "recyclable classes without a fallback compartment."
    )
    add_bullet(
        doc,
        "Gap 2 (Absence of Confidence-Gated Abstention to Prevent Contamination): ",
        "Existing bin prototypes force an argmax decision on every frame, risking recyclable contamination when clutter [8] or "
        "ambiguous materials appear. None combine foreground clutter detection, discriminative margin gating, and a dedicated fifth "
        "uncertain/general compartment."
    )
    add_bullet(
        doc,
        "Gap 3 (Lack of Lightweight Dynamic Prototype Updating): ",
        "Supervised models struggle when new campus packaging appears, whereas zero-shot VLMs [9] trade away edge speed and accuracy. "
        "Integrating a local Qdrant vector similarity store allows new reference packaging embeddings to be added in seconds without "
        "full retraining."
    )
    add_bullet(
        doc,
        "Gap 4 (Coupled Model Labels vs. Local Disposal Policies): ",
        "Hardcoding bin destinations inside neural network outputs prevents adapting to local municipal rules. Decoupling material "
        "classification from a configurable local disposal-rules table makes the physical bin portable across jurisdictions."
    )
    add_para(
        doc,
        "Proposed Response: Our project directly addresses all four gaps by building a five-compartment physical smart bin driven by an "
        "enclosed LED-lit camera bay, a systematic Major Project edge-brain selection (comparing MobileNetV3, JEV discriminative "
        "decision logic, YOLOv8n/11n, Qdrant vector matching, and VLM fallback), strict confidence/margin gating with Slot-5 fallback, "
        "and a decoupled local disposal table paired with a monitoring dashboard."
    )

    # =========================================================================
    # CHAPTER 3: PROPOSED METHODOLOGY
    # =========================================================================
    add_chapter_heading(doc, "Chapter 3", "Chapter 3: Proposed Methodology", page_break=True)

    add_sec_heading(doc, "3.1 Methodology Overview", level=2)
    add_para(
        doc,
        "The proposed methodology follows a staged, reproducible hardware-software engineering plan to be executed next semester in "
        "the Major Project. First, public benchmark datasets and locally captured bin-camera images will be curated and harmonized "
        "into a five-compartment schema under leakage-free splits. Second, candidate edge vision engines—a baseline lightweight CNN, "
        "a JEV discriminative decision model, YOLO foreground detection, Qdrant vector similarity matching, and an optional lightweight "
        "VLM fallback—will be trained and benchmarked under identical hardware constraints to select the optimal real-time brain for "
        "the physical bin. Third, the selected pipeline will be deployed onto an edge compute unit coupled via serial/UART to an "
        "ESP32 actuator controller driving a five-compartment rotary carousel and motorized intake flap. Finally, a companion web "
        "dashboard will expose fill levels, sorting logs, uncertain-item queues, and editable local disposal rules."
    )
    add_callout(
        doc,
        "Minor Project Software Feasibility Sanity Check vs. Major Project Scope:",
        "In strict compliance with Minor Project rules, no full model training or physical camera/hardware results are claimed in this "
        "synopsis. However, to verify architectural feasibility before next semester's hardware procurement, a lightweight software-only "
        "PoC (poc/run_feasibility_test.py) was executed on CPU using synthetic test frames. It verified real YOLOv8n detection, "
        "MobileNetV3-Small embedding extraction, real Qdrant in-memory vector search, JEV discriminative margin gating, and simulated "
        "5-slot carousel actuation (mean vision pipeline latency: "
        f"{lat['avg_total_software_pipeline_ms']:.2f} ms). Camera acquisition, physical bin construction, and real waste dataset evaluation "
        "will begin in Week 1 of the Major Project.",
        bg_hex=HEX_AMBER_BG,
        border_hex="B45309",
    )

    add_sec_heading(doc, "3.2 Dataset and Data Preparation", level=2)
    add_para(
        doc,
        "To ensure both clean single-item accuracy and robustness to real-world clutter, four complementary data sources will be used "
        "in the Major Project: (1) TrashNet [11] (2,527 RGB images across six classes: plastic, paper, cardboard, metal, glass, trash) "
        "as the primary baseline benchmark; (2) TACO [12] (1,500+ annotated cluttered litter images in natural scenes) to evaluate "
        "multi-object clutter rejection and background invariance; (3) RealWaste [13] (4,752 real-world landfill/recycling facility "
        "images across nine material classes) to test weathered and deformed items; and (4) a Custom Bin-Camera Dataset (minimum 500 "
        "labeled frames across all five slots plus unfamiliar objects) captured directly inside our physical enclosed LED-lit intake "
        "bay next semester."
    )
    map_rows = [
        ["Slot 1", "Plastic", "0°", "plastic (482 imgs)", "Clean PET bottles, rigid plastic cups & containers"],
        ["Slot 2", "Paper / Cardboard", "72°", "paper (594) + cardboard (403)", "Dry office sheets, flyers, flattened packaging"],
        ["Slot 3", "Metal", "144°", "metal (410 imgs)", "Aluminum beverage cans, clean tin food cans"],
        ["Slot 4", "Glass", "216°", "glass (501 imgs)", "Intact glass bottles and jars"],
        ["Slot 5", "General / Uncertain", "288°", "trash (137) + Low-Conf Rejects", "Non-recyclable residue, soiled/mixed items & uncertain gate rejections"],
    ]
    add_styled_table(
        doc,
        headers=["Physical Slot", "Bin Compartment", "Carousel Angle", "TrashNet Mapping (2,527 imgs)", "Local Disposal Guidance Rule"],
        rows=map_rows,
        col_widths=[0.75, 1.25, 0.90, 1.65, 1.95],
        caption="Table 3.1: Five-Compartment Rotary Mapping and Decoupled Local Disposal Rules Table.",
        font_size=8.6,
    )
    add_para(
        doc,
        "Data Preparation and Leakage Prevention: All datasets will undergo stratified 70% training, 15% validation, and 15% held-out "
        "test splitting prior to any augmentation or prototype indexing, preventing near-duplicate frame leakage. Standard preprocessing "
        "will resize classifier crops to 224x224 (320x320 or 640x640 for YOLO), normalize RGB channels, and apply training-only "
        "augmentations (horizontal/vertical flips, +/-20° rotation, brightness/contrast jitter simulating LED bay variation, and "
        "synthetic partial occlusion). Class imbalance—notably TrashNet's smaller trash class (137 images) versus paper (594 images)—"
        "will be mitigated via class-weighted cross-entropy loss and controlled oversampling during training."
    )

    add_sec_heading(doc, "3.3 Physical Smart Bin Design and Vision Pipeline Approach", level=2)

    add_sec_heading(doc, "3.3.1 Mechatronic Hardware and 5-Compartment Carousel Mechanism", level=3)
    add_para(
        doc,
        "Physically, the smart bin will adopt a two-tier vertical cylindrical chassis (Figure 2). The upper tier forms an enclosed "
        "vision inspection bay fitted with an overhead wide-angle CSI/USB camera, a diffused white LED ring to stabilize illumination, "
        "an IR/ultrasonic item-presence trigger, and a bottom servo-actuated trapdoor intake flap. Keeping the inspection bay enclosed "
        "eliminates variable room shadows and prevents items from falling before classification completes. The lower tier houses a "
        "five-sector rotating drum mounted on a central shaft driven by a NEMA-17 stepper motor with a TMC2209 silent driver and a "
        "Hall-effect 0° homing sensor. Each compartment sits at exact 72° increments (0°, 72°, 144°, 216°, 288°) and carries an "
        "HC-SR04 ultrasonic sensor to monitor fill percentage. Upon receiving a target slot command over UART/serial from the edge "
        "compute unit, the ESP32 microcontroller computes the shortest angular path (maximum 144° rotation), aligns the target "
        "compartment beneath the drop chute, opens the servo flap for 650 ms to deposit the item, and closes the flap cleanly."
    )

    add_sec_heading(doc, "3.3.2 Vision Brain Selection and Confidence-Gated Decision Logic", level=3)
    add_para(
        doc,
        "To ensure high sorting accuracy under edge compute constraints without sacrificing adaptability, our Major Project will "
        "implement and benchmark four vision components against a standard lightweight CNN baseline:"
    )
    add_bullet(
        doc,
        "Baseline Classifier (MobileNetV3-Small): ",
        "Fine-tuned via transfer learning on TrashNet/RealWaste as the standard closed-set baseline specified in the project guide."
    )
    add_bullet(
        doc,
        "Foreground Localization & Clutter Check (YOLOv8n / YOLO11n): ",
        "Detects item bounding boxes in ~20 ms on edge hardware, crops the primary foreground object to suppress background noise, "
        "and counts detected objects so multi-item clutter automatically triggers a user re-present prompt rather than a mis-sort."
    )
    add_bullet(
        doc,
        "JEV Discriminative Decision Model: ",
        "Applies a calibrated discriminative scoring head over extracted visual features (incorporating workplace AI-vision domain "
        "design) to output class probabilities alongside an explicit top-1 minus top-2 separation margin."
    )
    add_bullet(
        doc,
        "Qdrant Vector Similarity Engine: ",
        "Stores 576-d (or CLIP/DINOv2) L2-normalized reference embeddings of local waste items inside a local Qdrant cosine index, "
        "allowing rapid k-NN retrieval (< 2 ms) and zero-retraining updates when new campus packaging is added."
    )
    add_bullet(
        doc,
        "Optional Lightweight VLM Fallback (OpenCLIP / SmolVLM): ",
        "Invoked selectively only when fast discriminative/Qdrant paths produce low confidence, providing zero-shot semantic disambiguation "
        "before deciding whether to sort or abstain."
    )
    add_para(
        doc,
        "Confidence-Gated Actuation Rule: As illustrated in Figure 4, an automatic recyclable sort (Slots 1–4) is permitted ONLY when "
        "three conditions hold simultaneously: (a) YOLO confirms a single non-cluttered foreground item, (b) top-1 confidence >= tau "
        "(calibrated threshold, e.g., 0.65), and (c) top-1 minus top-2 margin >= delta (e.g., 0.10). If any condition fails on the first "
        "attempt, the bin flashes an amber LED/UI prompt asking the user to reposition the item (1 retry max). If uncertainty persists, "
        "the controller safely routes the item to Slot 5 (General/Uncertain at 288°) and logs the frame for human review."
    )

    add_sec_heading(doc, "3.3.3 Initial Software Feasibility Check (Minor Project PoC)", level=3)
    add_para(
        doc,
        "To verify software integration ahead of next semester's hardware purchase, a self-contained PoC (poc/run_feasibility_test.py) "
        "was run on local CPU over six synthetic test fixtures (one per compartment plus an ambiguous mixed frame). Every software "
        "module executed end-to-end with zero errors: YOLOv8n averaged "
        f"{lat['avg_yolov8n_cpu_ms']:.2f} ms/frame, MobileNetV3-Small embedding extraction averaged "
        f"{lat['avg_mobilenetv3_embedding_cpu_ms']:.2f} ms, Qdrant in-memory cosine search (10 indexed reference vectors) averaged "
        f"{lat['avg_qdrant_inmemory_knn_ms']:.2f} ms, and the JEV discriminative gate averaged "
        f"{lat['avg_jev_discriminative_gate_ms']:.2f} ms—totaling {lat['avg_total_software_pipeline_ms']:.2f} ms per frame. The "
        "ambiguous frame was cleanly rejected by the margin gate and routed to Slot 5 (288°). Because these measurements used synthetic "
        "fixtures to verify latency and control flow, they are reported strictly as a feasibility sanity check rather than trained accuracy."
    )

    add_sec_heading(doc, "3.4 System Architecture", level=2)
    add_para(
        doc,
        "Figures 1, 2, and 4 depict the complete software, physical-mechanical, and decision-control architecture of the smart bin. "
        "Figure 1 separates offline model preparation and Qdrant prototype indexing from the real-time online loop running on the bin's "
        "edge processor and ESP32 microcontroller. Figure 2 details the vertical two-tier physical enclosure and 72° rotary drum "
        "geometry, while Figure 4 traces the step-by-step confidence-gating state machine."
    )
    add_figure(
        doc,
        ASSETS / "fig1_system_architecture.png",
        "Figure 1: End-to-End Smart Waste Sorting Bin System Architecture (Offline Training/Indexing vs. Online Edge Sorting & Actuation).",
        width_in=6.45,
    )
    add_figure(
        doc,
        ASSETS / "fig2_mechanical_bin_layout.png",
        "Figure 2: Physical Smart Dustbin Mechanical Cross-Section and Top-Down 5-Compartment Rotary Carousel (72° Indexing).",
        width_in=6.45,
    )
    add_figure(
        doc,
        ASSETS / "fig4_decision_flow.png",
        "Figure 3 (Decision Flow): Confidence-Gated Vision and Actuation Pipeline Preventing Recyclable Stream Contamination.",
        width_in=6.45,
    )

    add_sec_heading(doc, "3.5 Tools, Hardware, and Technologies", level=2)
    sw_rows = [
        ["Python 3.10+ & PyTorch", "Core ML training, model export (ONNX/NCNN), and edge inference runtime"],
        ["Ultralytics YOLOv8n / YOLO11n", "Real-time foreground object localization and multi-object clutter detection"],
        ["TorchVision (MobileNetV3-Small)", "Baseline classifier and 576-d visual embedding extractor"],
        ["Qdrant Vector Database", "Local cosine-similarity vector store for updatable waste prototype retrieval"],
        ["OpenCLIP / SmolVLM (Optional)", "Lightweight zero-shot / VLM fallback for escalated ambiguous items"],
        ["FastAPI + React / Streamlit", "Companion monitoring dashboard, fill-level alerts, and local disposal rules editor"],
        ["PlatformIO / Arduino C++", "ESP32 firmware for NEMA-17 stepper indexing, Hall homing, servo flap, and ultrasonics"],
        ["GitHub & Zotero (IEEE)", "Version-controlled reproducibility and verified reference management (references.bib)"],
    ]
    add_styled_table(
        doc,
        headers=["Software / Tool", "Purpose in System"],
        rows=sw_rows,
        col_widths=[2.3, 4.2],
        caption="Table 3.2: Software Stack and Engineering Tooling.",
        font_size=9.0,
    )

    hw_rows = [
        ["Raspberry Pi 5 (8 GB) or Jetson Orin Nano", "Edge vision compute running YOLO, discriminative/Qdrant inference, and dashboard API"],
        ["Wide-Angle CSI / USB Camera + Diffused LED Ring", "Captures stabilized frames inside the enclosed top inspection bay"],
        ["ESP32 Microcontroller + UART Bridge", "Real-time deterministic actuator control and ultrasonic telemetry acquisition"],
        ["NEMA-17 Stepper + TMC2209 Driver + Hall Sensor", "Silent, precise 72° rotary drum indexing with 0° home-position calibration"],
        ["High-Torque MG996R Servo Motor", "Actuates the intake trapdoor/flap after carousel alignment confirmation"],
        ["IR Break-Beam + 5x HC-SR04 Ultrasonic Sensors", "Triggers item capture on entry and measures fill levels across all 5 slots"],
        ["3D-Printed / Laser-Cut Acrylic 5-Slot Drum Chassis", "Physical housing, intake shroud, bearings, and 12V/5V buck-regulated power"],
    ]
    add_styled_table(
        doc,
        headers=["Planned Hardware Component (Major Project)", "Physical Role in Smart Dustbin"],
        rows=hw_rows,
        col_widths=[2.5, 4.0],
        caption="Table 3.3: Planned Major Project Physical Hardware Bill of Materials.",
        font_size=9.0,
    )

    add_sec_heading(doc, "3.6 Experimental Design and Performance Measures", level=2)
    add_para(
        doc,
        "In next semester's Major Project, all vision candidates (MobileNetV3 baseline, JEV discriminative model, YOLOv8n/11n, Qdrant "
        "vector matching, and VLM fallback) will be evaluated under identical stratified splits and edge hardware conditions to avoid "
        "unfair cross-dataset comparisons. Ablation experiments will sweep confidence threshold tau (0.50–0.85) and margin threshold "
        "delta (0.05–0.20) to plot the accepted-error versus rejection-rate trade-off curve. Stress tests will additionally evaluate "
        "cluttered multi-item frames (TACO), unfamiliar out-of-distribution items, and 150+ live physical drop trials inside the assembled "
        "bin to measure mechanical alignment reliability and end-to-end sorting cycle time."
    )
    metric_rows = [
        ["Per-Class F1 & Macro-F1", "2*P*R / (P+R) per compartment", "Detects confusion between visually similar classes (e.g., plastic vs. glass)"],
        ["Confusion Matrix", "5x5 predicted vs. true slot matrix", "Pinpoints exact cross-contamination paths across physical compartments"],
        ["Accepted-Error vs. Rejection Rate", "Error on auto-sorted items vs. % sent to Slot 5", "Measures contamination prevention gained by confidence/margin gating"],
        ["Edge Vision & Cycle Latency (ms / s)", "Capture + inference + stepper + flap duration", "Verifies responsive < 2.5 s total user wait time on edge hardware"],
        ["Live Physical Sorting Accuracy (%)", "Correct physical slot drops / total live trials", "Validates camera lighting, mechanical alignment, and flap timing end-to-end"],
    ]
    add_styled_table(
        doc,
        headers=["Performance Measure", "Definition", "Why It Fits the Physical Smart Bin"],
        rows=metric_rows,
        col_widths=[1.85, 2.05, 2.60],
        caption="Table 3.4: Planned Major Project Evaluation Metrics and Justification.",
        font_size=8.8,
    )

    add_sec_heading(doc, "3.7 Next-Semester Implementation Timeline", level=2)
    add_para(
        doc,
        "Figure 3 and Table 3.5 outline the 16-week Major Project schedule transitioning from hardware procurement and dataset "
        "collection through physical assembly, systematic benchmarking, companion dashboard completion, GitHub publication, final "
        "thesis completion (Chapters 1–5), and conference paper drafting."
    )
    add_figure(
        doc,
        ASSETS / "fig3_gantt_timeline.png",
        "Figure 4 (Timeline): 16-Week Major Project Implementation and Thesis Delivery Schedule.",
        width_in=6.45,
    )
    time_rows = [
        ["Weeks 1–3", "Hardware & Camera Procurement + CAD", "Order RPi/Jetson, camera, ESP32, NEMA-17, sensors; finalize 5-slot drum CAD"],
        ["Weeks 2–5", "Dataset Prep & Custom Bin-Camera Capture", "Prepare TrashNet/TACO/RealWaste splits; capture 500+ enclosed-bay frames"],
        ["Weeks 4–8", "Vision Pipeline & Edge Model Selection", "Train MobileNetV3 baseline, JEV gate, YOLO, Qdrant index, VLM fallback; select winner"],
        ["Weeks 6–10", "Physical Assembly & Actuator Firmware", "Fabricate drum chassis, wire ESP32 stepper/servo/ultrasonics, integrate camera mount"],
        ["Weeks 9–12", "End-to-End Hardware & Clutter Testing", "Run tau/delta sweeps, clutter stress tests, and 150+ live physical drop trials"],
        ["Weeks 11–13", "Companion Dashboard & Disposal Rules UI", "Complete FastAPI + web UI for fill-level telemetry, logs, and local rules table"],
        ["Weeks 13–16", "GitHub Release, Thesis & Conference Paper", "Publish reproducible repo, write Chapters 4–5 & final abstract, draft conference paper"],
    ]
    add_styled_table(
        doc,
        headers=["Period", "Work Package", "Key Deliverables & Verification Milestones"],
        rows=time_rows,
        col_widths=[1.05, 2.05, 3.40],
        caption="Table 3.5: Next-Semester Major Project Milestones (Weeks 1–16).",
        font_size=8.6,
    )

    # =========================================================================
    # REFERENCES (IEEE Style)
    # =========================================================================
    add_chapter_heading(doc, "Bibliography", "References (IEEE Format)", page_break=True)
    add_para(
        doc,
        "All references below are verified against publisher metadata and SCImago/SJR records (2024–2026) and exported in BibTeX "
        "format in references.bib for direct import into Zotero, Mendeley, or EndNote.",
        space_before=0, space_after=8, italic=True, size=9.5, color=C_MUTED, align=WD_ALIGN_PARAGRAPH.LEFT
    )

    refs = [
        "[1] R. Zhao, Q. Zeng, L. Zhan, and D. Chen, \"Multi-target detection of waste composition in complex environments based on an improved YOLOX-S model,\" Waste Management, vol. 190, pp. 398–408, 2024, doi: 10.1016/j.wasman.2024.10.005.",
        "[2] S. Shami, J. Aberger, J. Pestana, B. Häcker, R. Sarc, and M. Krisper, \"Federated continual learning for vision-based plastic classification in recycling,\" Waste Management, vol. 205, Art. no. 114976, 2025, doi: 10.1016/j.wasman.2025.114976.",
        "[3] I. Ranjbar, Y. Ventikos, and M. Arashpour, \"Real-time plastic waste segmentation for sustainable resource recovery in construction,\" Resources, Conservation and Recycling, vol. 227, Art. no. 108719, 2025, doi: 10.1016/j.resconrec.2025.108719.",
        "[4] K. H. Abdulkareem et al., \"A manifold intelligent decision system for fusion and benchmarking of deep waste-sorting models,\" Engineering Applications of Artificial Intelligence, vol. 132, Art. no. 107926, 2024, doi: 10.1016/j.engappai.2024.107926.",
        "[5] D. Yudin et al., \"Hierarchical waste detection with weakly supervised segmentation in images from recycling plants,\" Engineering Applications of Artificial Intelligence, vol. 128, Art. no. 107542, 2024, doi: 10.1016/j.engappai.2023.107542.",
        "[6] D. Sirimewan, M. Bazli, S. Raman, S. R. Mohandes, A. F. Kineber, and M. Arashpour, \"Deep learning-based models for environmental management: Recognizing construction, renovation, and demolition waste in-the-wild,\" Journal of Environmental Management, vol. 351, Art. no. 119908, pp. 1–10, Feb. 2024, doi: 10.1016/j.jenvman.2023.119908.",
        "[7] F. R. Sayem et al., \"Enhancing waste sorting and recycling efficiency: robust deep learning-based approach for classification and detection,\" Neural Computing and Applications, vol. 37, no. 6, pp. 4567–4583, 2025, doi: 10.1007/s00521-024-10855-2.",
        "[8] D. Mewada et al., \"Contamination detection from highly cluttered waste scenes using computer vision,\" IEEE Access, vol. 12, pp. 129434–129446, 2024, doi: 10.1109/ACCESS.2024.3456469.",
        "[9] D. Mewada, E. M. Grua, C. Eising, P. Denny, P. Van de Ven, and A. Scanlan, \"Zero-shot learning for sustainable municipal waste classification,\" Recycling, vol. 10, no. 4, Art. no. 144, Jul. 2025, doi: 10.3390/recycling10040144.",
        "[10] V. Nežerka, T. Zbíral, and J. Trejbal, \"Machine-learning-assisted classification of construction and demolition waste fragments using computer vision: Convolution versus extraction of selected features,\" Expert Systems with Applications, vol. 238, Art. no. 121568, 2024, doi: 10.1016/j.eswa.2023.121568.",
        "[11] M. Yang and G. Thung, \"Classification of trash for recyclability status,\" CS229 Project Report, Stanford Univ., Stanford, CA, USA, 2016. [Online]. Available: https://github.com/garythung/trashnet",
        "[12] P. F. Proença and P. Simões, \"TACO: Trash annotations in context for litter detection,\" arXiv preprint arXiv:2003.06975, Mar. 2020.",
        "[13] S. Single, S. Iranmanesh, and R. Raad, \"RealWaste,\" UCI Machine Learning Repository, 2023, doi: 10.24432/C5SS4G.",
        "[14] N. Almtireen, A. A. Abuhejleh, M. Ryalat, H. Elmoaqet, and G. Al-refai, \"Deep transfer learning for sustainable waste management: Real-time waste segregation apparatus using a two-phase CNN framework,\" The Journal of Supercomputing, vol. 81, no. 15, Art. no. 1411, 2025, doi: 10.1007/s11227-025-07931-2.",
    ]
    for ref in refs:
        add_para(doc, ref, space_before=0, space_after=5, line_spacing=1.15, size=9.8,
                 color=C_SLATE, align=WD_ALIGN_PARAGRAPH.LEFT)

    doc.save(OUT_DOCX)
    print(f"Saved synopsis to {OUT_DOCX}")


if __name__ == "__main__":
    build_synopsis()
