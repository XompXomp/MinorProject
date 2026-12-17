"""Verify all Minor Project deliverables: PoC report, .bib, .docx, and .pptx."""
from __future__ import annotations

import json
import re
from pathlib import Path

from docx import Document
from pptx import Presentation

ROOT = Path(__file__).resolve().parent.parent
DOCX_PATH = ROOT / "Smart_Waste_Sorting_Bin_Minor_Project_Synopsis.docx"
PPTX_PATH = ROOT / "Smart_Waste_Sorting_Bin_Presentation.pptx"
BIB_PATH = ROOT / "references.bib"
POC_REPORT_PATH = ROOT / "poc" / "outputs" / "feasibility_report.json"


def verify_poc() -> None:
    data = json.loads(POC_REPORT_PATH.read_text(encoding="utf-8"))
    assert len(data["frames"]) == 6, f"Expected 6 frames, got {len(data['frames'])}"
    amb = [r for r in data["frames"] if r["query_id"] == "query_ambiguous_mixed"][0]
    assert amb["controller"]["gate_decision"]["action"] == "FALLBACK_SLOT_5"
    print("PoC report OK:", data["summary_latencies_ms"])


def verify_bib() -> None:
    text = BIB_PATH.read_text(encoding="utf-8")
    entries = re.findall(r"@\w+\{", text)
    assert len(entries) == 14, f"Expected 14 BibTeX entries, got {len(entries)}"
    print(f"references.bib OK: {len(entries)} entries")


def verify_docx() -> None:
    doc = Document(str(DOCX_PATH))
    full_text = "\n".join(p.text for p in doc.paragraphs)
    para_words = sum(len(p.text.split()) for p in doc.paragraphs)
    tbl_words = sum(len(c.text.split()) for t in doc.tables for r in t.rows for c in r.cells)
    total_words = para_words + tbl_words

    # Abstract word count
    abs_p = [p.text for p in doc.paragraphs if p.text.startswith("Improper point-of-disposal")][0]
    abs_words = len(abs_p.split())
    assert 150 <= abs_words <= 250, f"Abstract words {abs_words} outside 150-250"

    required_headings = [
        "Abstract",
        "Chapter 1: Introduction",
        "1.1 Background",
        "1.2 Motivation",
        "1.3 Problem Statement",
        "1.4 Research Questions",
        "1.5 Aim and Objectives",
        "1.6 Scope",
        "Chapter 2: Literature Review and Research Gap",
        "2.1 Review Overview and Q1 Verification Protocol",
        "2.2 Thematic Literature Review",
        "2.3 Literature Comparison Matrix and Q1 Evidence",
        "2.4 Research Gap and Proposed Project Response",
        "Chapter 3: Proposed Methodology",
        "3.1 Methodology Overview",
        "3.2 Dataset and Data Preparation",
        "3.3 Physical Smart Bin Design and Vision Pipeline Approach",
        "3.4 System Architecture",
        "3.5 Tools, Hardware, and Technologies",
        "3.6 Experimental Design and Performance Measures",
        "3.7 Next-Semester Implementation Timeline",
        "References (IEEE Format)",
    ]
    for h in required_headings:
        assert h in full_text, f"Missing heading in docx: {h}"

    # Verify citations [1]..[14] appear in body AND in References
    body_part, ref_part = full_text.split("References (IEEE Format)")
    for i in range(1, 15):
        tag = f"[{i}]"
        assert tag in body_part, f"Citation {tag} not cited in body text!"
        assert tag in ref_part, f"Reference {tag} missing from References!"

    inline_shapes = len(doc.inline_shapes)
    tables_count = len(doc.tables)
    assert inline_shapes == 4, f"Expected 4 embedded figures in docx, got {inline_shapes}"
    assert tables_count >= 5, f"Expected >= 5 tables in docx, got {tables_count}"
    print(
        f"DOCX OK: total_words={total_words} (para={para_words}, tbl={tbl_words}), "
        f"abstract_words={abs_words}, figures={inline_shapes}, tables={tables_count}, refs=[1]-[14] verified"
    )


def verify_pptx() -> None:
    prs = Presentation(str(PPTX_PATH))
    assert len(prs.slides) == 15, f"Expected 15 slides, got {len(prs.slides)}"
    max_w = prs.slide_width
    max_h = prs.slide_height
    pic_count = 0
    for idx, slide in enumerate(prs.slides, start=1):
        notes = slide.notes_slide.notes_text_frame.text.strip()
        assert len(notes) > 20, f"Slide {idx} missing speaker notes"
        has_text = any(s.has_text_frame and s.text_frame.text.strip() for s in slide.shapes)
        assert has_text, f"Slide {idx} has no text"
        for s in slide.shapes:
            if s.shape_type == 13:  # PICTURE
                pic_count += 1
            assert s.left >= -50000 and s.top >= -50000, f"Slide {idx} negative pos"
            assert s.left + s.width <= max_w + 50000, f"Slide {idx} horizontal overflow: {s.left + s.width} > {max_w}"
            assert s.top + s.height <= max_h + 50000, f"Slide {idx} vertical overflow: {s.top + s.height} > {max_h}"
    assert pic_count == 4, f"Expected 4 embedded pictures in pptx, got {pic_count}"
    print(f"PPTX OK: slides={len(prs.slides)}, embedded_pictures={pic_count}, all speaker notes present, zero overflow")


if __name__ == "__main__":
    verify_poc()
    verify_bib()
    verify_docx()
    verify_pptx()
    print("ALL DELIVERABLES VERIFIED SUCCESSFULLY.")
