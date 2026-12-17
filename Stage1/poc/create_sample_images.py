"""Generate clean synthetic test fixtures for the Minor Project software feasibility PoC.

Explicitly labeled as synthetic feasibility test frames (not real waste benchmark data).
Real camera capture and physical bin testing will be conducted in the Major Project.
"""
from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def _draw_label(draw: ImageDraw.ImageDraw, text: str, xy=(18, 16), fill=(30, 41, 59)) -> None:
    font = ImageFont.load_default()
    draw.text(xy, text, fill=fill, font=font)


def create_fixtures(out_dir: Path) -> dict:
    ref_dir = out_dir / "reference"
    query_dir = out_dir / "queries"
    ref_dir.mkdir(parents=True, exist_ok=True)
    query_dir.mkdir(parents=True, exist_ok=True)

    # Distinct visual textures/shapes per class to test embedding separation & Qdrant retrieval
    specs = {
        "plastic": {"bg": (242, 246, 252), "fg": (37, 99, 235), "accent": (147, 197, 253), "shape": "bottle"},
        "paper": {"bg": (252, 249, 240), "fg": (217, 119, 6), "accent": (253, 230, 138), "shape": "sheet"},
        "metal": {"bg": (241, 245, 249), "fg": (71, 85, 105), "accent": (148, 163, 184), "shape": "can"},
        "glass": {"bg": (236, 253, 245), "fg": (5, 150, 105), "accent": (110, 231, 183), "shape": "jar"},
        "trash": {"bg": (243, 244, 246), "fg": (107, 114, 128), "accent": (156, 163, 175), "shape": "blob"},
    }

    def render_item(cls_name: str, variant: int, dest: Path, ambiguous: bool = False) -> Path:
        s = specs[cls_name]
        img = Image.new("RGB", (320, 320), s["bg"])
        d = ImageDraw.Draw(img)
        dx = (variant - 1) * 12

        if ambiguous:
            # Blend overlapping shapes from two materials to trigger low margin / clutter
            d.rectangle([50, 70, 180, 230], fill=(37, 99, 235), outline=(30, 58, 138), width=3)
            d.ellipse([130, 110, 270, 250], fill=(107, 114, 128), outline=(55, 65, 81), width=3)
            d.line([60, 250, 260, 70], fill=(217, 119, 6), width=5)
            _draw_label(d, "SYNTHETIC AMBIGUOUS / MIXED ITEM")
        elif s["shape"] == "bottle":
            d.rectangle([135 + dx, 55, 185 + dx, 95], fill=s["accent"], outline=s["fg"], width=3)
            d.rounded_rectangle([110 + dx, 95, 210 + dx, 265], radius=18, fill=s["fg"], outline=(30, 58, 138), width=3)
            d.rectangle([115 + dx, 155, 205 + dx, 205], fill=(255, 255, 255))
        elif s["shape"] == "sheet":
            d.rectangle([75 + dx, 65, 245 + dx, 255], fill=s["accent"], outline=s["fg"], width=4)
            for y in range(95, 235, 26):
                d.line([95 + dx, y, 225 + dx, y], fill=s["fg"], width=3)
        elif s["shape"] == "can":
            d.rounded_rectangle([105 + dx, 80, 215 + dx, 245], radius=14, fill=s["fg"], outline=(30, 41, 59), width=4)
            d.ellipse([105 + dx, 70, 215 + dx, 96], fill=s["accent"], outline=(30, 41, 59), width=3)
            d.line([115 + dx, 145, 205 + dx, 145], fill=(226, 232, 240), width=6)
        elif s["shape"] == "jar":
            d.rectangle([125 + dx, 65, 195 + dx, 95], fill=(15, 118, 110), outline=(6, 78, 59), width=3)
            d.rounded_rectangle([98 + dx, 95, 222 + dx, 255], radius=24, fill=s["accent"], outline=s["fg"], width=4)
            d.line([122 + dx, 115, 122 + dx, 235], fill=(255, 255, 255), width=5)
        else:
            d.polygon([(90, 220), (130, 95), (215, 115), (245, 235), (150, 255)], fill=s["fg"], outline=(55, 65, 81))
            d.ellipse([135 + dx, 140, 195 + dx, 200], fill=s["accent"])

        if not ambiguous:
            _draw_label(d, f"SYNTHETIC FIXTURE: {cls_name.upper()} #{variant}")
        img.save(dest)
        return dest

    refs = []
    for cls_name in specs:
        for v in (1, 2):
            p = render_item(cls_name, v, ref_dir / f"{cls_name}_ref_{v}.png")
            refs.append((f"{cls_name}_ref_{v}", cls_name, str(p)))

    queries = []
    for cls_name in specs:
        p = render_item(cls_name, 3, query_dir / f"query_{cls_name}.png")
        queries.append((f"query_{cls_name}", cls_name, str(p), False))

    amb_p = render_item("trash", 4, query_dir / "query_ambiguous_mixed.png", ambiguous=True)
    queries.append(("query_ambiguous_mixed", "uncertain", str(amb_p), True))

    return {"references": refs, "queries": queries}


if __name__ == "__main__":
    base = Path(__file__).resolve().parent / "sample_images"
    info = create_fixtures(base)
    print(f"Created {len(info['references'])} reference images and {len(info['queries'])} query images.")
