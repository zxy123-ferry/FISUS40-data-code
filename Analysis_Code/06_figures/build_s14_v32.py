from __future__ import annotations

import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


CODE_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = (
    CODE_ROOT
    / "Source_Data"
    / "Figure_Source_Data"
    / "FigureS14_interpretation.png"
)

CANVAS = (2700, 1500)
FONT_ROOT = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
FONT_REGULAR = str(FONT_ROOT / "arial.ttf")
FONT_BOLD = str(FONT_ROOT / "arialbd.ttf")


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REGULAR, size=size)


def centered_text(
    draw: ImageDraw.ImageDraw,
    center_x: int,
    top: int,
    lines: list[str],
    size: int,
    *,
    bold: bool = False,
    fill: str = "#18212B",
    spacing: int = 12,
) -> int:
    face = font(size, bold)
    y = top
    for line in lines:
        box = draw.textbbox((0, 0), line, font=face)
        width = box[2] - box[0]
        height = box[3] - box[1]
        draw.text((center_x - width / 2, y), line, font=face, fill=fill)
        y += height + spacing
    return y


def panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    heading: str,
    body: list[str],
    *,
    fill: str,
    outline: str,
    heading_size: int = 43,
    body_size: int = 34,
) -> None:
    draw.rounded_rectangle(box, radius=28, fill=fill, outline=outline, width=5)
    left, top, right, _ = box
    center_x = (left + right) // 2
    centered_text(
        draw,
        center_x,
        top + 42,
        [heading],
        heading_size,
        bold=True,
    )
    centered_text(
        draw,
        center_x,
        top + 125,
        body,
        body_size,
        spacing=8,
    )


def arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[int, int],
    end: tuple[int, int],
    color: str = "#5F6872",
) -> None:
    draw.line((start, end), fill=color, width=6)
    x, y = end
    draw.polygon([(x, y), (x - 28, y - 15), (x - 28, y + 15)], fill=color)


def main() -> None:
    image = Image.new("RGB", CANVAS, "white")
    draw = ImageDraw.Draw(image)

    draw.text(
        (32, 22),
        "Scale-dependent interpretation of FISUS40",
        font=font(60, True),
        fill="#111111",
    )
    draw.text(
        (34, 102),
        "Local G+C+ enrichment decreases with tissue coarsening and remains positive after composition adjustment.",
        font=font(34),
        fill="#4A535D",
    )

    panel(
        draw,
        (40, 195, 850, 565),
        "Bulk tissue",
        ["G-weighted FISUS40", "No bulk-exclusive", "G+C+ split"],
        fill="#E8F1F7",
        outline="#2F6F9F",
    )
    panel(
        draw,
        (945, 195, 1755, 565),
        "Local spatial state",
        ["Higher G+C+ estimate", "Scale-dependent", "local enrichment"],
        fill="#E6F3F0",
        outline="#2A9D8F",
    )
    panel(
        draw,
        (1850, 195, 2660, 565),
        "Tissue coarsening",
        ["Effect magnitude decreases", "Positive adjusted", "contrast retained"],
        fill="#F8ECE5",
        outline="#D97745",
    )
    arrow(draw, (855, 380), (930, 380))
    arrow(draw, (1760, 380), (1835, 380))

    panel(
        draw,
        (40, 680, 850, 1185),
        "Supported",
        [
            "Scale-dependent",
            "G+C+ contrast",
            "Composition-adjusted",
            "local effect",
            "Donor-level inference",
            "Bulk and holdout",
            "replication",
        ],
        fill="#EDF6F1",
        outline="#2A9D8F",
        body_size=32,
    )
    panel(
        draw,
        (945, 680, 1755, 1185),
        "Bounds of interpretation",
        [
            "Random-patch-specific",
            "enrichment",
            "Unique local niche",
            "FISUS40-specific enrichment",
        ],
        fill="#FBF0E8",
        outline="#D97745",
        body_size=32,
    )
    panel(
        draw,
        (1850, 680, 2660, 1185),
        "Not supported",
        [
            "Causal pathway",
            "Malignant-cell autonomy",
            "Clinical classifier",
            "Bulk-exclusive G+C+ state",
        ],
        fill="#F3F0EA",
        outline="#8A7A66",
        body_size=32,
    )

    draw.text(
        (44, 1260),
        "Interpretation boundary",
        font=font(42, True),
        fill="#264653",
    )
    boundary = (
        "FISUS40 is a reproducible, scale-calibrated tissue-state readout. "
        "It does not establish a validated local-niche biomarker, causal pathway or clinical test."
    )
    face = font(31)
    max_width = CANVAS[0] - 88
    words = boundary.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if draw.textbbox((0, 0), candidate, font=face)[2] <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    y = 1330
    for line in lines:
        draw.text((44, y), line, font=face, fill="#27313A")
        y += 43

    image.save(OUTPUT, dpi=(300, 300))
    print(OUTPUT)


if __name__ == "__main__":
    main()
