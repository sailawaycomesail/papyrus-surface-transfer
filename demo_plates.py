"""Compose print-resolution plates from the portable 8-bit CT views and measured scores."""

import json

from demo import METHODS, OUT, SAMPLES, SIZE
from PIL import Image, ImageDraw
from probes import font

BG, DARK, QUIET, GREEN, RULE, MARK = (
    "#f8f8f5",
    "#193335",
    "#445d60",
    "#006957",
    "#b4c4be",
    "#b05c00",
)
TITLES = {
    "source": "Source CT",
    "unchanged": "Unchanged XYZ",
    "axial": "Axial + shift",
    "affine": "Affine",
    "smooth": "Smooth",
}


def label(draw, x, y, value, size=23, bold=False, color=DARK, anchor="lt"):
    draw.text((x, y), value, fill=color, font=font(size, bold), anchor=anchor)


def tile(im, draw, x, y, record, view, method):
    path = OUT / record["sample"] / f"{view}-{method}.png"
    with Image.open(path) as image:
        im.paste(image, (x, y))
        w, h = image.size
    # All marks are in the margins, so turning pages or cropping a PNG never erases a fiber.
    if view in ("row", "column", "surface", "xy"):
        cy = y + h // 2
        for edge, dx in [(x - 2, -1), (x + w + 1, 1)]:
            draw.polygon(
                [(edge, cy), (edge + dx * 9, cy - 6), (edge + dx * 9, cy + 6)],
                fill=MARK,
            )
    if view in ("surface", "xy"):
        cx = x + w // 2
        for edge, dy in [(y - 2, -1), (y + h + 1, 1)]:
            draw.polygon(
                [(cx, edge), (cx - 6, edge + dy * 9), (cx + 6, edge + dy * 9)],
                fill=MARK,
            )


def score(record, view, method, metric="ncc"):
    value = record["views"][view]["methods"][method][metric]
    return "n/a" if value is None else f"{value:.3f}"


def plate(record):
    margin, gap = 46, 28
    width = margin * 2 + SIZE * 5 + 4 * gap
    im = Image.new("RGB", (width, 1624), BG)
    draw = ImageDraw.Draw(im)
    sample = record["sample"]
    xend = width - margin
    col = [margin + i * (SIZE + gap) for i in range(5)]
    selected = record["selected"]
    label(
        draw, margin, 34, f"{sample}   /   Papyrus surface and cross sections", 44, True
    )
    label(draw, xend, 46, record["segment"], 27, True, QUIET, "rt")
    r, c = record["center_rc"]
    mm = [n * record["pixel_size_um"] / 1000 for n in record["surface_span_voxels"]]
    label(
        draw,
        margin,
        102,
        f"Source grid centred at row {r}, column {c}     •     24 × 24 quads     •     {mm[0]:.2f} × {mm[1]:.2f} mm along the middle row and column",
        23,
        False,
        QUIET,
    )
    label(
        draw,
        xend,
        102,
        f"{record['old_id']}   →   {record['new_id']}",
        23,
        False,
        QUIET,
        "rt",
    )
    for x, method in zip(col, METHODS):
        active = method == selected
        tint = GREEN if active else DARK
        draw.line(
            (x, 151, x + SIZE - 1, 151),
            fill=GREEN if active else RULE,
            width=5 if active else 2,
        )
        label(draw, x, 174, TITLES[method], 29, True, tint)
        if active:
            label(draw, x + SIZE - 1, 179, "SELECTED", 20, True, GREEN, "rt")
        tile(im, draw, x, 229, record, "surface", method)
        caption = (
            "Original UV grid"
            if method == "source"
            else f"NCC   {score(record, 'surface', method)}       Detail   {score(record, 'surface', method, 'detail_ncc')}"
        )
        label(draw, x, 736, caption, 22, active, tint)
    for view, top, title in [
        ("row", 799, "Across the middle row   /   left to right"),
        ("column", 1011, "Along the middle column   /   top to bottom"),
        ("xy", 1223, "XY plane through the central vertex   /   three-slice mean"),
    ]:
        draw.line((margin, top - 15, xend, top - 15), fill=RULE, width=1)
        label(draw, margin, top, title, 24, True)
        note = (
            "Normal offsets from −48 to +48 voxels, increasing downwards"
            if view != "xy"
            else "481 × 241 native voxels, scanner X to the right and Y downwards"
        )
        label(draw, xend, top + 2, note, 22, False, QUIET, "rt")
        for x, method in zip(col, METHODS):
            tile(im, draw, x, top + 45, record, view, method)
            if method == "source":
                txt = "Reference"
            else:
                txt = f"NCC   {score(record, view, method)}"
                if view != "xy":
                    lag = record["views"][view]["methods"][method]["offset_check"][
                        "best_offset"
                    ]
                    txt += (
                        f"      Peak offset   {lag:+d} vx"
                        if lag
                        else "      Peak offset   0 vx"
                    )
            label(
                draw,
                x,
                top + (301 if view == "xy" else 157),
                txt,
                21,
                method == selected,
                GREEN if method == selected else QUIET,
            )
    draw.line((margin, 1566, xend, 1566), fill=RULE)
    label(
        draw,
        margin,
        1584,
        "Margin ticks mark the centre. Each row shares a display window. NCC uses unstretched CT. Selection uses training heights only.",
        20,
        False,
        QUIET,
    )
    label(
        draw,
        xend,
        1584,
        "Vesuvius Challenge    /    CC BY-NC 4.0",
        20,
        True,
        QUIET,
        "rt",
    )
    im.save(OUT / sample / "plate.png")


def overview(records):
    margin, gap = 38, 26
    tile_w = 366
    tile_h = round(tile_w * 97 / SIZE)
    left = margin + 290
    w = left + tile_w * 3 + gap * 2 + margin
    stride = tile_w + tile_h + 77
    im = Image.new("RGB", (w, 200 + stride * len(records) + 64), BG)
    draw = ImageDraw.Draw(im)
    xcols = [left + i * (tile_w + gap) for i in range(3)]
    label(draw, margin, 31, "Papyrus texture before and after transfer", 41, True)
    label(
        draw,
        margin,
        96,
        "Each strip follows the middle row and shows 48 voxels on each side of the grid. Orange marks locate the centre.",
        22,
        False,
        QUIET,
    )
    for x, name in zip(
        [margin, *xcols],
        ["Sample", "Source CT", "New CT at old XYZ", "New CT after transfer"],
    ):
        label(draw, x, 154, name, 23, True, GREEN if x == xcols[-1] else DARK)
    for i, d in enumerate(records):
        y = 207 + i * stride
        draw.line((margin, y - 12, w - margin, y - 12), fill=RULE, width=2)
        s = d["sample"]
        chosen = d["selected"]
        label(draw, margin, y + 18, s, 31, True)
        label(draw, margin, y + 68, d["segment"], 20, False, QUIET)
        h, v = [n * d["pixel_size_um"] / 1000 for n in d["surface_span_voxels"]]
        label(draw, margin, y + 109, f"{h:.2f} × {v:.2f} mm", 21, False, QUIET)
        label(draw, margin, y + 188, "Selected model", 19, True, QUIET)
        label(draw, margin, y + 225, TITLES[chosen], 29, True, GREEN)
        label(draw, margin, y + 307, "Surface NCC", 19, True, QUIET)
        label(
            draw,
            margin,
            y + 344,
            score(d, "surface", "unchanged") + "  →  " + score(d, "surface", chosen),
            24,
            True,
            GREEN,
        )
        for x, method in zip(xcols, ["source", "unchanged", chosen]):
            for view, top, height in [
                ("surface", y, tile_w),
                ("row", y + tile_w + 13, tile_h),
            ]:
                with Image.open(OUT / s / f"{view}-{method}.png") as pic:
                    im.paste(
                        pic.resize((tile_w, height), Image.Resampling.LANCZOS), (x, top)
                    )
                cy = top + height // 2
                draw.line((x - 8, cy, x - 2, cy), fill=MARK, width=4)
                draw.line((x + tile_w + 1, cy, x + tile_w + 7, cy), fill=MARK, width=4)
        label(draw, margin, y + tile_w + 34, "Normal section", 19, True, QUIET)
    label(
        draw,
        margin,
        im.height - 64,
        "Texture agreement supports local correspondence. A repeated layer can resemble its neighbour.",
        20,
        False,
        QUIET,
    )
    label(
        draw,
        w - margin,
        im.height - 30,
        "Vesuvius Challenge data    /    CC BY-NC 4.0",
        17,
        True,
        QUIET,
        "rt",
    )
    im.save(OUT / "overview.png")


if __name__ == "__main__":
    records = [
        json.loads((OUT / name / "metrics.json").read_text()) for name in SAMPLES
    ]
    for record in records:
        plate(record)
    overview(records)
