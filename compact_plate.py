# SPDX-License-Identifier: MIT
"""Rebuild the plate from the archived 49² native cuts and stock zero-offset slices."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import compact_strokes as strokes
import fine_projection as fine
from atlas_figure import Art, S, SUB, TEAL
from field_return import require
from fieldmap_plate import tone, signed
from local_source import checked
import json

AMBER = "#97431c"


def tiles(images):
    xy, before, after, other = images
    raw = [tone(xy), tone(before), tone(after), signed(after.astype(int) - before)]
    for i, v in enumerate(raw):
        raw[i] = v.resize(
            (242 * S, 242 * S),
            Image.Resampling.NEAREST if i == 0 else Image.Resampling.LANCZOS,
        )
    pen = ImageDraw.Draw(raw[0])
    for size, color in ((6, "#172e31"), (3, "#ffd879")):
        pen.rectangle((89 * S, 89 * S, 153 * S, 153 * S), outline=color, width=size)
    # Explicitly mark pixel locations; these dots are larger than the differences.
    mask = Image.new("RGB", (242 * S, 242 * S), "#e0e9e2")
    pen = ImageDraw.Draw(mask)
    for y, x in np.argwhere(after != other):
        u, v = [(float(i) + 0.5) * 242 * S / 312 for i in [x, y]]
        pen.ellipse((u - 4 * S, v - 4 * S, u + 4 * S, v + 4 * S), fill=AMBER)
    return [*raw, mask]


def figure(short=False):
    report, images = strokes.replay(collect=True)
    require(
        report == json.loads(checked(strokes.ROOT / "strokes.json", strokes.REPORT)),
        "Different measurement",
    )
    ids = [0, 4] if short else list(range(8))
    bottom = 257 + len(ids) * 334
    page = Art(bottom + 184)
    page.text(
        59,
        34,
        "PHerc0343P   /   NATIVE CT   /   2.215 µm   /   VC3D",
        21,
        TEAL,
        "Sans-Bold",
    )
    page.text(
        1380,
        35,
        "SELECTED FIELDS     " + ("2 OF 8" if short else "8 OF 8"),
        19,
        SUB,
        "Sans-Bold",
        "rt",
    )
    page.text(56, 80, "Does shifting the crop change the edit?", 52, style="Serif")
    page.text(
        60,
        151,
        "Each project received 48 pushes at the center. The compact crop keeps all 25 original controls.",
        24,
        SUB,
    )
    for j, label in enumerate(
        ["Native XY", "Before", "After", "Stroke change", "Crop differences"]
    ):
        page.text(60 + j * 267, 212, label, 22, TEAL if j == 4 else SUB, "Sans-Bold")
    for i, index in enumerate(ids):
        row = report["rows"][index]
        y = 257 + i * 334
        page.rule(60, y, 1370, y)
        r, c = row["center_rc"]
        page.text(
            60, y + 16, f"{row['segment']}   /   ({r}, {c})", 20, style="Sans-Bold"
        )
        page.text(
            594,
            y + 16,
            f"{row['stroke']['compact']['different']:,} pixels changed after the stroke",
            19,
            SUB,
        )
        n = row["after"]["surface"]["different"]
        page.text(1128, y + 16, f"{n} of 97,344 pixels", 19, AMBER, "Sans-Bold")
        for j, tile in enumerate(tiles(images[index])):
            page.image.paste(tile, ((60 + 267 * j) * S, (y + 56) * S))
    page.rule(60, bottom, 1370, bottom)
    page.text(
        60,
        bottom + 20,
        "Left to right    49 × 49 XY with a 13-voxel box   /   compact surface before and after   /   signed change   /   differing pixels",
        19,
        style="Sans-Bold",
    )
    page.text(
        60,
        bottom + 60,
        "Surface at zero offset. Gray levels 32–160. Stroke change saturates at −32 (blue) and +32 (orange).",
        20,
        SUB,
    )
    page.text(
        60,
        bottom + 95,
        "Enlarged dots mark one-level differences between the two edited crops. Their size does not encode magnitude.",
        20,
        SUB,
    )
    page.text(
        60,
        bottom + 140,
        "Vesuvius Challenge and contributors   ·   CC BY-NC 4.0   ·   CT sampling, edits and checks by OpenAI Codex agents",
        18,
        SUB,
    )
    return page.bytes()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--short", action="store_true", help="Show two selected examples")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--output", type=Path)
    a = cli.parse_args()
    data = figure(a.short)
    if a.verify:
        path = strokes.ROOT / ("examples.png" if a.short else "strokes.png")
        require(
            path.read_bytes() == data, "Different plate, check fonts and Pillow version"
        )
    else:
        with fine.new_path(a.output).open("xb") as f:
            f.write(data)


if __name__ == "__main__":
    main()
