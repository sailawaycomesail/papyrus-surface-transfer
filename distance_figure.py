# SPDX-License-Identifier: MIT
"""Render the same w023 crop for every mask directly from the published rasters."""

import argparse
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
import tifffile

from bridge_figure import font
from distance_pack import MASK, ROOT
from surface_distance import check, digest

PAPER = "#f4f2ec"
INK = "#132d36"
MUTED = "#425d65"
TEAL = "#096459"
ORANGE = "#aa4216"
COLORS = np.array([[226, 230, 224], [15, 117, 109], [224, 94, 36]], dtype="u1")
DEST = ROOT / "distance.png"


def draw():
    image = Image.new("RGB", (1740, 1200), PAPER)
    d = ImageDraw.Draw(image)

    def label(x, y, text, size, style="Sans", fill=INK):
        f = font("DejaVu" + style, size)
        check(x + d.textlength(text, font=f) < 1732, "Line exceeds plate")
        d.text((x, y), text, font=f, fill=fill, anchor="lt")

    def rule(y):
        d.line((56, y, 1682, y), fill="#adbbb6", width=2)

    info = json.loads((ROOT / "villa.json").read_bytes())
    rows = info["variants"]
    ref = info["train"]
    label(
        56,
        42,
        "PHerc1667     /     w023   →   w028      •      September supervision      •      100 µm threshold",
        25,
        "Sans-Bold",
        TEAL,
    )
    label(54, 98, "Which training patches come too close?", 64, "Serif")
    label(
        57,
        195,
        f"Villa found {rows['original']['patches']:,} training patches. The surfaces approach within 100 µm in {rows['original']['near_patches']} of them.",
        33,
    )
    rule(260)
    sections = [
        ("center", "Centers only"),
        ("context", "Any shift"),
        ("lattice", "64-step grid"),
        ("origin", "Villa origins"),
    ]
    with ZipFile(MASK) as z:
        for i, (key, title) in enumerate(sections):
            a = tifffile.imread(BytesIO(z.read(key + ".tif")))
            row = rows[key]
            check(digest(a == 1) == row["mask_sha256"], "Map changed")
            r, c = np.array([6160, 2304]) - ref["origin"]
            cut = a[r : r + 1792, c : c + 1152]
            check(
                int(np.sum(cut == 2)) == ref["points"] - row["retained"],
                "Excluded values outside crop",
            )
            left = 57 + 417 * i
            label(left, 296, title, 34, "Sans-Bold")
            im = Image.fromarray(COLORS[cut]).resize((378, 588), Image.Resampling.BOX)
            image.paste(im, (left, 358))
            label(
                left,
                973,
                f"{row['near_patches']} of {row['patches']:,} close",
                30,
                "Sans-Bold",
                ORANGE if row["near_patches"] else TEAL,
            )
            label(left, 1023, f"{row['retained']:,} retained", 27)
    rule(1086)
    for i, (x, text) in enumerate(
        [(57, "Other"), (235, "Retained"), (457, "Excluded")]
    ):
        d.rectangle(
            (x, 1120, x + 30, 1150), fill=tuple(map(int, COLORS[i])), outline=MUTED
        )
        label(x + 44, 1124, text, 25)
    label(
        721,
        1111,
        "Same w023 crop at row 6,160 and column 2,304. Counts cover the full mask.",
        23,
        fill=MUTED,
    )
    label(
        721,
        1151,
        "Nominal surface geometry only. Depth and augmentation are outside this test.",
        23,
        fill=MUTED,
    )
    return image


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    a = p.add_mutually_exclusive_group(required=True)
    a.add_argument("--verify", action="store_true")
    a.add_argument("--out")
    args = p.parse_args()
    image = draw()
    if args.verify:
        with Image.open(DEST) as ref:
            check(np.array_equal(image, ref), "Figure pixels changed")
        print("Distance plate matches all four maps")
    else:
        with open(args.out, "xb") as f:
            image.save(f, format="PNG", optimize=True)
