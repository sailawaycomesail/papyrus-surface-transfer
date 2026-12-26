# SPDX-License-Identifier: MIT
"""Illustrate real CT with deliberate loss, plus non-image aggregate case outcomes."""

import argparse
import json

import numpy as np
from PIL import Image, ImageDraw
import tifffile

from band_study import STUDY, ROOT, summarize
from band_source import BANDS
from bridge_figure import font
from band_guard import require

OUT = ROOT / "comparison.png"
PAPER = "#f6f4ee"
INK = "#122d36"
SUB = "#445c61"
TEAL = "#006e67"
AMBER = "#b94a18"
GRAY = "#b2bbb7"


def draw():
    canvas = Image.new("RGB", (1620, 1300), PAPER)
    d = ImageDraw.Draw(canvas)

    def label(x, y, text, size, style="Sans", fill=INK, limit=1565):
        f = font("DejaVu" + style, size)
        require(x + d.textlength(text, font=f) <= limit, "Caption overflow")
        d.text((x, y), text, fill=fill, font=f, anchor="lt")

    def rule(y):
        d.line((54, y, 1565, y), fill=GRAY, width=2)

    label(
        55,
        40,
        "CT VOLUME CHECK    /    PHerc0841    /    SIMULATED LOSS",
        24,
        "Sans-Bold",
        TEAL,
    )
    label(51, 92, "Can another copy supply the missing slices?", 55, "Serif")
    label(
        57,
        177,
        "A deliberate 96-slice gap in a real CT crop. Both panels show the same XZ section at row 3,152.",
        28,
        fill=SUB,
    )
    for col, (name, title) in enumerate(
        [("published", "Input with a gap"), ("restored", "Filled from the intact copy")]
    ):
        left = 55 + 770 * col
        label(left, 242, title, 30, "Sans-Bold")
        data = tifffile.imread(ROOT / "example" / (name + ".tif"), maxworkers=1)
        require(
            data.shape == (216, 128, 128) and data.dtype == np.uint8, "Different demo"
        )
        view = data[:, 64, :].T
        plane = Image.fromarray(view).resize((738, 437), Image.Resampling.NEAREST)
        canvas.paste(plane, (left, 300))
        for pos in [60, 156]:
            x = left + round(738 * pos / 216)
            d.line((x, 288, x, 298), fill=AMBER, width=4)
            d.line((x, 739, x, 749), fill=AMBER, width=4)
        label(left, 769, "Z 12,789", 22, fill=SUB)
        label(left + 206, 769, "12,849", 22, "Sans-Bold", AMBER)
        label(left + 475, 769, "12,945", 22, "Sans-Bold", AMBER)
        label(left + 639, 769, "13,004", 22, fill=SUB)
    rule(826)
    table = json.loads(STUDY.read_bytes())
    stats = summarize(table)
    observed = stats["perimeter"]
    concealed = stats["known"]
    label(
        55, 864, "Separate test on PHerc1667    /    EduceLab-Scrolls", 32, "Sans-Bold"
    )
    label(55, 923, "Real gaps", 25, "Sans-Bold")
    label(830, 923, "Planned deletion tests", 25, "Sans-Bold")
    for col, (group, across) in enumerate([("perimeter", 8), ("known", 6)]):
        left = 55 + 775 * col
        for n, letter in enumerate(BANDS):
            y = 975 + n * 42
            label(left, y, letter, 22, "Sans-Bold", SUB)
            rows = [
                q for q in table["rows"] if q["test"] == group and q["band"] == letter
            ]
            require(len(rows) == across, "Wrong number of tiles")
            for j, q in enumerate(rows):
                x = left + 49 + j * 42
                if q["decision"] == "emit":
                    d.rectangle((x, y - 2, x + 29, y + 23), fill=TEAL)
                else:
                    d.rectangle((x, y - 2, x + 29, y + 23), outline=AMBER, width=3)
                    d.line((x + 3, y + 21, x + 26, y + 1), fill=AMBER, width=3)
    for x, text1, text2, text3 in [
        (
            454,
            f"{observed['emitted']} of {observed['trials']}",
            "passed the checks.",
            "Missing truth unknown.",
        ),
        (
            1160,
            f"{concealed['exact']} of {concealed['trials']}",
            "reproduced exactly.",
            "One reference absent.",
        ),
    ]:
        label(x, 988, text1, 42, "Sans-Bold", TEAL)
        label(x, 1057, text2, 24, fill=SUB)
        label(x, 1102, text3, 24, fill=SUB)
    rule(1202)
    label(
        55,
        1240,
        "Each square is one crop. Teal shows an output. A slash marks a refusal. A–E are five different bands.",
        25,
        fill=SUB,
    )
    return canvas


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--out")
    g.add_argument("--verify", action="store_true")
    args = p.parse_args()
    image = draw()
    if args.verify:
        with Image.open(OUT) as stored:
            require(np.array_equal(image, stored), "Changed plate")
        print("Comparison matches the case table and CC BY-NC demo.")
    else:
        with open(args.out, "xb") as f:
            image.save(f, format="PNG", optimize=True)
