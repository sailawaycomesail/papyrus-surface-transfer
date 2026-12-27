# SPDX-License-Identifier: MIT
"""Compare the four isolated PHerc0500P2 fields from the release. Pillow 13.0.0."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results/depthink"
CONSUMER = "97800d153564c9e0e1b5d9199c84070fa0f4becd333d1b92658f329862f22329"
PAPER = "#FAF9F4"
INK = "#122F33"
TEAL = "#006556"
MUTED = "#476267"
RULE = "#BDCEC9"
RUST = "#9A421E"
LIGHT = "#B3DBD0"
MARK = (255, 204, 87)
ABSENT = (232, 68, 154)
RAMP = np.array(
    [
        [25, 26, 61],
        [48, 66, 114],
        [21, 111, 145],
        [20, 154, 151],
        [86, 192, 139],
        [178, 219, 110],
        [255, 235, 118],
    ]
)
COLUMNS = (208, 480, 752, 1024)
TILE = 256
TOP = 449
STRIDE = 313


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(root):
    raw = (root / "consumer.json").read_bytes().replace(b"\r\n", b"\n")
    require(
        sha256(raw).hexdigest() == CONSUMER,
        "Expected the released four-field comparison.",
    )
    doc = json.loads(raw)
    batch = {}
    for name, rec in doc["fields"].items():
        data = (root / (name + ".npz")).read_bytes()
        require(sha256(data).hexdigest() == rec["sha256"], "Changed field " + name)
        with np.load(BytesIO(data), allow_pickle=False) as f:
            sample = {k: f[k] for k in f.files}
        keep = sample["known"] & sample["valid"]
        require(
            int(keep.sum()) == rec["supervised"]
            and int(sample["labels"][keep].sum()) == rec["positives"],
            "Different evaluation support.",
        )
        require(
            all(
                ((sample[k][keep] >= 0.2) & (sample[k][keep] <= 0.85)).all()
                for k in ("forward", "reverse")
            ),
            "A score would fall outside the shared color scale.",
        )
        batch[name] = sample
    return doc, batch


def color(scores):
    """Fixed linear score axis and piecewise linear RGB interpolation."""
    x = np.asarray(scores, dtype=float)
    anchors = np.linspace(0.20, 0.85, len(RAMP))
    return np.rint(
        np.stack([np.interp(x, anchors, col) for col in RAMP.T], axis=-1)
    ).astype(np.uint8)


def panels(a):
    """First panel is actual CT. The second places previous marks on dimmed CT."""
    center = a["ct"][10]
    grey = np.repeat(center[..., None], 3, axis=-1)
    marks = np.rint(center[..., None] * 0.30 + np.array([20, 36, 44])).astype(np.uint8)
    marks[a["labels"]] = MARK
    images = [grey, marks, color(a["reverse"]), color(a["forward"])]
    for b in images:
        b[~(a["known"] & a["valid"])] = ABSENT
    return images


def build(root=ROOT):
    from PIL import Image, ImageDraw, ImageFont

    doc, batch = read(root)
    pooled = doc["pooled"]
    count = pooled["supervised"]
    dropped = sum(a["valid"].size for a in batch.values()) - count
    page = Image.new("RGB", (1320, 1872), PAPER)
    d = ImageDraw.Draw(page)

    def text(x, y, t, size, fill=INK, *, limit=1240, anchor="lt", bold=False):
        opts = {
            "font": ImageFont.load_default(size=size),
            "anchor": anchor,
            "stroke_width": int(bold),
        }
        bounds = d.textbbox((x, y), t, **opts)
        require(
            0 <= bounds[0] <= bounds[2] <= page.width
            and 0 <= bounds[1] <= bounds[3] <= page.height
            and bounds[2] - bounds[0] <= limit,
            "Figure label overflow: " + t,
        )
        d.text((x, y), t, **opts, fill=fill)

    def centered(col, y, t, size, fill=INK, bold=False):
        text(
            COLUMNS[col] + TILE // 2,
            y,
            t,
            size,
            fill,
            anchor="mt",
            limit=TILE,
            bold=bold,
        )

    def line(y):
        d.line((40, y, 1279, y), fill=RULE, width=2)

    d.rectangle((0, 0, 1319, 7), fill=TEAL)
    text(40, 35, doc["sample"] + "    /    " + doc["segment"], 24, TEAL)
    text(
        1280,
        35,
        "9.362 micrometers per voxel    /    128 x 128 pixels per field",
        23,
        MUTED,
        anchor="rt",
    )
    text(40, 80, "One detector, two depth orders", 55, bold=True)
    text(
        40,
        151,
        "The center slice stays fixed. The detector reads layers 2 through 18 in opposite orders.",
        25,
        MUTED,
    )
    d.rounded_rectangle((40, 204, 1279, 329), radius=12, fill=INK)
    text(66, 231, "Average precision", 30, PAPER, limit=289)
    text(66, 275, "Four fields pooled", 23, LIGHT, limit=289)
    for x, tag, k in ((402, "REVERSED", "reverse"), (637, "REFERENCE", "forward")):
        text(x, 225, tag, 20, LIGHT, limit=215)
        text(x, 260, format(pooled[k]["ap"], ".4f"), 44, PAPER, limit=207, bold=True)
    for x in [365, 872]:
        d.line((x, 226, x, 307), fill="#49706E", width=2)
    text(907, 232, f"{count:,} pixels scored", 27, PAPER, limit=350)
    text(907, 274, f"{pooled['positives']:,} positive marks", 24, LIGHT, limit=350)

    text(40, 358, "Field", 29, limit=150)
    for j, title in enumerate(("Center CT", "Prior marks", "Reversed", "Reference")):
        centered(j, 358, title, 30, (INK, INK, RUST, TEAL)[j], True)
    text(40, 400, "Row, column", 21, MUTED, limit=151)
    centered(0, 400, "Layer 10, raw 0-255", 21, MUTED)
    d.rectangle((509, 398, 531, 419), fill=MARK)
    text(543, 400, "Positive mark", 21, MUTED, limit=187)
    scale = color(np.linspace(0.20, 0.85, 394))[None]
    text(752, 400, "0.20", 21, MUTED, limit=64)
    page.paste(
        Image.fromarray(scale).resize((394, 20), Image.Resampling.NEAREST), (818, 398)
    )
    text(1280, 400, "0.85", 21, MUTED, anchor="rt", limit=64)

    for i, letter in enumerate("ABCD"):
        a = batch[letter]
        row = doc["fields"][letter]
        y = TOP + STRIDE * i
        line(y - 13)
        text(40, y + 9, letter, 56, TEAL, limit=125, bold=True)
        text(40, y + 85, ", ".join(map(str, row["origin_rc"])), 22, MUTED, limit=155)
        text(40, y + 169, format(row["supervised"], ","), 31, INK, limit=157)
        text(40, y + 211, "pixels scored", 21, MUTED, limit=155)
        for x, im in zip(COLUMNS, panels(a), strict=True):
            tile = Image.fromarray(im).resize((TILE, TILE), Image.Resampling.NEAREST)
            page.paste(tile, (x, y))
        excluded = a["known"].size - row["supervised"]
        caption = "Full coverage" if not excluded else f"{excluded:,} excluded"
        centered(0, y + 268, caption, 21, MUTED)
        n = row["positives"]
        centered(1, y + 268, f"{n:,} marked" if n else "No positives", 22, INK)
        for j, k, accent in ((2, "reverse", RUST), (3, "forward", TEAL)):
            ap = row[k]["ap"]
            if ap is None:
                centered(j, y + 268, "AP undefined", 21, MUTED)
            else:
                centered(j, y + 266, f"AP  {ap:.4f}", 25, accent, True)
    line(1690)
    d.rectangle((40, 1713, 63, 1736), fill=ABSENT)
    text(78, 1715, f"{dropped} pixels excluded", 23, INK, limit=245)
    text(
        343,
        1715,
        "Score colors share one scale. Field D scores high even with no positive marks.",
        23,
        MUTED,
        limit=937,
    )
    text(
        40,
        1760,
        "Fields B and D have no positive marks. Their negatives still count toward pooled average precision (AP).",
        23,
        MUTED,
    )
    text(
        40,
        1796,
        "Scores use isolated windows without overlap averaging. The source scan of the transferred marks is unknown.",
        23,
        MUTED,
    )
    line(1830)
    text(
        40,
        1843,
        "Vesuvius Challenge and contributors    /    CC BY-NC 4.0    /    OpenAI Codex",
        19,
        MUTED,
    )
    text(1280, 1843, "PHerc0500P2", 19, TEAL, anchor="rt")
    out = BytesIO()
    page.save(out, format="PNG")
    return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        help="Write a new PNG instead of checking the released figure.",
    )
    args = parser.parse_args()
    raw = build()
    if args.out:
        with args.out.open("xb") as f:
            f.write(raw)
    elif (ROOT / "preview.png").read_bytes() != raw:
        raise SystemExit("Figure differs. Check the release and Pillow version.")
    print(len(raw), sha256(raw).hexdigest())
