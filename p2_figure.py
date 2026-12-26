"""Draw the four prespecified PHerc0500P2 fields and coarse-scan region results."""

from __future__ import annotations

import argparse
import json
import math
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from bridge_figure import font

ROOT = Path(__file__).resolve().parent / "results" / "p2"
NAMES = "ABCD"
PLANE = 11
SIZE = 256
WIDTH = 1916
HEIGHT = 1628
COLUMNS = (224, 492, 760, 1052, 1320, 1612)
TOP = 340
STEP = 272
BG = "#0b121a"
PAPER = "#eef4f6"
SOFT = "#b6c7d3"
TEAL = "#79e3c6"
GOLD = "#ffe373"
RULE = "#384a59"
BLANK = (10, 18, 32)
MISSING = (100, 106, 163)
MARK = (255, 227, 115)
RAMP = np.array(
    [BLANK, (32, 84, 115), (41, 146, 142), (170, 211, 129), (255, 239, 163)]
)
SPECS = {
    "ct": ((3, 21, 128, 128), "|u1"),
    "valid": ((3, 128, 128), "|b1"),
    "baseline": ((3, 128, 128), "<f4"),
    "paired": ((3, 128, 128), "<f4"),
    "origin": ((2,), "<i8"),
    "support": ((128, 128), "|b1"),
    "labels": ((128, 128), "|b1"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ordered(plan):
    """Replay the field choice from coverage alone, in connected-component order."""
    rows = plan["fields"]
    require(plan["order"][:3] == ["fine", "mid", "coarse"], "Unexpected scan order")
    require(
        {r["region"] for r in rows} == {1, 2, 3, 4}
        and len({tuple(r["origin"]) for r in rows}) == len(rows)
        and all(0 <= r["shared"] <= r["n"] <= 128**2 for r in rows),
        "Invalid field census",
    )
    selected = [
        min(
            (r for r in rows if r["region"] == i),
            key=lambda r: (-r["shared"], r["origin"]),
        )
        for i in range(1, 5)
    ]
    require(
        [r["origin"] for r in selected] == plan["examples"],
        "Examples differ from coverage selection",
    )
    return selected


def check_field(data, row):
    require(set(data) == set(SPECS), "Unexpected example arrays")
    for k, (shape, dtype) in SPECS.items():
        require(
            data[k].dtype.str == dtype and data[k].shape == shape, "Unexpected " + k
        )
    require(data["origin"].tolist() == row["origin"], "Unexpected field origin")
    support = data["support"]
    require(
        int(support.sum()) == row["n"]
        and sha256(support.tobytes()).hexdigest() == row["mask"]
        and not (data["labels"] & ~support).any(),
        "Inconsistent annotation support",
    )
    for key in ("baseline", "paired"):
        q = data[key][data["valid"]]
        require(((0 <= q) & (q <= 1)).all(), "Invalid detector score")
    return data


def check_metrics(plan, primary):
    pooled, regions = primary["pooled"], primary["regions"]
    require(
        len(regions) == 4
        and all(pooled[k] == sum(r[k] for r in regions) for k in ("n", "positives")),
        "Counts differ across regions",
    )
    for i, row in enumerate([pooled, *regions]):
        available = sum(t["n"] for t in plan["fields"] if i == 0 or t["region"] == i)
        require(0 < row["positives"] <= row["n"] <= available, "Invalid scored count")
        for key in ("base", "paired"):
            x = row[key]["ap"]
            require(math.isfinite(x) and 0 <= x <= 1, "Invalid AP")


def colors(q):
    """Linear interpolation between the viewer's five probability stops."""
    scaled = np.asarray(q, dtype=float) * (len(RAMP) - 1)
    lo = np.clip(scaled.astype(int), 0, len(RAMP) - 2)
    rgb = RAMP[lo] + (scaled - lo)[..., None] * (RAMP[lo + 1] - RAMP[lo])
    return np.rint(rgb).astype("u1")


def cells(d):
    """Preserve YX addresses. Gates for CT, predictions and marks stay separate."""
    tiles = []
    for a, valid in zip(d["ct"][:, PLANE], d["valid"], strict=True):
        gray = np.clip(np.rint((a.astype(float) - 15) * 255 / 185), 0, 255).astype("u1")
        tiles.append(np.where(valid[..., None], gray[..., None], MISSING).astype("u1"))
    valid = d["valid"][2]
    for key in ("baseline", "paired"):
        rgb = colors(np.where(valid, d[key][2], 0.0))
        rgb[~valid] = MISSING
        tiles.append(rgb)
    marks = np.where(d["labels"][..., None], MARK, BLANK).astype("u1")
    marks[~d["support"]] = MISSING
    tiles.append(marks)
    return tiles


class Atlas:
    def __init__(self):
        self.image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        self.pen = ImageDraw.Draw(self.image)

    def text(self, x, y, text, size, ink=PAPER, style="", anchor="lt", limit=None):
        face = font("DejaVuSerif" if style == "serif" else "DejaVuSans" + style, size)
        l, t, r, b = self.pen.textbbox((x, y), text, font=face, anchor=anchor)
        require(
            0 <= l < r <= WIDTH
            and 0 <= t < b <= HEIGHT
            and (limit is None or r - l <= limit),
            "Text overflow: " + text,
        )
        self.pen.text((x, y), text, fill=ink, font=face, anchor=anchor)

    def line(self, x, y, end, ink=RULE):
        self.pen.line((x, y, end, y), fill=ink, width=2)

    def header(self, pooled, fields):
        b = "-Bold"
        self.text(50, 39, "PHerc0500P2     /     HERCULANEUM FRAGMENT", 26, TEAL, b)
        self.text(45, 87, "Three scans of one fragment", 64, PAPER, "serif", limit=1060)
        self.text(
            50,
            180,
            "Pairing averages aligned predictions from 0° and 180° views.",
            30,
            SOFT,
            limit=1065,
        )
        self.pen.line((1132, 37, 1132, 205), fill=RULE, width=2)
        self.text(
            1180, 39, "9.362 µm AP      /      BASE  →  PAIRED", 26, SOFT, b, limit=685
        )
        self.text(1180, 86, f"{pooled['base']['ap']:.4f}", 62, PAPER, b)
        self.text(1445, 95, "→", 55, SOFT)
        self.text(1535, 86, f"{pooled['paired']['ap']:.4f}", 62, TEAL, b)
        self.text(
            1180,
            173,
            f"{pooled['n']:,} scored pixels   ·   {fields} fields planned",
            29,
            SOFT,
            limit=685,
        )
        self.line(48, 235, WIDTH - 48)
        self.text(48, 261, "REGION", 24, SOFT, b)
        self.text(48, 300, "Full AP", 27, PAPER, b)
        self.text(
            COLUMNS[0],
            261,
            f"CT PLANE {PLANE}    /    {(PLANE - 10) * 8.86:+.2f} µm FROM THE SURFACE",
            24,
            SOFT,
            b,
            limit=792,
        )
        self.text(
            COLUMNS[3], 261, "9.362 µm    /    17-PLANE INPUT", 24, TEAL, b, limit=524
        )
        self.text(COLUMNS[5], 261, "TRANSFERRED", 24, GOLD, b, limit=256)
        for i, title in enumerate(
            ["2.215 µm", "4.317 µm", "9.362 µm", "Base  ·  0°", "Paired", "Marks"]
        ):
            self.text(
                COLUMNS[i],
                300,
                title,
                28,
                (TEAL if i == 4 else GOLD if i == 5 else PAPER),
                b,
                limit=256,
            )

    def row(self, idx, field, region):
        y = TOP + STEP * idx
        b = "-Bold"
        self.text(47, y + 5, NAMES[idx], 57, PAPER, b)
        self.text(48, y + 85, "Base", 23, SOFT)
        self.text(48, y + 119, f"{region['base']['ap']:.4f}", 32, PAPER, b, limit=166)
        self.text(48, y + 177, "Paired", 23, SOFT)
        self.text(48, y + 211, f"{region['paired']['ap']:.4f}", 32, TEAL, b, limit=166)
        for x, rgb in zip(COLUMNS, cells(field), strict=True):
            tile = Image.fromarray(rgb).resize((SIZE, SIZE), Image.Resampling.NEAREST)
            self.image.paste(tile, (x, y))
        if idx < len(NAMES) - 1:
            self.line(48, y + SIZE + 7, 194)

    def footer(self):
        y = 1451
        bar_end = 48 + round(500 / 8.86 * SIZE / 128) - 1
        self.line(48, y + 16, bar_end, PAPER)
        for x in (48, bar_end):
            self.pen.line((x, y + 9, x, y + 23), fill=PAPER, width=3)
        self.text(178, y + 3, "0.5 mm", 26)
        self.text(352, y + 3, "CT    15", 26, SOFT)
        ramp = np.broadcast_to(np.linspace(0.0, 1.0, 194), (24, 194))
        self.image.paste(
            Image.fromarray(np.rint(ramp * 255).astype("u1")), (462, y + 4)
        )
        self.text(672, y + 3, "200", 26, SOFT)
        self.text(793, y + 3, "Score    0", 26, SOFT)
        self.image.paste(Image.fromarray(colors(ramp)), (937, y + 4))
        self.text(1145, y + 3, "1", 26, SOFT)
        for x, ink, label in [
            (1220, MISSING, "Missing"),
            (1440, MARK, "Mark"),
            (1628, BLANK, "Unmarked"),
        ]:
            self.pen.rectangle(
                (x, y + 3, x + 26, y + 29), fill=ink, outline=SOFT, width=1
            )
            self.text(x + 40, y + 3, label, 26, SOFT)
        self.line(48, 1506, WIDTH - 48)
        self.text(
            48,
            1533,
            "One preselected field per region. Average precision (AP) uses all scored, supervised pixels per region or overall.",
            29,
            PAPER,
            limit=1820,
        )
        self.text(
            48,
            1581,
            "Agreement with transferred annotations only. No reading of text is implied.",
            25,
            SOFT,
        )
        self.text(
            WIDTH - 48,
            1581,
            "Vesuvius Challenge   ·   CC BY-NC 4.0",
            25,
            SOFT,
            anchor="rt",
        )

    def png(self):
        out = BytesIO()
        self.image.save(out, "PNG")
        return out.getvalue()


def build(root=ROOT):
    root = Path(root)
    plan = json.loads((root / "plan.json").read_bytes())
    primary = json.loads((root / "metrics.json").read_bytes())["primary"]
    check_metrics(plan, primary)
    rows = ordered(plan)
    fig = Atlas()
    fig.header(primary["pooled"], len(plan["fields"]))
    for idx, (name, row, region) in enumerate(
        zip(NAMES, rows, primary["regions"], strict=True)
    ):
        with np.load(
            root / "examples" / (name + ".npz"), allow_pickle=False
        ) as archive:
            require(len(archive.files) == len(SPECS), "Unexpected number of arrays")
            data = check_field(dict(archive), row)
        fig.row(idx, data, region)
    fig.footer()
    return fig.png()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="Write a new PNG")
    action.add_argument(
        "--verify", action="store_true", help="Compare with comparison.png"
    )
    a = p.parse_args()
    try:
        payload = build(a.root)
        if a.verify:
            require(
                (a.root / "comparison.png").read_bytes() == payload,
                "Comparison PNG differs",
            )
        else:
            with a.output.open("xb") as f:
                f.write(payload)
        print(
            "verified" if a.verify else "wrote",
            len(payload),
            sha256(payload).hexdigest(),
        )
    except (OSError, ValueError, KeyError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
