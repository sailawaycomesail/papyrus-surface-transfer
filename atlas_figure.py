"""Make the map and two reference plates exclusively from the stored CT samples."""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from atlas_page import OUT, DATA, array, raw
from shift_figure import face

PAPER, INK, TEAL, SUB, DARK = "#f7f7f1", "#132f31", "#09685b", "#496360", "#152428"
COLORS = {
    "source": "#37eed4",
    "axial": "#c1aeff",
    "affine": "#ffc047",
    "profile": "#ff876a",
}
S = 2


class Art:
    def __init__(self, h):
        self.image = Image.new("RGB", (1440 * S, h * S), PAPER)
        self.p = ImageDraw.Draw(self.image)

    def text(self, x, y, s, pt=21, color=INK, style="Sans", anchor="lt"):
        bounds = self.p.textbbox(
            (x * S, y * S), str(s), font=face(style, pt), anchor=anchor
        )
        if not (
            0 <= bounds[0] < bounds[2] <= self.image.width
            and 0 <= bounds[1] < bounds[3] <= self.image.height
        ):
            raise ValueError("Off sheet: " + str(s))
        self.p.text(
            (x * S, y * S), str(s), font=face(style, pt), anchor=anchor, fill=color
        )
        return bounds

    def rule(self, x0, y0, x1, y1, color="#adbbb2", weight=1):
        self.p.line((x0 * S, y0 * S, x1 * S, y1 * S), fill=color, width=weight * S)

    def box(self, x, y, w, h, color):
        self.p.rectangle((x * S, y * S, (x + w) * S - 1, (y + h) * S - 1), fill=color)

    def badge(self, x, y, number):
        self.p.ellipse(
            ((x - 15) * S, (y - 15) * S, (x + 15) * S, (y + 15) * S), fill="#ecf4e9"
        )
        self.text(x, y, str(number), 16, INK, "Sans-Bold", "mm")

    def bytes(self):
        stream = BytesIO()
        self.image.resize(
            (self.image.width // 2, self.image.height // 2), Image.Resampling.LANCZOS
        ).save(stream, format="PNG")
        return stream.getvalue()


def photo(grey, mask=None):
    """Fixed display-only gain. No contrast fitting to the selected location."""
    im = Image.fromarray(
        np.clip(np.rint(grey.astype(float) * 1.55), 0, 255).astype("u1")
    ).convert("RGB")
    if mask is not None:
        im.paste(DARK, (0, 0, *im.size), Image.fromarray(255 - mask))
    return im


def map_figure():
    doc = raw(DATA / "landmark" / "cells.json")
    stress = raw(DATA / "landmark" / "dense.json")
    anchors = raw(DATA / "landmark" / "sections.json")
    root = OUT / "PHerc0343"
    q = raw(OUT / "index.json")["PHerc0343"]["stats"]
    r0, c0 = q["origin_rc"]
    if q["shape_rc"] != [107, 336]:
        raise ValueError("Expected complete scroll")
    mask = np.asarray(Image.open(root / "valid.png"))
    intensity = np.asarray(Image.open(root / "source-2.png"))
    # A 5 by 5 intensity mean per display pixel. Exactly four pixels per control interval.
    tiny = np.rint(intensity.reshape(428, 5, 1344, 5).mean(axis=(1, 3))).astype("u1")
    mini = photo(tiny, mask[::5, ::5])
    art = Art(854)
    art.text(
        48,
        32,
        "PHerc. 343    /    HISTORICAL CT    +    DECEMBER SUPPORT",
        18,
        TEAL,
        "Sans-Bold",
    )
    art.text(48, 73, "Where the 18 documented locations fall", 46, INK, "Serif")
    art.text(
        48,
        141,
        "Teal cells pass both dense checks. Orange cells pass the initial screen but have a failing interior sample.",
        22,
        SUB,
    )
    art.box(48, 188, 1344, 474, DARK)
    art.image.paste(
        mini.resize((1344 * S, 428 * S), Image.Resampling.NEAREST), (48 * S, 211 * S)
    )
    vals = {}
    for row in stress["rows"]:
        key = tuple(row["origin"])
        if vals.setdefault(key, row["accepted"]) != row["accepted"]:
            raise ValueError("Overlapping boxes disagree")
    if (
        len(vals) != len({(r, c) for r, c, _ in doc["accepted"]})
        or sum(vals.values()) != stress["accepted_cells"]
    ):
        raise ValueError("Incorrect dense totals")
    for (r, c), good in sorted(vals.items()):
        art.box(
            48 + (c - c0) * 4,
            211 + (r - r0) * 4,
            4,
            4,
            "#2ce3c0" if good else "#ff8c43",
        )
    labels = []
    for i, station in enumerate(anchors, 1):
        r, c = station["rc"]
        if station["title"] != "Box " + str(i):
            raise ValueError("Box order")
        x, y = 48 + (c - c0) * 4 + 2, 211 + (r - r0) * 4 + 2
        endy = 220 if i > 13 else 624
        endx = x + {8: -9, 9: -20, 10: -9, 11: -4, 12: 4, 13: 14}.get(i, 0)
        art.rule(x, y, endx, endy, "#162427", 3)
        art.rule(x, y, endx, endy, "#f3f4ed", 1)
        art.p.ellipse(
            ((x - 4) * S, (y - 4) * S, (x + 4) * S, (y + 4) * S),
            outline="#0f292c",
            width=2 * S,
            fill="white",
        )
        labels.append((endx, endy, i))
    for a in labels:
        art.badge(*a)
    art.text(
        48,
        692,
        "1,097 cells in 15 boxes pass all 800 samples per cell.",
        29,
        INK,
        "Sans-Bold",
    )
    art.text(
        48,
        743,
        "Boxes 16–18 have no clipped support. Numbers mark representative cells in the other boxes.",
        22,
        SUB,
    )
    art.rule(48, 790, 1392, 790)
    art.text(
        48,
        809,
        "Locations by Erwin Nieuwlaar  ·  Mesh 20261007213123  ·  Vesuvius Challenge CT and geometry  ·  CC BY-NC 4.0",
        18,
        SUB,
    )
    return art.bytes()


def choose(record):
    shape = record["stats"]
    positions = array(record["rc"], "<u2").reshape(-1, 2) + shape["origin_rc"]

    def count(t):
        return int((np.max(np.abs(positions - t["rc"]), axis=1) <= 12).sum())

    st = max((t for t in record["stations"] if t["title"] == "Grid sample"), key=count)
    (ix,) = np.where((positions == st["rc"]).all(1))
    return st, ix.item(), count(st)


def overlay(image, lines, shift, scale, method):
    pen = ImageDraw.Draw(image)
    for color, thick in [("#06171a", 4), (COLORS[method], 2)]:
        for a, b in lines:
            x, y = (
                ((np.asarray(a) - shift) * scale - 0.5).tolist(),
                ((np.asarray(b) - shift) * scale - 0.5).tolist(),
            )
            pen.line([tuple(x), tuple(y)], fill=color, width=thick * S)


def plate(sample):
    rec = raw(OUT / "index.json")[sample]
    st, ix, num = choose(rec)
    stats = rec["stats"]
    r, c = st["rc"]
    top, left = np.array([r, c]) - stats["origin_rc"] - 12
    corr = array(rec["corr"], "<f4").reshape(5, 5, -1)[2, :, ix]
    gain = stats["scores"][2]["comparison"]["variable"]
    path = OUT / sample
    art = Art(1032)
    name = "Scroll" if sample == "PHerc0343" else "Fragment"
    art.text(
        46,
        30,
        f"{name.upper()}    /    {sample}    ·    {stats['segment']}",
        18,
        TEAL,
        "Sans-Bold",
    )
    art.text(46, 68, "One piece of papyrus, three placements", 44, INK, "Serif")
    art.text(
        46,
        130,
        f"Cell {r}, {c}   ·   {num} of 625 surrounding cells available   ·   Each line connects a surface to its XY slice.",
        22,
        SUB,
    )
    art.rule(46, 176, 1394, 176)
    size = 328
    side = S * size
    bounds = tuple((int(v) * 20) for v in (left, top, left + 25, top + 25))
    mask = np.asarray(Image.open(path / "valid.png").crop(bounds))
    if int((mask > 0).sum()) != num * 400:
        raise ValueError("Inconsistent crop")
    for j, (m, label, idx) in enumerate(
        [
            ("source", "Historical", 0),
            ("axial", "Z shift", 2),
            ("affine", "Affine", 3),
            ("profile", "Profile", 4),
        ]
    ):
        x = 46 + 340 * j
        art.text(x, 201, label, 23, INK, "Sans-Bold")
        art.text(
            x + size,
            204,
            "Reference" if j == 0 else f"r {corr[idx]:.3f}",
            18,
            SUB,
            anchor="rt",
        )
        img = photo(
            np.asarray(Image.open(path / (m + "-2.png")).crop(bounds)), mask
        ).resize((side, side), Image.Resampling.BILINEAR)
        segments = st["lines"][m]
        overlay(
            img,
            [(p[:2], q[:2]) for p, q in segments],
            np.array([left, top]),
            side / 25,
            m,
        )
        img.paste(
            DARK,
            (0, 0, side, side),
            Image.fromarray(255 - mask).resize((side, side), Image.Resampling.NEAREST),
        )
        art.image.paste(img, (x * S, 242 * S))
        z = st["new" if j else "old"]
        art.text(
            x,
            584,
            ("Historical" if not j else "December") + f"  ·  Z {z['z']}",
            19,
            INK,
        )
        ct = photo(array(z["pixels"], "u1").reshape(148, 148)).resize(
            (side, side), Image.Resampling.NEAREST
        )
        overlay(
            ct,
            [(p[2:], q[2:]) for p, q in segments],
            np.array([-0.5, -0.5]),
            side / 148,
            m,
        )
        art.image.paste(ct, (x * S, 619 * S))
    art.text(
        46,
        965,
        "Top, 500 × 500 surface samples. Bottom, 148 × 148 CT voxels. The r values describe only the center cell.",
        20,
        SUB,
    )
    art.text(
        46,
        999,
        f"Across {gain['n']:,} comparable cells, {gain['profile_against']['affine']['wins']:,} favor profile over affine. Texture alone cannot establish sheet identity.",
        18,
        TEAL,
    )
    return art.bytes()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    flags = cli.add_mutually_exclusive_group(required=True)
    flags.add_argument("--verify", action="store_true")
    flags.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.output:
        args.output.mkdir()
    for name, s in [
        ("locations", None),
        ("scroll", "PHerc0343"),
        ("fragment", "PHerc0343P"),
    ]:
        blob = plate(s) if s else map_figure()
        if args.verify:
            if blob != (OUT / (name + ".png")).read_bytes():
                raise ValueError("Figure changed: " + name)
        else:
            (args.output / (name + ".png")).write_bytes(blob)
        print(name, len(blob))


if __name__ == "__main__":
    main()
