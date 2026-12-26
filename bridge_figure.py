"""Draw the plane-4 PHerc0841 guide from three local kits and the pinned bicubic maps."""

import argparse
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import bridge_view as viewer
import bridge_volume as kit
from bridge_depth import plan

PANEL = 384
COLUMNS = (112, 522, 932, 1342)
WIDTH = 1780
HEIGHT = 2448
J = 4
CURSOR = 64
RADIUS = 24
MINT = "#74e4c3"
AMBER = "#ffc178"
PAPER = "#edf4f5"
MUTED = "#afc0cd"
BG = "#0c1219"
RULE = "#354652"
FONTS = {
    "DejaVuSans": "b4c632e3cdf9acc7f28758fb5a323c8524d7fc6660d46904d9b6cbe2809c419c",
    "DejaVuSans-Bold": "e1d733afbbfce842a1b43dced0c9885a76a4e67290dc7e690c4e9b76ebfc7d23",
    "DejaVuSerif": "a52c2a69dfc93d0b511b98c1019a57eb3d6a62d328bdf1387f00851b02e3a315",
}
# XYZ origins and reconstructed donor array hashes, verified by bridge_audit.py.
CROPS = {
    "A": (
        [4068, 4070, 13147],
        "6c3936b22d3e9eb8261823df6447bd05eeb5270c6101ee36a12d332e46edf9f4",
    ),
    "B": (
        [3804, 3072, 12789],
        "c8e63fa03bcd060bee1ffc352e34c92b940c5b7ff92ca8d6c8d4b5509cb6a8a5",
    ),
    "C": (
        [3997, 3195, 13292],
        "ce6230862b89d7cf156cd842d5a338fcecaa3b248cc41082f3003ca8294cbbb9",
    ),
}


@lru_cache
def font(name, size):
    probe = ImageFont.truetype(name + ".ttf", size)
    payload = Path(probe.path).read_bytes()
    kit.require(
        sha256(payload).hexdigest() == FONTS[name], "Use the pinned DejaVu font " + name
    )
    return ImageFont.truetype(
        BytesIO(payload), size, layout_engine=ImageFont.Layout.BASIC
    )


def gray(a):
    """Same 15–200 display window as the browser, with nearest-pixel enlargement."""
    values = np.clip(np.rint((a.astype(float) - 15) * 255 / 185), 0, 255).astype("u1")
    return Image.fromarray(values).resize(
        (PANEL, round(PANEL * len(a) / a.shape[1])), Image.Resampling.NEAREST
    )


def section(volume, origin, p, n, d):
    """Nearest native Z. Keep the fractional XY origin when projecting each arrow."""
    center = np.rint(p).astype(int)
    x, y, z = center - np.asarray(origin)
    k = RADIUS
    kit.require(
        0 <= z < len(volume)
        and k <= x < volume.shape[2] - k
        and k <= y < volume.shape[1] - k,
        "XY outside CT crop",
    )
    slab = volume[z, y - k : y + k + 1, x - k : x + k + 1]
    # A native pixel occupies the interval [i, i+1), with its center at i+.5.
    scale = PANEL / len(slab)
    base = (p[:2] - center[:2] + k + 0.5) * scale
    move = n[:2].astype(float) * d * scale / 9.366
    return slab, center, np.stack([base, base - move, base + move])


def inputs(root, site):
    key = site + "-bicubic"
    data = viewer.load(viewer.ROOT / "view-data" / (key + ".npz"), viewer.PINS[key])
    meta, volume, ref = kit.load(root / site)
    origin, pin = CROPS[site]
    kit.require(
        meta["site"] == site
        and meta["donor_origin_xyz"] == origin
        and meta["donor_sha256"] == pin
        and np.array_equal(data["reference"], ref),
        "Wrong fixture for pinned ray geometry",
    )
    plane = viewer.planes()[J]
    p, n = (data[k][CURSOR, CURSOR] for k in ("xyz", "normal"))
    return data, section(volume, origin, p, n, plane["study_um"])


def arrow(draw, start, end, color):
    vec = end - start
    unit = vec / np.linalg.norm(vec)
    perp = np.array([-unit[1], unit[0]])

    def xy(point):
        return tuple(map(int, np.rint(point)))

    for width, reach, fill in ((11, 22, BG), (6, 16, color)):
        shoulder = end - unit * reach
        tip = end + (unit * 3 if fill == BG else 0)
        draw.line([xy(start), xy(end - unit * 8)], fill=fill, width=width)
        draw.polygon(
            [xy(tip), xy(shoulder + perp * width), xy(shoulder - perp * width)],
            fill=fill,
        )


class Guide:
    def __init__(self):
        self.image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        self.pen = ImageDraw.Draw(self.image)

    def label(
        self, x, y, text, size, color=PAPER, style="", anchor="lt", limit=None, stroke=0
    ):
        face = font("DejaVuSerif" if style == "serif" else "DejaVuSans" + style, size)
        options = {"font": face, "anchor": anchor, "stroke_width": stroke}
        l, t, r, b = self.pen.textbbox((x, y), text, **options)
        kit.require(
            l >= 0
            and t >= 0
            and r < WIDTH
            and b < HEIGHT
            and (limit is None or r - l <= limit),
            "Text overflow: " + text,
        )
        self.pen.text((x, y), text, fill=color, stroke_fill=BG, **options)

    def rule(self, y):
        self.pen.line((50, y, WIDTH - 54, y), fill=RULE, width=2)

    def header(self):
        self.label(51, 37, "PHerc0841    /    CT DEPTH GUIDE", 26, MINT, "-Bold")
        self.label(
            WIDTH - 54, 37, "BICUBIC    ·    STUDY PLANE 4", 25, MUTED, "-Bold", "rt"
        )
        self.label(47, 91, "Which way through the sheet?", 67, PAPER, "serif")
        self.label(
            51,
            185,
            "Flipping the normal brings the donor CT into closer agreement with the fine scan in these three fields.",
            29,
            MUTED,
        )
        self.rule(243)
        for x, (title, sub, color) in zip(
            COLUMNS,
            [
                ("Fine reference", "Pooled layers 29–32", PAPER),
                ("Unflipped", "File 17   ·   +56.47 µm", AMBER),
                ("Flipped", "File 17   ·   −56.47 µm", MINT),
                ("Donor XY", "X right   ·   Y down", PAPER),
            ],
            strict=True,
        ):
            self.label(x, 274, title, 35, color, "-Bold", limit=PANEL)
            self.label(x, 326, sub, 26, MUTED, limit=PANEL)

    def field(self, site, top, data, cross):
        self.label(49, top + 6, site, 49, PAPER, "-Bold")
        y = top + 398
        for x, key, color in zip(
            COLUMNS[:3],
            ("reference", "unflipped", "flipped"),
            (PAPER, AMBER, MINT),
            strict=True,
        ):
            a = data[key]
            self.image.paste(gray(a[J]), (x, top))
            self.image.paste(gray(a[:, CURSOR, :]), (x, y))
            # Open ring so the cursor does not paint over the sampled pixel.
            mid = 3 * CURSOR + 1
            for width, fill in ((7, BG), (3, color)):
                self.pen.ellipse(
                    (x + mid - 12, top + mid - 12, x + mid + 12, top + mid + 12),
                    outline=fill,
                    width=width,
                )
            for u in (top + mid, y + 3 * J + 1):
                self.pen.polygon(
                    [(x - 12, u - 6), (x - 12, u + 6), (x - 2, u)], fill=color
                )
            self.pen.line((x + mid, y - 6, x + mid, y - 1), fill=color, width=3)
            if key == "reference":
                self.label(x, y + 79, viewer.SITES[site][0], 25, MUTED, limit=PANEL)
            else:
                r = viewer.pearson(a, data["reference"])
                self.label(
                    x,
                    y + 77,
                    f"Stack r   {r:.3f}".replace("-", "−"),
                    28,
                    color,
                    "-Bold",
                    limit=PANEL,
                )
        slab, center, ray = cross
        x = COLUMNS[3]
        self.image.paste(gray(slab), (x, top))
        base, unflipped, flipped = ray + [x, top]
        arrow(self.pen, base, unflipped, AMBER)
        arrow(self.pen, base, flipped, MINT)
        cx, cy = map(int, np.rint(base))
        self.pen.ellipse(
            (cx - 8, cy - 8, cx + 8, cy + 8), fill=PAPER, outline=BG, width=3
        )
        length = round(100 / 9.366 * PANEL / len(slab))
        bar = (x + 22, top + PANEL - 24, x + 22 + length, top + PANEL - 24)
        for width, color in ((10, BG), (5, PAPER)):
            self.pen.line(bar, width=width, fill=color)
        self.label(x + 21, top + PANEL - 62, "100 µm", 23, PAPER, "-Bold", stroke=2)
        self.label(x, y + 4, f"Z  {center[2]}", 26, PAPER, "-Bold", limit=PANEL)
        self.label(
            x, y + 48, f"X  {center[0]}     Y  {center[1]}", 25, MUTED, limit=PANEL
        )
        self.label(x, y + 81, "Nearest donor voxel", 23, MUTED, limit=PANEL)
        self.rule(top + 528)

    def footer(self):
        self.label(
            51,
            2044,
            "The rings mark row 64, column 64. Arrows project both sample directions onto the nearest donor XY slice.",
            27,
            MUTED,
        )
        self.label(
            51,
            2086,
            "Strips show row 64 from plane 0 to 20. Stack r is the Pearson correlation with all 21 fine reference planes.",
            27,
            MUTED,
        )
        self.rule(2146)
        self.label(
            51,
            2171,
            "Match the 21 depths from either 82-file render",
            34,
            PAPER,
            "-Bold",
        )
        self.label(
            51,
            2225,
            "Use zero-based indices. To match plane 4, take flipped file 17 or unflipped file 64.",
            27,
            MUTED,
        )
        recipe = plan()
        track = range(21)
        x0 = 382
        step = 65
        x = x0 + J * step
        self.pen.rounded_rectangle(
            (x - 31, 2261, x + 31, 2387), radius=9, fill="#254354"
        )
        for i, (name, seq, color) in enumerate(
            [
                ("Study plane", track, PAPER),
                ("Flipped file", recipe["forward"], MINT),
                ("Unflipped file", recipe["reverse"], AMBER),
            ]
        ):
            y = 2270 + 43 * i
            self.label(51, y, name, 26, color, "-Bold")
            for k, val in enumerate(seq):
                self.label(
                    x0 + k * step,
                    y,
                    str(val),
                    26,
                    color,
                    "-Bold" if k == J else "",
                    "mt",
                )
        self.label(
            51,
            2408,
            "Vesuvius Challenge and contributors    ·    CC BY-NC 4.0",
            22,
            MUTED,
        )
        self.label(
            WIDTH - 54,
            2408,
            "CT window 15–200    ·    Sign depends on surface orientation",
            22,
            MUTED,
            anchor="rt",
        )


def build(root):
    page = Guide()
    page.header()
    for i, site in enumerate(CROPS):
        page.field(site, 380 + 552 * i, *inputs(root, site))
    page.footer()
    buffer = BytesIO()
    page.image.save(buffer, format="PNG")
    return buffer.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        required=True,
        type=Path,
        help="directory containing local kits A, B and C",
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--verify", action="store_true")
    g.add_argument("--output", type=Path, help="new PNG file")
    args = p.parse_args()
    raw = build(args.root)
    if args.verify:
        kit.require(
            raw == (viewer.ROOT / "guide.png").read_bytes(), "PNG differs from release"
        )
    else:
        with args.output.open("xb") as f:
            f.write(raw)
    print("guide.png", sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
