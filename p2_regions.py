"""Rebuild the post hoc PHerc0500P2 comparison from four public TIFF archives."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import tifffile
from PIL import Image, ImageDraw
from scipy.ndimage import find_objects, label

from bridge_figure import font
from p2_figure import (
    BG,
    BLANK,
    GOLD,
    MARK,
    PAPER,
    ROOT,
    RULE,
    SOFT,
    TEAL,
    colors,
    require,
)

PINS = {
    "plan.json": "3bb703c8092bf17fd6d3c17ac8810f06fd41338428c742237665b6543bd83133",
    "metrics.json": "b01e4ab79640eb41af7b5b0e4df32ea1a2de83539fc32f8fa1813bacc0372aa5",
    "maps-fine.zip": "0eef35caa5de31238c35df14adc9473a39515021fbce46a7948f0a62c2ab49aa",
    "maps-mid.zip": "80f1edfc7c909dcf07e7089eeb2c7a823b7b520cad042e584b76d51d4c48f276",
    "maps-coarse.zip": "975c84bcec56945405256cea786dfa97dfaef1c872c6d2ac182a1849f54c95fb",
    "maps-point.zip": "b76d9bfacdb1e7470ede5f56656ad36258767ea9e7afe888f23f3b5f3fa0507b",
}
SHAPE = (6190, 3470)
COLUMNS = (
    ("fine", "paired"),
    ("mid", "paired"),
    ("coarse", "base"),
    ("coarse", "paired"),
)
OUTSIDE = (39, 51, 64)
EXCLUDED = (155, 129, 205)
FALL = (255, 137, 82)
FLAT = (17, 27, 40)
RISE = (89, 228, 210)
WIDTH = 3336
HEIGHT = 3194
PANEL = 462
CONTENT = 534
TILE = 550
START = 432
STEP = 627
X = (330, 833, 1313, 1816, 2296, 2799)
BOLD = "-Bold"


def pinned(name):
    data = (ROOT / name).read_bytes()
    require(sha256(data).hexdigest() == PINS[name], "Changed input " + name)
    return data


def array(z, manifest, name):
    key = name + ".tif"
    raw = z.read(key)
    require(sha256(raw).hexdigest() == manifest["sha256"][key], "Bad TIFF digest")
    a = tifffile.imread(BytesIO(raw))
    require(a.shape == SHAPE and a.dtype == np.uint8, "Unexpected TIFF geometry")
    if name in ("marks", "support", "valid"):
        require(((a == 0) | (a == 255)).all(), "Nonbinary mask")
        return a != 0
    return a


def load():
    plan = json.loads(pinned("plan.json"))
    metrics = json.loads(pinned("metrics.json"))
    require(
        metrics["shared"] == 2809338 and metrics["primary"]["pooled"]["n"] == 2811313,
        "Different comparison populations",
    )
    images = {}
    for view in ("fine", "mid", "coarse", "point"):
        with ZipFile(BytesIO(pinned("maps-" + view + ".zip"))) as z:
            metadata = json.loads(z.read("manifest.json"))
            require(
                metadata["sample"] == "PHerc0500P2"
                and metadata["segment"] == "20250825181859--1"
                and metadata["axes"] == "YX"
                and metadata["view"] == view
                and metadata["origin_rc"] == [0, 0]
                and metadata["shape_rc"] == list(SHAPE)
                and metadata["origins_rc"] == [a["origin"] for a in plan["fields"]],
                "Unmatched map coordinates",
            )
            if view == "fine":
                support = array(z, metadata, "support")
                marks = array(z, metadata, "marks")
                require(not (marks & ~support).any(), "Outside mark")
                shared = support.copy()
            else:
                require(
                    np.array_equal(support, array(z, metadata, "support"))
                    and np.array_equal(marks, array(z, metadata, "marks")),
                    "Unmatched marks",
                )
            shared &= array(z, metadata, "valid")
            for k, variant in COLUMNS:
                if view == k:
                    images[k, variant] = array(z, metadata, variant)
    regions, n = label(support)
    require(n == 4, "Wrong connected region count")
    for row in plan["fields"]:
        r, c = row["origin"]
        a = regions[r : r + 128, c : c + 128]
        require(
            int(np.count_nonzero(a)) == row["n"] and np.all(a[a != 0] == row["region"]),
            "Changed region identity",
        )
    return metrics, regions, shared, marks, images


def summary(metrics, index, n, positive):
    """Use full precision AP values from the common tables, never rank TIFF bytes."""
    result = []
    for k, variant in COLUMNS:
        group = metrics["common"][k]
        row = group["pooled"] if index is None else group["regions"][index]
        require(
            (n, positive) == (row["n"], row["positives"]), "Unmatched region population"
        )
        value = row[variant]["ap"]
        require(0 <= value <= 1, "Invalid AP")
        result.append(value)
    return result


def score_palette():
    # One linear score window for every method, including every region.
    return colors(np.clip((np.arange(256) / 255.0 - 0.20) / 0.60, 0, 1))


def difference(q):
    """One diverging scale for signed differences of the released display bytes."""
    x = np.clip(np.asarray(q, dtype=float) / 0.20, -1, 1)
    ends = np.where(x[..., None] < 0, FALL, RISE)
    return np.rint(FLAT + np.abs(x)[..., None] * (ends - FLAT)).astype("u1")


def crop(rgb, inside, common):
    """Keep the whole region and uniform magnification within each row."""
    rgb[~inside] = OUTSIDE
    rgb[inside & ~common] = EXCLUDED
    h, w = inside.shape
    wide = round(w * CONTENT / h)
    require(1 <= wide <= PANEL, "Unexpected region aspect ratio")
    # Area-averaged RGB thumbnails preserve spatial coverage at thin mask gaps.
    rendered = Image.fromarray(rgb).resize((wide, CONTENT), Image.Resampling.BOX)
    tile = Image.new("RGB", (PANEL, TILE), OUTSIDE)
    tile.paste(rendered, ((PANEL - wide) // 2, (TILE - CONTENT) // 2))
    return tile


def panels(inside, common, marks, images):
    lookup = score_palette()
    yield crop(np.where(marks[..., None], MARK, BLANK).astype("u1"), inside, common)
    for key in COLUMNS:
        yield crop(lookup[images[key]], inside, common)
    # Cast before subtraction to keep losses negative.
    delta = images["coarse", "paired"].astype("i2") - images["coarse", "base"]
    yield crop(difference(np.arange(-255, 256) / 255.0)[delta + 255], inside, common)


class Plate:
    def __init__(self):
        self.image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        self.pen = ImageDraw.Draw(self.image)

    def text(self, x, y, s, size, color=PAPER, style="", anchor="lt", width=WIDTH):
        face = font("DejaVuSerif" if style == "serif" else "DejaVuSans" + style, size)
        l, t, r, b = self.pen.textbbox((x, y), s, anchor=anchor, font=face)
        require(
            0 <= l < r <= WIDTH and 0 <= t < b <= HEIGHT and r - l <= width,
            "Text overflow " + s,
        )
        self.pen.text((x, y), s, fill=color, anchor=anchor, font=face)

    def line(self, y, lo=72, hi=WIDTH - 75, ink=RULE, weight=3):
        self.pen.line((lo, y, hi, y), fill=ink, width=weight)

    def center(self, i, y, s, size, ink=PAPER, style=BOLD):
        self.text(X[i] + PANEL // 2, y, s, size, ink, style, "mt", PANEL)

    def stats(self, y, values, positive, big=False):
        size = 48 if big else 39
        self.center(0, y, f"{positive:,}", size, GOLD)
        for i, ap in enumerate(values, 1):
            self.center(i, y, f"AP  {ap:.4f}", size, TEAL if i == 4 else PAPER)
        delta = values[3] - values[2]
        self.center(
            5,
            y,
            f"{delta:+.4f} AP".replace("-", "−"),
            size,
            TEAL if delta >= 0 else FALL,
        )

    def header(self, values, total, positive):
        self.text(
            73,
            44,
            "PHerc0500P2    /    FOUR REGIONS    /    POST HOC COMPARISON",
            41,
            TEAL,
            BOLD,
        )
        self.text(
            69,
            116,
            "Marks and detector scores across three scans",
            82,
            PAPER,
            "serif",
            width=2360,
        )
        self.text(WIDTH - 75, 42, f"{total:,}", 76, PAPER, BOLD, "rt")
        self.text(WIDTH - 75, 146, "pixels in common", 41, SOFT, "", "rt")
        self.line(226)
        self.text(73, 270, "REGIONS", 36, SOFT, BOLD)
        self.text(73, 350, "Pooled", 44, PAPER, BOLD)
        for i, (top, bottom) in enumerate(
            (
                ("TRANSFERRED", "Marked pixels"),
                ("FINE   ·   2.215 µm", "Paired"),
                ("MID   ·   4.317 µm", "Paired"),
                ("COARSE   ·   9.362 µm", "Base  ·  0°"),
                ("COARSE   ·   9.362 µm", "Paired"),
                ("COARSE CHANGE", "Paired − base"),
            )
        ):
            self.center(i, 250, top, 32, SOFT)
            self.center(
                i, 294, bottom, 41, (GOLD if i == 0 else TEAL if i == 4 else PAPER)
            )
        self.stats(362, values, positive, True)

    def region(self, i, region_shape, n, positive, values, tiles):
        y = START + i * STEP
        self.text(69, y + 33, "ABCD"[i], 100, PAPER, BOLD)
        self.text(73, y + 199, f"{n:,}", 41, PAPER, BOLD, width=250)
        self.text(73, y + 257, "pixels", 36, SOFT)
        span = round(2000 / 8.86 * CONTENT / region_shape[0])
        self.line(y + 432, 73, 72 + span, PAPER, 5)
        for xx in (73, 72 + span):
            self.pen.line((xx, y + 418, xx, y + 446), fill=PAPER, width=4)
        self.text(73, y + 470, "2 mm", 37, SOFT)
        for x, tile in zip(X, tiles, strict=True):
            self.image.paste(tile, (x, y))
        self.stats(y + 565, values, positive)
        if i < 3:
            self.line(y + 607, 72, 293)

    def footer(self):
        self.line(2945)
        y = 2990
        self.text(72, y, "Score", 38, PAPER, BOLD)
        self.text(230, y, "≤0.20", 38, SOFT)
        bar = np.broadcast_to(np.linspace(0.0, 1.0, 314), (34, 314))
        self.image.paste(Image.fromarray(colors(bar)), (378, y))
        self.text(717, y, "≥0.80", 38, SOFT)
        self.text(922, y, "Change", 38, PAPER, BOLD)
        self.text(1128, y, "−0.20", 38, SOFT)
        self.image.paste(Image.fromarray(difference((bar - 0.5) * 0.4)), (1266, y))
        self.text(1601, y, "+0.20", 38, SOFT)
        for x, ink, text in [
            (1840, MARK, "Marked"),
            (2120, BLANK, "Unmarked"),
            (2464, EXCLUDED, "Missing"),
            (2756, OUTSIDE, "Outside region"),
        ]:
            self.pen.rectangle((x, y, x + 36, y + 36), fill=ink, outline=SOFT, width=2)
            self.text(x + 57, y, text, 38, SOFT)
        self.text(
            72,
            3069,
            "Average precision (AP) uses matched float32 scores. The change maps use 8-bit scores and clip at ±0.20.",
            41,
            PAPER,
            width=3189,
        )
        self.text(
            72,
            3142,
            "Rows use separate nominal scales. Pairing averages aligned 0° and 180° responses.",
            36,
            SOFT,
        )
        self.text(
            WIDTH - 75,
            3142,
            "Vesuvius Challenge   ·   CC BY-NC 4.0",
            36,
            SOFT,
            "",
            "rt",
        )

    def png(self):
        buf = BytesIO()
        self.image.save(buf, "PNG")
        return buf.getvalue()


def build():
    m, regions, shared, marks, images = load()
    n = int(shared.sum())
    positives = int(np.count_nonzero(marks & shared))
    require(
        (n, positives) == (m["shared"], m["shared_positive"]),
        "Invalid matched denominator",
    )
    fig = Plate()
    fig.header(summary(m, None, n, positives), n, positives)
    for i, box in enumerate(find_objects(regions)):
        area = regions[box] == i + 1
        good = area & shared[box]
        n = int(good.sum())
        positive = int(np.count_nonzero(marks[box] & good))
        tiles = panels(area, good, marks[box], {k: v[box] for k, v in images.items()})
        fig.region(i, area.shape, n, positive, summary(m, i, n, positive), tiles)
    fig.footer()
    return fig.png()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    a = p.add_mutually_exclusive_group(required=True)
    a.add_argument("--verify", action="store_true", help="Check results/p2/regions.png")
    a.add_argument("--output", type=Path, help="Write a new PNG")
    args = p.parse_args()
    if args.output and args.output.exists():
        p.error("Output already exists")
    try:
        data = build()
        if args.verify:
            require(
                data == (ROOT / "regions.png").read_bytes(), "Full-region image differs"
            )
        else:
            with args.output.open("xb") as f:
                f.write(data)
        print(
            "verified" if args.verify else "wrote", len(data), sha256(data).hexdigest()
        )
    except (ValueError, KeyError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
