"""Draw all ten retrospective regions from verified half-turn predictions."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import find_objects, label

import eight_eval
import nine_eval
from bridge_figure import font
from eight_data import digest
from nine_regions import load_overlap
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
from p2_prior import SEGMENT
from p2_rank import rank
from p2_regions import EXCLUDED, FALL, OUTSIDE, difference

PIN = "35b9a42c1e6d1692dfabe37c857f2890644d7e594f1f46551336923fadeef304"
SCROLLS = ("PHerc0009B", "PHerc0841")
BOLD = "-Bold"
WIDTH, HEIGHT = 3472, 3300
LEFT = (72, 1784)
STEP = 533
START = 397
CELL = 390
COL = 408
TILE = 402
LUT = colors(np.linspace(0.0, 1.0, 4097))
SIGNED = difference(np.linspace(-0.2, 0.2, 4097))


def check(reference, y, base, paired):
    require(
        (y.size, int(y.sum())) == (reference["n"], reference["positives"]),
        "Unmatched prior coverage",
    )
    for variant, data in (("base", base), ("paired", paired)):
        result = rank(y, data)
        require(
            all(
                x is not None and abs(reference[variant][m] - x) < 2e-14
                for m, x in result.items()
            ),
            "Prior ranking changed",
        )
    return reference["base"]["ap"], reference["paired"]["ap"]


def raster(a, origins):
    """Stitch disjoint 128-pixel rectangles in original level-2 row/column order."""
    rc = np.asarray(origins, dtype=int)
    require(
        a.shape == (len(rc), 128, 128)
        and len(set(map(tuple, rc))) == len(rc)
        and np.all(rc >= 0)
        and np.all(rc % 128 == 0),
        "Bad tile identity",
    )
    coords = rc - rc.min(axis=0)
    out = np.zeros(coords.max(axis=0) + 128, a.dtype)
    for (r, c), v in zip(coords, a, strict=True):
        out[r : r + 128, c : c + 128] = v
    return out


def panels(area, keep, marks, base, paired):
    """Four registered panels. Class masks never alter the score window."""
    h, w = area.shape
    factor = min((CELL - 12) / w, (TILE - 12) / h)
    size = (round(w * factor), round(h * factor))

    def fit(rgb):
        rgb[~area] = OUTSIDE
        rgb[area & ~keep] = EXCLUDED
        small = Image.fromarray(rgb).resize(size, Image.Resampling.BOX)
        tile = Image.new("RGB", (CELL, TILE), OUTSIDE)
        tile.paste(small, ((CELL - size[0]) // 2, (TILE - size[1]) // 2))
        return tile

    def index(a):
        return np.rint(np.clip(a, 0, 1) * 4096).astype(np.int32)

    return (
        fit(np.where(marks[..., None], MARK, BLANK).astype("u1")),
        fit(LUT[index((base - 0.20) / 0.60)]),
        fit(LUT[index((paired - 0.20) / 0.60)]),
        fit(SIGNED[index((paired - base) / 0.40 + 0.50)]),
    )


def segment(inputs, seg, data, report):
    mask = data["mask"]
    origins = data["origins"]
    y = data["labels"]
    keep = mask & np.logical_and.reduce(list(data["valid"].values()))
    with np.load(inputs / (seg + ".npz"), allow_pickle=False) as f:
        scores = {k: f[k] for k in ("isolated", "base", "turn", "paired")}
    require(
        {k: digest(v) for k, v in scores.items()} == report["sha256"]
        and all(
            v.shape == mask.shape and v.dtype == np.float32 for v in scores.values()
        ),
        "Prior prediction hashes differ",
    )
    base, paired = scores["base"], scores["paired"]
    require(
        np.array_equal(base, data["overlap"]["guard"])
        and np.array_equal(scores["isolated"][keep], data["fixed"]["guard"][keep])
        and np.array_equal(paired, (base + scores["turn"]) * np.float32(0.5)),
        "Wrong baseline or mixture",
    )

    # Label before removing unusable rays. The dense canvas gives an independent
    # check on the tile-boundary connectivity used by p2_prior.evaluate.
    regions, n = label(raster(mask, origins))
    require(n == len(report["regions"]), "Region count mismatch")
    low = np.min(origins, axis=0)
    good, truth, first, second = [raster(a, origins) for a in (keep, y, base, paired)]
    combined = (y[keep], base[keep], paired[keep])
    check(report["pooled"], *combined)
    result = []
    for i, (box, table) in enumerate(
        zip(find_objects(regions), report["regions"], strict=True), 1
    ):
        top, left = (int(x.start + y) for x, y in zip(box, low, strict=True))
        area = regions[box] == i
        require(
            [top, left + int(np.argmax(area[0]))] == table["first"],
            "Different registered origin",
        )
        take = area & good[box]
        ap = check(table, truth[box][take], first[box][take], second[box][take])
        result.append(
            {
                "segment": seg,
                "origin": (top, left),
                "shape": area.shape,
                "n": table["n"],
                "positive": table["positives"],
                "ap": ap,
                "tiles": panels(area, take, truth[box], first[box], second[box]),
            }
        )
    return result, combined


def groups(nine_cache, eight_cache):
    _, fixed, valid, y, mask, origins = nine_eval.arrays(nine_cache, False)
    context, _ = load_overlap(y.shape, valid)
    yield (
        SCROLLS[0],
        {
            SEGMENT: {
                "mask": mask,
                "labels": y,
                "valid": valid,
                "origins": origins,
                "overlap": context,
                "fixed": fixed,
            }
        },
    )
    yield SCROLLS[1], eight_eval.arrays(eight_cache, False)


def load(inputs, nine_cache, eight_cache):
    raw = (ROOT / "prior.json").read_bytes()
    require(sha256(raw).hexdigest() == PIN, "Unexpected prior receipt")
    prior = json.loads(raw)
    rows = []
    for name, group in groups(nine_cache, eight_cache):
        record = prior[name]
        require(set(group) == set(record["segments"]), "Segment list changed")
        stats = []
        j = 0
        for seg in sorted(group):
            subset, values = segment(inputs, seg, group[seg], record["segments"][seg])
            stats.append(values)
            for entry in subset:
                j += 1
                rows.append({**entry, "scroll": name, "number": j})
        require(j == (3 if name == SCROLLS[0] else 7), "Incomplete study")
        check(record["pooled"], *(np.concatenate(v) for v in zip(*stats, strict=True)))
    return rows, prior


class Sheet:
    def __init__(self):
        self.image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        self.pen = ImageDraw.Draw(self.image)

    def text(self, x, y, s, size, ink=PAPER, style="", anchor="lt", limit=WIDTH):
        face = font("DejaVuSerif" if style == "serif" else "DejaVuSans" + style, size)
        l, t, r, b = self.pen.textbbox((x, y), s, font=face, anchor=anchor)
        require(
            0 <= l < r <= WIDTH and 0 <= t < b <= HEIGHT and r - l <= limit,
            "Text overflow " + s,
        )
        self.pen.text((x, y), s, fill=ink, font=face, anchor=anchor)

    def rule(self, y):
        self.pen.line((72, y, WIDTH - 74, y), fill=RULE, width=3)

    def column(self, x, y, c, text, size, ink=PAPER):
        self.text(x + COL * c + CELL // 2, y, text, size, ink, BOLD, "mt", CELL)

    def header(self, prior):
        self.text(
            72,
            47,
            "RETROSPECTIVE     /     TWO SCROLLS     /     ALL TEN REGIONS",
            40,
            TEAL,
            BOLD,
        )
        self.text(
            68,
            114,
            "Ink scores before and after pairing",
            90,
            PAPER,
            "serif",
            limit=1850,
        )
        self.text(
            72,
            237,
            "Both passes use the same CT. Pairing averages aligned 0° and 180° scores.",
            41,
            SOFT,
            limit=1850,
        )
        self.pen.line((1960, 46, 1960, 270), fill=RULE, width=3)
        self.text(
            2020,
            46,
            "POOLED AVERAGE PRECISION    /    BEFORE  →  AFTER",
            36,
            SOFT,
            BOLD,
            limit=1370,
        )
        for j, name in enumerate(SCROLLS):
            row = prior[name]["pooled"]
            y = 116 + j * 87
            self.text(2020, y, name, 52, PAPER, BOLD)
            self.text(2530, y, f"{row['base']['ap']:.4f}", 54, PAPER, BOLD)
            self.text(2808, y, "→", 54, SOFT)
            self.text(2940, y, f"{row['paired']['ap']:.4f}", 54, TEAL, BOLD)
        self.rule(304)
        for x in LEFT:
            for j, (s, ink) in enumerate(
                [
                    ("Marks", GOLD),
                    ("Before  ·  0°", PAPER),
                    ("After  ·  paired", TEAL),
                    ("After − before", PAPER),
                ]
            ):
                self.column(x, 333, j, s, 42, ink)
        self.pen.line((1735, 330, 1735, START + STEP * 5 - 21), fill=RULE, width=3)

    def region(self, index, row):
        x = LEFT[index // 5]
        top = START + STEP * (index % 5)
        name = row["scroll"]
        sample_color = "#a8d2ff" if name == SCROLLS[0] else TEAL
        self.text(
            x,
            top,
            f"{name}   /   {row['number']:02}",
            38,
            sample_color,
            BOLD,
            limit=406,
        )
        self.text(x + 446, top + 1, row["segment"], 37, SOFT, limit=356)
        r, c = row["origin"]
        self.text(x + 854, top + 1, f"r {r}   c {c}", 37, SOFT, limit=355)
        self.text(
            x + 3 * COL + CELL, top + 1, f"{row['n']:,} pixels", 37, SOFT, "", "rt", 369
        )
        for j, tile in enumerate(row["tiles"]):
            self.image.paste(tile, (x + j * COL, top + 52))
        before, after = row["ap"]
        delta = after - before
        y = top + 470
        self.column(x, y, 0, f"{row['positive']:,} marked", 36, GOLD)
        self.column(x, y, 1, f"AP  {before:.4f}", 40)
        self.column(x, y, 2, f"AP  {after:.4f}", 40, TEAL)
        self.column(
            x,
            y,
            3,
            f"{delta:+.4f} AP".replace("-", "−"),
            40,
            TEAL if delta >= 0 else FALL,
        )

    def footer(self):
        self.rule(3063)
        self.text(72, 3108, "Score", 39, PAPER, BOLD)
        self.text(234, 3108, "≤0.20", 39, SOFT)
        bar = np.broadcast_to(np.linspace(0.0, 1.0, 314), (35, 314))
        self.image.paste(Image.fromarray(colors(bar)), (393, 3108))
        self.text(728, 3108, "≥0.80", 39, SOFT)
        self.text(945, 3108, "Change", 39, PAPER, BOLD)
        self.text(1150, 3108, "−0.20", 39, SOFT)
        self.image.paste(Image.fromarray(difference((bar - 0.5) * 0.40)), (1300, 3108))
        self.text(1645, 3108, "+0.20", 39, SOFT)
        for x, ink, text in [
            (1898, MARK, "Marked"),
            (2190, BLANK, "Unmarked"),
            (2550, EXCLUDED, "Missing"),
            (2868, OUTSIDE, "Outside region"),
        ]:
            self.pen.rectangle((x, 3108, x + 36, 3144), fill=ink, outline=SOFT, width=2)
            self.text(x + 56, 3108, text, 39, SOFT)
        self.text(
            72,
            3184,
            "Each group shows one complete region at its own scale. Segment IDs and zero-based crop origins identify the registered positions.",
            40,
            PAPER,
            limit=3310,
        )
        self.text(
            72,
            3253,
            "AP measures agreement with published marks on each study’s common support. Changes clip at ±0.20.",
            34,
            SOFT,
            limit=2395,
        )
        self.text(
            WIDTH - 74,
            3253,
            "Vesuvius Challenge   ·   CC BY-NC 4.0",
            34,
            SOFT,
            "",
            "rt",
        )

    def png(self):
        out = BytesIO()
        self.image.save(out, "PNG")
        return out.getvalue()


def draw(rows, prior):
    sheet = Sheet()
    sheet.header(prior)
    for i, row in enumerate(rows):
        sheet.region(i, row)
    sheet.footer()
    return sheet.png()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "nine-cache", "eight-cache"):
        p.add_argument("--" + name, required=True, type=Path)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="Write a new PNG")
    action.add_argument(
        "--verify", action="store_true", help="Check results/p2/scrolls.png"
    )
    a = p.parse_args()
    if a.output and a.output.exists():
        p.error("Output already exists")
    try:
        raw = draw(*load(a.inputs, a.nine_cache, a.eight_cache))
        if a.verify:
            require(
                raw == (ROOT / "scrolls.png").read_bytes(), "Retrospective PNG differs"
            )
        else:
            with a.output.open("xb") as f:
                f.write(raw)
        print("verified" if a.verify else "wrote", len(raw), sha256(raw).hexdigest())
    except (OSError, KeyError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
