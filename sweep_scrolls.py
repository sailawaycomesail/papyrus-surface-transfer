"""Show the same five orientation schedules on all ten earlier validation regions."""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from bridge_figure import font
from eight_data import pin, read, require
from p2_figure import BG, BLANK, GOLD, MARK, PAPER, RULE, SOFT, TEAL, colors
from p2_figure import ROOT as P2
from p2_rank import rank
from p2_scrolls import PIN, SCROLLS, groups, raster
from PIL import Image, ImageDraw
from scipy.ndimage import find_objects, label

from sweep_previous import ROOT, read_maps
from w029_figure import BOLD, FALL, MISSING, MODES, OUTSIDE

WIDTH = 2752
MARGIN = 52
FIRST = 408
CELL, TILE = 366, 350
STEP = 385
ROW = 431
HEAD = 205
SECTION = 178
HEIGHT = HEAD + 2 * SECTION + 10 * ROW + 229
PALETTE = colors(np.linspace(0, 1, 4097))


def verify(values, row, old):
    """Use raw float32 scores for AP. Allow small differences across devices."""
    y = values["marks"]
    for ref in (row, old):
        require(
            (y.size, int(y.sum())) == (ref["n"], ref["positives"]),
            "Unmatched retrospective population",
        )
    for key in (*MODES, "pair"):
        ap = rank(y, values[key])["ap"]
        require(
            ap is not None and abs(ap - row[key]["ap"]) < 1e-5,
            "Changed retrospective AP for " + key,
        )
        if key in ("single", "pair"):
            previous = "base" if key == "single" else "paired"
            require(abs(ap - old[previous]["ap"]) < 1e-5, "Prior CPU ranking differs")


def panels(area, keep, scores, marks):
    """Scale each complete area once across methods, using the full score range."""
    h, w = area.shape
    scale = min((CELL - 12) / w, (TILE - 12) / h)
    size = (round(w * scale), round(h * scale))

    def fit(rgb):
        rgb[~area] = OUTSIDE
        rgb[area & ~keep] = MISSING
        img = Image.fromarray(rgb).resize(size, Image.Resampling.BOX)
        tile = Image.new("RGB", (CELL, TILE), OUTSIDE)
        tile.paste(img, ((CELL - size[0]) // 2, (TILE - size[1]) // 2))
        return tile

    result = []
    for key in MODES:
        values = np.rint(scores[key] * 4096).astype(np.int32)
        result.append(fit(PALETTE[values]))
    result.append(fit(np.where(marks[..., None], MARK, BLANK).astype("u1")))
    return result


def segment(folder, name, data, old, rows):
    """Label the original validation mask before imposing the shared geometry gate."""
    origins = list(map(tuple, data["origins"]))
    valid, maps, nwin = read_maps(folder, name, origins)
    require(np.array_equal(valid, data["valid"]["guard"]), "Wrong guard support")
    mask = data["mask"]
    keep = mask & np.logical_and.reduce(list(data["valid"].values()))
    require(
        all(
            a.shape == mask.shape
            and a.dtype == np.float32
            and a.min() >= 0
            and a.max() <= 1
            for a in maps.values()
        ),
        "Invalid score data",
    )
    sources = {k: maps[k] for k in (*MODES, "pair")}
    sources["marks"] = data["labels"]
    selected = {k: a[keep] for k, a in sources.items()}
    components, n = label(raster(mask, origins))
    require(n == len(old["regions"]) == len(rows), "Area count changed")
    low = np.min(origins, axis=0)
    good = raster(keep, origins)
    full = {k: raster(a, origins) for k, a in sources.items()}
    result = []
    for i, (box, row, before) in enumerate(
        zip(find_objects(components), rows, old["regions"], strict=True), 1
    ):
        area = components[box] == i
        top, left = (int(s.start + off) for s, off in zip(box, low, strict=True))
        require(
            row["id"] == i
            and row["source"] == name
            and [top, left + int(np.argmax(area[0]))] == before["first"],
            "Wrong segment, region or registered position",
        )
        inside = area & good[box]
        piece = {k: a[box] for k, a in full.items()}
        verify({k: a[inside] for k, a in piece.items()}, row, before)
        result.append((row, top, left, panels(area, inside, piece, piece["marks"])))
    return result, selected, nwin


def load(folder, nine_cache, eight_cache):
    """Recheck both pooled APs and all ten regions. Never combine different scrolls."""
    require(pin(P2 / "prior.json") == PIN, "Different earlier study")
    prior = read(P2 / "prior.json")
    metrics = read(ROOT / "previous.json")
    tables = []
    for name, group in groups(nine_cache, eight_cache):
        old, new = prior[name], metrics[name]
        require(set(group) == set(old["segments"]), "Unexpected segments")
        parts = []
        regions = []
        total = 0
        for key in sorted(group):
            rows = [r for r in new["regions"] if r["source"] == key]
            images, values, nwin = segment(
                folder, key, group[key], old["segments"][key], rows
            )
            parts.append(values)
            regions.extend(images)
            total += nwin
        require(
            len(regions) == len(new["regions"]) == (3 if name == SCROLLS[0] else 7)
            and total == new["windows"],
            "Missing region or overlap window",
        )
        verify(
            {k: np.concatenate([x[k] for x in parts]) for k in parts[0]},
            new["pooled"],
            old["pooled"],
        )
        tables.append((name, new["pooled"], regions))
    require(tuple(t[0] for t in tables) == SCROLLS, "Expected both earlier scrolls")
    return tables


class Sheet:
    def __init__(self):
        self.image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        self.pen = ImageDraw.Draw(self.image)

    def text(self, x, y, text, size, ink=PAPER, style="", anchor="lt", width=WIDTH):
        face = font("DejaVuSerif" if style == "serif" else "DejaVuSans" + style, size)
        l, t, r, b = self.pen.textbbox((x, y), text, font=face, anchor=anchor)
        require(
            0 <= l < r <= WIDTH and 0 <= t < b <= HEIGHT and r - l <= width,
            "Text overflow " + text,
        )
        self.pen.text((x, y), text, font=face, fill=ink, anchor=anchor)

    def center(self, j, y, text, size, ink=PAPER, style=BOLD):
        self.text(FIRST + j * STEP + CELL // 2, y, text, size, ink, style, "mt", CELL)

    def line(self, y):
        self.pen.line((MARGIN, y, WIDTH - MARGIN, y), fill=RULE, width=3)

    def header(self):
        self.text(
            52,
            39,
            "RETROSPECTIVE    /    TWO SCROLLS    /    ALL TEN REGIONS",
            32,
            TEAL,
            BOLD,
        )
        self.text(
            48, 98, "Ink scores across orientations", 72, PAPER, "serif", width=1250
        )
        self.pen.line((1355, 38, 1355, 166), fill=RULE, width=3)
        self.text(
            1404,
            36,
            "Average precision (AP) against released marks",
            38,
            PAPER,
            BOLD,
            width=1292,
        )
        self.text(
            1404,
            95,
            "Weave rotates the Mirror set by 90° on alternate windows.",
            34,
            SOFT,
            width=1292,
        )
        self.text(
            1404, 141, "Signed changes compare Weave with Mirror.", 34, SOFT, width=1292
        )

    def scores(self, y, row):
        for j, mode in enumerate(MODES):
            ap = row[mode]["ap"]
            if mode == "weave":
                x = FIRST + STEP * j + CELL // 2
                delta = ap - row["mirror"]["ap"]
                self.text(x - 7, y, f"{ap:.4f}", 38, TEAL, BOLD, "rt", 175)
                self.text(
                    x + 13,
                    y + 4,
                    f"{delta:+.4f}".replace("-", "−"),
                    32,
                    FALL if delta < 0 else TEAL,
                    BOLD,
                    "lt",
                    168,
                )
            else:
                self.center(j, y, f"{ap:.4f}", 38, TEAL if mode == "mirror" else PAPER)
        self.center(5, y + 3, f"{row['positives']:,} marked", 32, GOLD)

    def section(self, y, name, pooled):
        self.line(y)
        self.text(MARGIN, y + 33, name, 44, PAPER, BOLD, width=345)
        self.text(MARGIN, y + 103, "Pooled AP", 35, SOFT, BOLD)
        for j, heading in enumerate(
            (
                "Single  ·  1",
                "Mirror  ·  4",
                "Weave  ·  4",
                "Diagonal  ·  4",
                "Full  ·  8",
                "Marks",
            )
        ):
            ink = GOLD if j == 5 else TEAL if j in (1, 2) else PAPER
            self.center(j, y + 35, heading, 39, ink)
        self.scores(y + 102, pooled)

    def region(self, y, number, row, r, c, panels):
        self.text(MARGIN, y + 14, f"Area {number:02}", 49, PAPER, BOLD)
        self.text(MARGIN, y + 97, f"{row['n']:,} pixels", 35, PAPER, width=340)
        self.text(MARGIN, y + 183, "SEGMENT", 27, SOFT, BOLD)
        self.text(MARGIN, y + 229, row["source"], 33, PAPER, width=340)
        self.text(MARGIN, y + 292, f"r {r}   c {c}", 32, SOFT, width=340)
        for j, image in enumerate(panels):
            self.image.paste(image, (FIRST + STEP * j, y))
        self.text(MARGIN, y + TILE + 20, "Area AP", 34, SOFT, BOLD)
        self.scores(y + TILE + 19, row)

    def footer(self, top):
        self.line(top)
        y = top + 35
        self.text(52, y, "Score", 34, PAPER, BOLD)
        self.text(195, y, "0", 34, SOFT)
        ramp = np.broadcast_to(np.linspace(0, 1, 315), (33, 315))
        self.image.paste(Image.fromarray(colors(ramp)), (237, y))
        self.text(572, y, "1", 34, SOFT)
        for x, ink, text in (
            (710, MARK, "Marked"),
            (1035, BLANK, "Unmarked"),
            (1410, MISSING, "Excluded"),
            (1760, OUTSIDE, "Outside area"),
        ):
            self.pen.rectangle((x, y, x + 32, y + 32), fill=ink, outline=SOFT, width=2)
            self.text(x + 48, y, text, 32, SOFT)
        self.text(
            52,
            y + 67,
            "Numbers beside the methods count detector passes per window. Each area has its own scale and zero-based row and column origin.",
            34,
            PAPER,
            width=2648,
        )
        self.text(
            52,
            y + 130,
            "AP uses the same eligible pixels for all methods in each scroll. The two scrolls are scored separately.",
            32,
            SOFT,
            width=1920,
        )
        self.text(
            WIDTH - MARGIN,
            y + 130,
            "Vesuvius Challenge  ·  CC BY-NC 4.0",
            32,
            SOFT,
            "",
            "rt",
        )

    def png(self):
        output = BytesIO()
        self.image.save(output, "PNG")
        return output.getvalue()


def draw(tables):
    sheet = Sheet()
    sheet.header()
    y = HEAD
    for name, pooled, regions in tables:
        sheet.section(y, name, pooled)
        y += SECTION
        for number, area in enumerate(regions, 1):
            sheet.region(y, number, *area)
            y += ROW
    sheet.footer(y)
    return sheet.png()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "nine-cache", "eight-cache"):
        parser.add_argument("--" + key, type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="Write a new PNG")
    action.add_argument(
        "--verify", action="store_true", help="Exact comparison on frozen maps"
    )
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output path")
    try:
        raw = draw(load(args.inputs, args.nine_cache, args.eight_cache))
        if args.verify:
            require(
                raw == (ROOT / "scrolls.png").read_bytes(),
                "Image differs from frozen maps",
            )
        else:
            with args.output.open("xb") as f:
                f.write(raw)
        print("verified" if args.verify else "wrote", len(raw), sha256(raw).hexdigest())
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
