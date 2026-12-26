"""Rebuild both complete PHerc1667 w029 areas at native pooled pixel pitch."""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from bridge_figure import font
from eight_data import digest, read, require
from p2_figure import BG, BLANK, GOLD, MARK, PAPER, RULE, SOFT, TEAL, colors
from p2_rank import rank
from PIL import Image, ImageDraw
from scipy.ndimage import label

from w029_eval import load, targets, tiles
from w029_support import ROOT, masks

MODES = ("single", "mirror", "weave", "diagonal", "full")
WIDTH = 2960
HEIGHT = 2172
MARGIN = 48
CELL = 392
STEP = 412
BOLD = "-Bold"
OUTSIDE = (36, 49, 62)
MISSING = (155, 129, 205)
FALL = "#ffad84"


def validate(row, y, scores):
    """Check area identity and recompute every displayed AP at float precision."""
    require(
        row["n"] == y.size and row["positives"] == int(y.sum()),
        "Unmatched population",
    )
    for key in MODES:
        ap = rank(y, scores[key])["ap"]
        require(
            ap is not None and abs(ap - row[key]["ap"]) <= 2e-14,
            "Unmatched average precision for " + key,
        )


def crop(origin, shape, origins, data):
    """Copy overlapping tile rectangles onto the original YX grid, without resize."""
    top, left = origin
    h, w = shape
    out = np.zeros(shape, data.dtype)
    for (r, c), tile in zip(origins, data, strict=True):
        y0, y1 = max(r, top), min(r + 128, top + h)
        x0, x1 = max(c, left), min(c + 128, left + w)
        if y0 < y1 and x0 < x1:
            out[y0 - top : y1 - top, x0 - left : x1 - left] = tile[
                y0 - r : y1 - r, x0 - c : x1 - c
            ]
    return out


def inputs(ct_path, predictions, cache):
    """Read only local, pinned inputs and match the two published area boxes."""
    origins, valid, maps, _ = load(predictions)
    with np.load(ct_path, allow_pickle=False) as data:
        ct = data["ct"]
        require(
            ct.dtype == np.uint8
            and ct.shape == (42, 21, 128, 128)
            and digest(ct) == read(ROOT / "ct.json")["ct"]
            and np.array_equal(data["origins"], origins)
            and np.array_equal(data["valid"], valid)
            and np.array_equal(ct[:, 2:19].any(axis=1), valid),
            "Unmatched CT input",
        )
    stats = read(ROOT / "metrics.json")
    census = read(ROOT / "support.json")
    known = read(ROOT / "marks.json")
    y, mask, _, receipt = targets(cache, origins, valid, fetch=False)
    require(receipt == known, "Unmatched marks")
    validate(stats["pooled"], y[mask], {k: maps[k][mask] for k in MODES})

    # Only rescan the source support if CT exclusions have to be distinguished
    # from pixels outside the original validation areas.
    support = mask
    if int(mask.sum()) != census["intersection"]:
        v, s = masks(cache, fetch=False)
        support = tiles(v, origins) & tiles(s, origins)
        require(np.array_equal(mask, support & valid), "Unmatched eligibility")
    regions = stats["regions"]
    require(len(regions) == 2 and census["pitch_um"] == 9.596, "Unexpected geometry")
    panels = []
    for i, (area, row) in enumerate(
        zip(census["regions_4connected"], regions, strict=True), 1
    ):
        (r, c), (bottom, right) = area["bounds_rc_half_open"]

        def take(a, at=(r, c), shape=(bottom - r, right - c)):
            return crop(at, shape, origins, a)

        inside, keep = take(support), take(mask)
        marks = take(y)
        scores = {k: take(maps[k]) for k in MODES}
        require(
            row["id"] == i == area["id"]
            and inside.sum() == area["n"]
            and label(keep)[1] == 1
            and (np.argwhere(keep)[0] + (r, c)).tolist() == row["first_rc"],
            "Unexpected region extent or location",
        )
        validate(row, marks[keep], {k: a[keep] for k, a in scores.items()})
        panels.append((row, inside, keep, take(ct[:, 10]), scores, marks))
    require(
        sum(a["n"] for a in regions) == stats["pooled"]["n"]
        and sum(a["positives"] for a in regions) == stats["pooled"]["positives"],
        "Incomplete regions",
    )
    return stats["pooled"], panels


def cells(inside, keep, ct, scores, marks):
    """Identical native resolution and support across all seven panels."""
    gray = np.clip(np.rint((ct.astype(float) - 15) * 255 / 185), 0, 255).astype("u1")
    images = [
        np.repeat(gray[..., None], 3, axis=2),
        *(colors(scores[k]) for k in MODES),
        np.where(marks[..., None], MARK, BLANK).astype("u1"),
    ]
    for a in images:
        a[~inside] = OUTSIDE
        a[inside & ~keep] = MISSING
        yield Image.fromarray(a)


class Plate:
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
        self.pen.text((x, y), text, fill=ink, font=face, anchor=anchor)

    def center(self, i, y, text, size, ink=PAPER, style=BOLD):
        self.text(MARGIN + i * STEP + CELL // 2, y, text, size, ink, style, "mt", CELL)

    def rule(self, y):
        self.pen.line((MARGIN, y, WIDTH - MARGIN, y), fill=RULE, width=2)

    def header(self, pooled):
        self.text(
            49,
            36,
            "PHerc1667   /   w029     ·     42 FIELDS    /    130 WINDOWS",
            34,
            TEAL,
            BOLD,
        )
        self.text(44, 91, "Four views per window", 78, PAPER, "serif", width=1200)
        self.pen.line((1250, 33, 1250, 155), fill=RULE, width=2)
        self.text(
            1302,
            35,
            "Primary test    /    Average precision for Mirror and Weave",
            36,
            TEAL,
            BOLD,
            width=1590,
        )
        self.text(
            1302,
            85,
            "Mirror adds two axial flips to 0° and 180°. Diagonal adds two diagonal flips.",
            36,
            PAPER,
            width=1590,
        )
        self.text(
            1302,
            132,
            "Weave turns the Mirror set 90° on alternating windows.",
            36,
            PAPER,
            width=1590,
        )
        self.rule(188)
        for i, (name, sub) in enumerate(
            (
                ("CT plane 10", "4-layer mean"),
                ("Single", "1 pass"),
                ("Mirror", "4 passes"),
                ("Weave", "4 passes  ·  Δ vs mirror"),
                ("Diagonal", "4 passes"),
                ("Full", "8 passes"),
                ("Marks", "Published labels"),
            )
        ):
            ink = GOLD if i == 6 else TEAL if i in (2, 3) else PAPER
            self.center(i, 221, name, 43, ink)
            self.center(i, 285, sub, 31, SOFT, "")
        self.rule(342)
        self.statistics(371, pooled, "Pooled")

    def statistics(self, y, row, name):
        self.center(0, y + 4, f"{name}  ·  {row['n']:,} px", 31, PAPER)
        for i, key in enumerate(MODES, 1):
            ap = row[key]["ap"]
            if key == "weave":
                delta = ap - row["mirror"]["ap"]
                x = MARGIN + i * STEP + CELL // 2
                self.text(x - 4, y, f"{ap:.4f}", 40, TEAL, BOLD, "rt", 188)
                self.text(
                    x + 22,
                    y + 5,
                    f"{delta:+.4f}".replace("-", "−"),
                    33,
                    TEAL if delta >= 0 else FALL,
                    BOLD,
                    "lt",
                    174,
                )
            else:
                self.center(i, y, f"{ap:.4f}", 40, TEAL if i == 2 else PAPER)
        self.center(6, y + 4, f"{row['positives']:,} marked", 32, GOLD)

    def region(self, row, inside, keep, ct, scores, marks):
        i = row["id"]
        y = (438, 1177)[i - 1]
        h, w = inside.shape
        require((h, w) == ((615, 279), (701, 384))[i - 1], "Changed region shape")
        for j, img in enumerate(cells(inside, keep, ct, scores, marks)):
            x = MARGIN + j * STEP
            self.pen.rectangle((x, y, x + CELL - 1, y + h + 15), fill=OUTSIDE)
            self.image.paste(img, (x + (CELL - w) // 2, y + 8))
        self.statistics(y + h + 45, row, f"Area {i}")

    def footer(self, missing):
        self.rule(1988)
        y = 2030
        self.text(49, y, "Score", 34, PAPER, BOLD)
        self.text(191, y, "0", 34, SOFT)
        ramp = np.broadcast_to(np.linspace(0, 1, 300), (33, 300))
        self.image.paste(Image.fromarray(colors(ramp)), (230, y))
        self.text(546, y, "1", 34, SOFT)
        legend = [(MARK, "Marked"), (BLANK, "Unmarked"), (OUTSIDE, "Outside area")]
        if missing:
            legend.append((MISSING, "No CT signal"))
        for (ink, text), x in zip(legend, (710, 1050, 1410, 1820), strict=False):
            self.pen.rectangle((x, y, x + 32, y + 32), fill=ink, outline=SOFT, width=2)
            self.text(x + 48, y, text, 31, SOFT)
        if not missing:
            self.text(1920, y, "CT window 15–200", 31, SOFT)
        x, span = 2450, round(1000 / 9.596)
        self.pen.line((x, y + 14, x + span, y + 14), fill=PAPER, width=5)
        for u in (x, x + span):
            self.pen.line((u, y + 2, u, y + 26), fill=PAPER, width=4)
        self.text(x + span + 27, y, "1 mm nominal", 31, SOFT)
        self.text(
            49,
            2110,
            "Average precision (AP) measures agreement with marks. Model developers monitored w029.",
            36,
            PAPER,
            width=2110,
        )
        self.text(
            WIDTH - MARGIN,
            2110,
            "Vesuvius Challenge  ·  CC BY-NC 4.0",
            34,
            SOFT,
            "",
            "rt",
            735,
        )

    def png(self):
        buf = BytesIO()
        self.image.save(buf, "PNG")
        return buf.getvalue()


def build(ct, predictions, cache):
    pooled, panels = inputs(ct, predictions, cache)
    plate = Plate()
    plate.header(pooled)
    for panel in panels:
        plate.region(*panel)
    plate.footer(any((area & ~keep).any() for _, area, keep, *_ in panels))
    return plate.png()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ct", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True, help="Local, populated cache")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify", action="store_true")
    group.add_argument("--output", type=Path, help="Write to a new PNG")
    a = p.parse_args()
    try:
        if a.output and a.output.exists():
            p.error("Choose a new output path")
        data = build(a.ct, a.predictions, a.labels)
        if a.verify:
            require(data == (ROOT / "comparison.png").read_bytes(), "Figure differs")
        else:
            with a.output.open("xb") as f:
                f.write(data)
        print("verified" if a.verify else "wrote", len(data), sha256(data).hexdigest())
    except (OSError, ValueError, KeyError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
