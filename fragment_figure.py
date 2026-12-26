# SPDX-License-Identifier: MIT
"""Rebuild the two figure plates from the five output TIFFs and the earlier public field archive."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageDraw

from bridge_figure import font
from fragment_source import ROOT, check, sha

BG = "#0c131c"
PAPER = "#eff3f6"
MUTED = "#b1c2cf"
TEAL = "#64e2d0"
GOLD = "#ffe09a"
WARM = "#ffab88"
RULE = "#354855"
EMPTY = (23, 34, 46)


def colors():
    knots = [
        (0, 23, 43, 65),
        (39, 37, 85, 112),
        (92, 32, 134, 144),
        (149, 66, 178, 155),
        (208, 171, 209, 133),
        (255, 255, 238, 164),
    ]
    x, *bands = zip(*knots)
    return (
        np.stack([np.interp(np.arange(256), x, b) for b in bands], axis=1)
        .round()
        .astype("u1")
    )


def panel(a, mask, w, h, kind="score"):
    check(a.shape == mask.shape, "Mismatched support")
    # Keep all crops proportional. Empty pixels have a distinct neutral color.
    factor = min(w / a.shape[1], h / a.shape[0])
    s = tuple(max(1, round(n * factor)) for n in a.shape[::-1])
    if kind == "ct":
        lut = np.clip((np.arange(256) - 29) * 255 / (148 - 29), 0, 255).astype("u1")
        rgb = np.repeat(lut[a][..., None], 3, 2)
    elif kind == "mark":
        rgb = np.empty(a.shape + (3,), dtype="u1")
        rgb[:] = (50, 72, 92)
        rgb[a > 0] = (252, 246, 218)
    else:
        rgb = colors()[a]
    rgb[~mask] = EMPTY
    part = Image.fromarray(rgb).resize(s, Image.Resampling.BOX)
    img = Image.new("RGB", (w, h), EMPTY)
    img.paste(part, ((w - part.width) // 2, (h - part.height) // 2))
    return img


def canvas(size):
    im = Image.new("RGB", size, BG)
    draw = ImageDraw.Draw(im)

    def label(x, y, s, sz=24, ink=PAPER, face="DejaVuSans", anchor="lm", limit=None):
        f = font(face, sz)
        a, b, c, d = draw.textbbox((x, y), s, font=f, anchor=anchor)
        check(
            0 <= a <= c < im.width
            and 0 <= b <= d < im.height
            and (limit is None or c - a <= limit),
            "Label overflow " + s,
        )
        draw.text((x, y), s, fill=ink, font=f, anchor=anchor)

    def bar(x, y):
        im.paste(
            Image.fromarray(colors()[None]).resize((220, 19), Image.Resampling.NEAREST),
            (x, y),
        )
        label(x - 12, y + 9, "0", 22, MUTED, anchor="rm")
        label(x + 232, y + 9, "255", 22, MUTED)

    return im, draw, label, bar


def overview(center, valid, old, earlier, complete):
    im, draw, t, bar = canvas((1480, 1236))
    t(32, 46, "A full ink score map for PHerc0500P2", 49, face="DejaVuSerif")
    t(
        34,
        106,
        "The same eight detector views now cover 9,969,831 more positions on the fragment.",
        27,
        MUTED,
    )
    draw.line((32, 145, 1448, 145), RULE, 2)
    for i, (name, count, a, mask, kind) in enumerate(
        [
            ("Central CT layer", "8.86 µm sampling pitch", center, valid, "ct"),
            ("Earlier field maps", "4,055,040 scored", old, earlier, "score"),
            ("Full surface", "14,024,871 scored", complete, valid, "score"),
        ]
    ):
        x = 32 + i * 478
        t(x, 185, name, 30, TEAL if i == 2 else PAPER, "DejaVuSans-Bold")
        t(x, 225, count, 25, MUTED)
        im.paste(panel(a, mask, 460, 820, kind), (x, 257))
    t(34, 1114, "Central CT display range 29–148", 22, MUTED)
    t(510, 1114, "Ink score", 24, PAPER, "DejaVuSans-Bold")
    bar(704, 1105)
    t(1448, 1114, "Gray background is unscored", 22, MUTED, anchor="rm")
    draw.line((32, 1147, 1448, 1147), RULE, 2)
    t(
        34,
        1176,
        "Only 2,830,770 positions have published marks or negatives. Model responses elsewhere are unverified.",
        22,
        GOLD,
    )
    t(
        34,
        1210,
        "Vesuvius Challenge  ·  PHerc0500P2  ·  20250825181859--1  ·  CC BY-NC 4.0  ·  Native grid 6,190 rows × 3,470 columns",
        19,
        MUTED,
    )
    return im


def comparisons(mirror, full, origins, regions, y, mask, summary):
    from p2_rank import rank

    im, draw, t, bar = canvas((1480, 1730))
    t(30, 46, "Four or eight views on the same CT?", 47, face="DejaVuSerif")
    t(
        32,
        100,
        "PHerc0500P2   /   Fine acquisition   /   All 2,830,770 supervised positions   /   602,587 marked",
        26,
        MUTED,
    )
    draw.line((32, 137, 1448, 137), RULE, 2)
    p = summary["pooled"]["native"]
    bold = "DejaVuSans-Bold"
    t(32, 181, "Pooled AP", 26, GOLD, bold)
    t(378, 181, f"{p['mirror']['ap']:.4f}   →   {p['full']['ap']:.4f}", 29, PAPER, bold)
    t(912, 181, "Ink score", 23, MUTED)
    bar(1104, 171)
    for x, s in zip(
        (520, 892, 1264),
        ("Mirror · 4 views", "Full · 8 views", "Published marks"),
        strict=True,
    ):
        t(x, 243, s, 26, PAPER, bold, "mm", 365)
    for i in range(1, 5):
        row = summary["areas"][i - 1]
        ids = np.flatnonzero(regions == i)
        o = np.asarray(origins)[ids]
        r0, c0 = map(int, o.min(0))
        r1, c1 = map(int, o.max(0) + 128)
        m = np.zeros((r1 - r0, c1 - c0), bool)
        marks = np.zeros_like(m)
        for idx, (r, c) in zip(ids, o, strict=True):
            dest = np.s_[r - r0 : r - r0 + 128, c - c0 : c - c0 + 128]
            m[dest] = mask[idx]
            marks[dest] = y[idx]
        a, b = np.where(m)
        sl = np.s_[a.min() : a.max() + 1, b.min() : b.max() + 1]
        m = m[sl]
        marks = marks[sl]
        pos = 275 + 333 * (i - 1)
        draw.line((32, pos - 9, 1448, pos - 9), RULE, 2)
        t(34, pos + 47, f"Area {i}", 31, GOLD, bold)
        t(34, pos + 99, f"{row['n']:,} graded", 23, MUTED)
        t(34, pos + 137, f"{row['positives']:,} marked", 23, MUTED)
        check(
            int(m.sum()) == row["n"] and int(marks[m].sum()) == row["positives"],
            "Wrong area support",
        )
        for j, (method, array) in enumerate([("mirror", mirror), ("full", full)]):
            v = array[r0:r1, c0:c1][sl]
            result = rank(marks[m], v[m].astype("f4"))
            ap = row["native"][method]["ap"]
            check(abs(result["ap"] - ap) < 1e-12, "Inconsistent area AP")
            im.paste(panel(v, m, 355, 274), (343 + j * 372, pos))
            t(520 + j * 372, pos + 298, f"AP {ap:.4f}", 24, PAPER, bold, "mm")
        im.paste(panel(marks, m, 355, 274, "mark"), (1087, pos))
        delta = row["native"]["full_minus_mirror"]["ap"]
        t(34, pos + 222, f"Δ AP   {delta:+.4f}", 29, TEAL if delta >= 0 else WARM, bold)
    draw.line((32, 1602, 1448, 1602), RULE, 2)
    t(
        32,
        1632,
        "Each row uses the same scale and mask across panels. The right column shows marked pixels in cream.",
        22,
        MUTED,
    )
    t(
        32,
        1669,
        "AP is average precision. Eight views require twice the evaluations. The pooled metric ranks all four areas together.",
        22,
        MUTED,
    )
    t(
        32,
        1705,
        "Vesuvius Challenge   /   CC BY-NC 4.0   /   Retrospective evaluation of existing annotations",
        19,
        MUTED,
    )
    return im


def generate():
    from fragment_eval import support, previous, original

    data = support()
    origins, regions, y, eligible, _, _ = data
    (earlier,) = original("fine", "valid")
    old = np.zeros(earlier.shape, dtype="u1")
    for (r, c), v in zip(origins, previous(data)["full"], strict=True):
        old[r : r + 128, c : c + 128] = v

    def read(k):
        return tifffile.imread(ROOT / (k + ".tif"), maxworkers=1)

    valid = read("valid") > 0
    check(
        earlier.sum() == 4055040
        and valid.sum() == 14024871
        and not (earlier & ~valid).any(),
        "Unexpected coverage",
    )
    full = read("full")
    yield "surface.png", overview(read("center"), valid, old, earlier, full)
    summary = json.loads((ROOT / "metrics.json").read_bytes())["fine"]
    yield (
        "regions.png",
        comparisons(read("mirror"), full, origins, regions, y, eligible, summary),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--verify", action="store_true")
    g.add_argument("--out", type=Path, help="New directory for both PNGs")
    a = p.parse_args()
    if a.out:
        a.out.mkdir()
    for k, im in generate():
        if a.verify:
            with Image.open(ROOT / k) as saved:
                check(
                    saved.mode == im.mode
                    and saved.size == im.size
                    and saved.tobytes() == im.tobytes(),
                    "Changed " + k,
                )
        else:
            im.save(a.out / k)
        print(k, sha(im.tobytes()))
