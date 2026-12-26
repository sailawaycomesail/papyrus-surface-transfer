# SPDX-License-Identifier: MIT
"""Draw the five native Villa comparisons from scored pixels and cached marks.

All panels are equally scaled in level-2 canvas pixels. No model inference,
network or control selection is involved. See DATA.md for attribution.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from bridge_figure import font
import native_eval as w029
import native_transfer_eval as nine
from p2_figure import colors
from p2_rank import rank

OUT = Path(__file__).resolve().parent / "results/native/compare.png"
WIDTH, HEIGHT = 1440, 1830
X = (238, 470, 724, 956, 1188)
CELL = 220
TOP = 269
STEP = 359
MAP_HEIGHT = 302
BG = "#0b121a"
PAPER = "#f1f5f8"
SOFT = "#b5c5d3"
RULE = "#354955"
ACCENT = "#ffde89"
WARM = "#ffac80"
COOL = "#82dfdf"
OUTSIDE = (11, 18, 26)
ABSENT = (48, 64, 79)
MARKED = (247, 245, 224)
LOW = (253, 146, 92)
CENTER = (40, 54, 71)
HIGH = (89, 226, 224)
LIMIT = 32


def require(ok, message):
    if not ok:
        raise ValueError(message)


def group(stats, y, keep, maps):
    """Verify all displayed denominators and AP values at native byte precision."""
    selected = y[keep]
    require(
        len(selected) == stats["n"]
        and int(selected.sum()) == stats.get("positives", stats.get("positive")),
        "Different annotation support",
    )
    values = []
    for name in ("mirror", "weave"):
        require(
            maps[name].dtype == np.uint8 and maps[name].shape == keep.shape,
            "Different map",
        )
        ap = rank(selected, maps[name][keep].astype(np.float32))["ap"]
        require(
            ap is not None and abs(ap - stats["native"][name]["ap"]) <= 2e-14,
            "Different field ranking",
        )
        values.append(ap)
    return values


def panels(places, y, keep, maps, summary, rows):
    pooled = group(summary, y, keep, maps)
    ids = np.array([k for k, _, _ in places])[:, None, None]
    results = []
    for i, row in enumerate(rows):
        use = keep & (ids == i)
        ap = group(row, y, use, maps)
        # Work in local ROI coordinates. All four panels share one tight crop,
        # no rotation, no stretching and exactly the same excluded positions.
        which, r, c = np.nonzero(use)
        r += np.asarray(places)[which, 1]
        c += np.asarray(places)[which, 2]
        r -= r.min()
        c -= c.min()
        # Leave a small bottom/right margin so every 5×5 source block maps
        # to exactly 2×2 output pixels, with no aspect-ratio rounding.
        shape = tuple(int(z.max() // 5 + 1) * 5 for z in (r, c))
        mask = np.zeros(shape, bool)
        mask[r, c] = True
        require(int(mask.sum()) == row["n"], "Duplicate output position")

        def fill(data, shape=shape, r=r, c=c, use=use):
            x = np.zeros(shape, dtype=data.dtype)
            x[r, c] = data[use]
            return x

        a, b = fill(maps["mirror"]), fill(maps["weave"])
        diff = b.astype(np.int16) - a.astype(np.int16)
        marks = fill(y)
        frames = [
            colors(a / 255.0),
            colors(b / 255.0),
            diverging(diff),
            np.where(marks[..., None], MARKED, ABSENT).astype(np.uint8),
        ]
        images = []
        for frame in frames:
            frame[~mask] = OUTSIDE
            h, w = mask.shape
            # Integrate equal-area RGB pixels across exact 2.5-pixel bins.
            img = Image.fromarray(frame).resize(
                (w * 2, h * 2), Image.Resampling.NEAREST
            )
            images.append(img.reduce(5))
        results.append((images, ap, int(marks.sum()), int(mask.sum())))
    require(sum(item[-1] for item in results) == summary["n"], "Area total")
    return pooled, results


def inputs(label_w029, label_nine):
    meta = json.loads((w029.ROOT / "metrics.json").read_bytes())
    origins, valid, _ = w029.layout()
    places = w029.address(origins)
    maps, files = w029.read_native(w029.ROOT, places)
    require(files == meta["files"], "Different w029 outputs")
    y, keep, _, receipt = w029.targets(label_w029, origins, valid, fetch=False)
    require(receipt == meta["marks"], "Different w029 labels")
    first = panels(
        places, y, keep, maps, meta["pooled"], [meta["area1"], meta["area2"]]
    )
    meta = json.loads((nine.ROOT / "metrics.json").read_bytes())
    _, places, y, keep, _, maps, files = nine.inputs(label_nine, fetch=False)
    require(files == meta["files"], "Different PHerc0009B outputs")
    second = panels(places, y, keep, maps, meta["pooled"], meta["areas"])
    return first, second


def diverging(d):
    """Orange for lower Weave bytes and cyan for higher, saturated at ±32."""
    q = np.clip(np.asarray(d, dtype=float) / LIMIT, -1, 1)[..., None]
    end = np.where(q < 0, LOW, HIGH)
    return np.rint(CENTER + np.abs(q) * (end - CENTER)).astype("u1")


def delta(x):
    return f"{x:+.4f}".replace("-", "−")


def render(w029_labels, nine_labels):
    first, second = inputs(w029_labels, nine_labels)
    canvas = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(canvas)

    def text(x, y, value, size, fill=PAPER, face="", align="l", limit=WIDTH):
        f = font(
            "DejaVuSerif"
            if face == "serif"
            else "DejaVuSans" + ("-Bold" if face else ""),
            size,
        )
        anchor = align + "m"
        l, t, r, b = draw.textbbox((x, y), value, font=f, anchor=anchor)
        require(
            0 <= l and 0 <= t and r <= WIDTH and b <= HEIGHT and r - l <= limit,
            "Text overflow " + value,
        )
        draw.text((x, y), value, font=f, fill=fill, anchor=anchor)

    def rule(y):
        draw.line((32, y, WIDTH - 32, y), fill=RULE, width=2)

    def bar(y, signed):
        x = 33
        z = np.linspace(-LIMIT, LIMIT, 170) if signed else np.linspace(0, 1, 170)
        rgb = diverging(z) if signed else colors(z)
        canvas.paste(Image.fromarray(np.repeat(rgb[None], 14, axis=0)), (x, y))
        for px, value, align in [
            (x, "−32" if signed else "0", "l"),
            (x + 169, "+32" if signed else "255", "r"),
        ]:
            text(px, y + 34, value, 18, SOFT, align=align)
        if signed:
            text(x + 85, y + 34, "0", 18, SOFT, align="m")

    text(32, 54, "Two ways to combine four detector views", 53, face="serif")
    text(
        34,
        109,
        "Alternating the mirror set with 90° turns raised pooled AP on PHerc1667 and lowered it on PHerc0009B.",
        24,
        SOFT,
    )
    rule(142)
    text(33, 176, "Pooled AP", 24, PAPER, "b")
    text(33, 213, "Mirror → Weave", 21, SOFT)
    for name, x0, x1, score in [
        ("PHerc1667  ·  w029", X[0], X[1] + CELL, first[0]),
        ("PHerc0009B  ·  transferred surface", X[2], X[4] + CELL, second[0]),
    ]:
        center = (x0 + x1) // 2
        text(center, 175, name, 25, ACCENT, "b", "m", x1 - x0)
        change = score[1] - score[0]
        text(
            center - 79,
            211,
            f"{score[0]:.4f} → {score[1]:.4f}",
            25,
            PAPER,
            "b",
            "m",
            300,
        )
        text(
            center + 147,
            211,
            delta(change),
            25,
            COOL if change > 0 else WARM,
            "b",
            "m",
            150,
        )
    draw.line((707, 157, 707, TOP + 4 * STEP - 12), fill=RULE, width=2)
    for i, number in enumerate([1, 2, 1, 2, 3]):
        text(X[i] + CELL // 2, 251, f"Area {number}", 22, SOFT, "b", "m")
    for j, (title, description) in enumerate(
        [
            ("Mirror", ["Original plus", "three flips"]),
            ("Weave", ["Alternate with", "a quarter-turn"]),
            ("Score change", ["Weave minus", "Mirror"]),
            ("Annotations", ["Published", "marks"]),
        ]
    ):
        top = TOP + j * STEP
        if j:
            rule(top - 9)
        text(32, top + 67, title, 26, PAPER, "b", limit=201)
        for n, line in enumerate(description):
            text(33, top + 109 + 30 * n, line, 22, SOFT, limit=196)
        if j < 3:
            bar(top + 182, j == 2)
        else:
            for k, (tone, label) in enumerate(
                [(MARKED, "Marked"), (ABSENT, "Unmarked")]
            ):
                y = top + 181 + k * 35
                draw.rectangle((34, y, 54, y + 20), tone)
                text(67, y + 10, label, 21, SOFT)
        text(
            33,
            top + 326,
            ["AP", "AP", "Δ AP", "Marked / total"][j],
            22,
            SOFT,
            "b",
            limit=190,
        )
    for x, (imgs, ap, marked, n) in zip(X, first[1] + second[1], strict=True):
        d = ap[1] - ap[0]
        for j, img in enumerate(imgs):
            top = TOP + j * STEP
            require(img.width <= CELL and img.height <= MAP_HEIGHT, "Map overflow")
            canvas.paste(
                img, (x + (CELL - img.width) // 2, top + (MAP_HEIGHT - img.height) // 2)
            )
            value = [f"{ap[0]:.4f}", f"{ap[1]:.4f}", delta(d), f"{marked:,} / {n:,}"][j]
            tone = (COOL if d > 0 else WARM) if j == 2 else PAPER
            text(
                x + CELL // 2,
                top + 326,
                value,
                20 if j == 3 else 26,
                tone,
                "b",
                "m",
                CELL,
            )
    rule(TOP + 4 * STEP - 6)
    text(
        33,
        1734,
        "AP is average precision on the same graded positions. Scores use the native 8-bit scale. Changes saturate at ±32.",
        21,
        SOFT,
    )
    text(
        33,
        1772,
        "Each area is shown separately at 40% of level-2 size. Dark gaps are ungraded. Marks are published annotations.",
        21,
        SOFT,
    )
    text(
        33,
        1808,
        "Vesuvius Challenge  ·  CC BY-NC 4.0     /     Retrospective comparison on two Herculaneum scrolls",
        18,
        SOFT,
    )
    return canvas


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--w029-labels", type=Path, required=True)
    p.add_argument("--nine-labels", type=Path, required=True)
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument(
        "--verify",
        action="store_true",
        help="Check every decoded pixel of the saved plate",
    )
    a = p.parse_args()
    image = render(a.w029_labels, a.nine_labels)
    if a.verify:
        with Image.open(a.output) as actual:
            require(
                actual.format == "PNG"
                and actual.mode == "RGB"
                and actual.size == image.size
                and actual.tobytes() == image.tobytes(),
                "Different figure",
            )
    else:
        with a.output.open("xb") as f:
            image.save(f, format="PNG", compress_level=9)
    print(sha256(image.tobytes()).hexdigest(), "RGB")


if __name__ == "__main__":
    main()
