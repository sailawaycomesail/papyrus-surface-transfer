"""Render the per-surface paired comparisons from the archived validation table."""

import json

from field_test import OUT
from PIL import Image, ImageDraw, ImageFont

DARK = "#192f34"
TEAL = "#0c736e"
RUST = "#ab461e"
MUTED = "#51686b"
RULE = "#d3dedb"
PAPER = "#fafbf8"


def draw_chart():
    data = json.loads((OUT / "summary.json").read_text())["samples"]
    im = Image.new("RGB", (3000, 1880), PAPER)
    d = ImageDraw.Draw(im)

    def label(x, y, t, size=21, color=DARK, bold=False, anchor="lm"):
        f = ImageFont.truetype(
            "DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size * 2
        )
        d.text((x * 2, y * 2), t, font=f, fill=color, anchor=anchor)

    def line(x, y, u, v, col, width=1):
        d.line((x * 2, y * 2, u * 2, v * 2), fill=col, width=width * 2)

    def point(x, y, col, r=5):
        d.ellipse(((x - r) * 2, (y - r) * 2, (x + r) * 2, (y + r) * 2), fill=col)

    label(60, 56, "How much did each transferred surface improve?", 38, bold=True)
    label(
        60,
        110,
        "One dot per grid  ·  Baseline median error minus selected median error, in voxels  ·  Higher is better",
        23,
        MUTED,
    )
    line(60, 150, 1440, 150, DARK, 2)
    for j, (samples, base, top, bottom, ticks, title, status) in enumerate(
        [
            (
                ["PHerc0139", "PHerc0814", "PHerc0009B"],
                "affine",
                248,
                455,
                [0, 0.4, 0.8, 1.2],
                "Compared with our original affine transfer",
                "57 better  /  18 unchanged",
            ),
            (
                ["PHerc0211", "PHerc1447"],
                "reference",
                629,
                815,
                [-0.10, 0, 0.10, 0.20],
                "Compared with the published transforms",
                "10 better  /  9 worse",
            ),
        ]
    ):
        label(60, top - 55, title, 26, bold=True)
        label(1440, top - 55, status, 22, TEAL, True, "rm")
        lo, hi = ticks[0], ticks[-1]
        if j == 0:
            hi = 1.35

        def yy(v, bottom=bottom, top=top, lo=lo, hi=hi):
            return bottom - (v - lo) / (hi - lo) * (bottom - top)

        for v in ticks:
            line(160, yy(v), 1440, yy(v), MUTED if v == 0 else RULE, 2 if v == 0 else 1)
            text = f"{v:+.1f}" if v else "0"
            label(132, yy(v), text, 20, MUTED, anchor="rm")
        start = 160
        spans = [625, 330, 325] if not j else [240, 1040]
        for s, span in zip(samples, spans):
            groups = data[s]["segments"]
            diffs = sorted(
                [
                    r["distances"][base]["median"]
                    - r["distances"]["selected"]["median"]
                    for r in groups.values()
                ]
            )
            for i, v in enumerate(diffs):
                x = start + span * (i + 0.5) / len(diffs)
                c = TEAL if v > 1e-8 else RUST if v < -1e-8 else MUTED
                line(x, yy(0), x, yy(v), c, 2)
                point(x, yy(v), c, 5 if not j else 7)
            label(
                start + span / 2,
                bottom + 37,
                f"{s}  ·  {len(diffs)}",
                20,
                DARK,
                True,
                "mm",
            )
            start += span
            if start < 1440:
                line(start, top, start, bottom + 10, RULE, 1)
    label(
        60,
        906,
        "Each grid had 40 attempted CT matches. Counts passing the quality checks ranged from 4 to 40. Panel scales differ.",
        20,
        MUTED,
    )
    im.resize((1500, 940), Image.Resampling.LANCZOS).save(OUT / "segments.png")


if __name__ == "__main__":
    draw_chart()
