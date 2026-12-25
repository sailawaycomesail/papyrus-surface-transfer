"""Illustrate retention and two-way CT checks for the primary sample only."""

from coverage_plan import ROOT, SAMPLES
from coverage_score import REPORT
from PIL import Image, ImageDraw, ImageFont
from selected_support import read

PAPER = "#faf9f4"
INK = "#172e33"
MUTED = "#486365"
TEAL = "#107069"
GOLD = "#ba531e"
GREY = "#d4dcda"
OUT = ROOT / "coverage.png"


def build():
    d = read(REPORT)
    total = d["overall"]["primary"]["all"]["sites"]
    image = Image.new("RGB", (3000, 1850), PAPER)
    brush = ImageDraw.Draw(image)

    def text(x, y, label, size=20, color=INK, bold=False, anchor="lm"):
        face = "DejaVuSans" + ("-Bold" if bold else "") + ".ttf"
        brush.text(
            (x * 2, y * 2),
            label,
            font=ImageFont.truetype(face, size * 2),
            fill=color,
            anchor=anchor,
        )

    def rect(left, top, right, bottom, color):
        if right > left:
            brush.rectangle(
                (
                    round(2 * left),
                    round(2 * top),
                    round(2 * right) - 1,
                    round(2 * bottom) - 1,
                ),
                fill=color,
            )

    def bar(x, y, width, height, r, n):
        pos = x
        for value, color in [
            (r["supported"], TEAL),
            (r["unsupported"], GOLD),
            (n - r["sites"], GREY),
        ]:
            end = pos + width * value / n
            rect(pos, y - height / 2, end, y + height / 2, color)
            pos = end

    text(56, 62, "What does each coverage rule keep?", 39, bold=True)
    text(
        56,
        118,
        f"{total:,} new primary sites across 94 grids. Each bar starts with every site, including blank regions.",
        23,
        MUTED,
    )
    for x, label, color in [
        (58, "Kept and passed the CT check", TEAL),
        (521, "Kept and failed the check", GOLD),
        (966, "Excluded by the rule", GREY),
    ]:
        rect(x, 163, x + 24, 187, color)
        text(x + 36, 176, label, 20)
    for x, t in [(1125, "Passed"), (1267, "Failed"), (1442, "Excluded")]:
        text(x, 244, t, 20, MUTED, True, "rm")
    for i, (k, label) in enumerate(
        [
            ("all", "No filter"),
            ("hull", "Training hull"),
            ("signal", "Signal in both scans"),
            ("strict", "Both requirements"),
        ]
    ):
        y = 293 + 67 * i
        r = d["overall"]["primary"][k]
        text(58, y, label, 22, INK, k == "strict")
        bar(345, y, 640, 34, r, total)
        for x, v, color in [
            (1125, r["supported"], TEAL),
            (1267, r["unsupported"], GOLD),
            (1442, total - r["sites"], MUTED),
        ]:
            text(x, y, f"{v:,}", 24, color, True, "rm")
    rect(58, 549, 1442, 551, INK)
    text(58, 599, "Both requirements, by scroll", 27, bold=True)
    for i, name in enumerate(SAMPLES):
        x = 60 + i * 281
        a = d["samples"][name]["primary"]
        r = a["strict"]
        n = a["all"]["sites"]
        text(x, 666, name, 21, INK, True)
        bar(x, 715, 248, 30, r, n)
        text(x, 767, f"{r['supported']} of {r['sites']} kept passed", 18, INK)
        text(x, 801, f"{n - r['sites']} of {n} excluded", 18, MUTED)
    text(
        58,
        875,
        "A pass requires a two-way CT match and a prediction within 2 voxels of the peak. This cannot certify layer identity.",
        20,
        MUTED,
    )
    image.resize((1500, 925), Image.Resampling.LANCZOS).save(OUT)


if __name__ == "__main__":
    build()
