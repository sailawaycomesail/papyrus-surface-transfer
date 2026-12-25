"""Plot the two fixed comparisons in both groups, without averaging scrolls."""

import argparse
from pathlib import Path

import numpy as np

from cross_view import INK, MUTED, TEAL, read, write
from earlier_grid import ROOT
from replica_figure import Plate

GRAY = "#6a7275"
ORANGE = "#a44528"
TRACK = "#ccd2cb"


def rows():
    for group in ("validation", "separate"):
        for case, name in (("46527", "PHerc0814"), ("w016", "PHerc0139")):
            data = read(ROOT / (case + "-metrics.json"))[group]
            ct = read(ROOT / (case + "-inputs.json"))["correlations"][group]
            methods = ("unchanged", "smooth")
            if any(len(ct[m]) != data["blocks"] for m in methods):
                raise ValueError("Different regions")
            yield (
                group,
                name,
                data["blocks"],
                [np.median(ct[m]) for m in methods],
                [data["views"][m]["original"]["ap"] for m in methods],
            )


def chart():
    p = Plate(1590, 888)
    p.text(
        48,
        31,
        "GP SCROLL 1    /    DECEMBER 2024 WEIGHTS    •    428 WINDOWS",
        21,
        TEAL,
        True,
    )
    p.text(
        46,
        72,
        "Better CT alignment did not reliably improve ink detection",
        43,
        INK,
        True,
    )
    p.text(
        48,
        145,
        "Each row compares unchanged coordinates with smooth transfer on the same regions of one scroll.",
        26,
        MUTED,
    )
    starts = (431, 1027)
    for x, label, unit in zip(
        starts,
        ("CT correlation", "Ink average precision"),
        ("Median across windows", "Pooled annotated pixels"),
        strict=True,
    ):
        p.text(x, 218, label, 31, INK, True)
        p.text(x, 267, unit, 23, MUTED)
    p.text(48, 218, "Study region", 31, INK, True)
    p.text(48, 267, "Scroll   /   windows", 23, MUTED)
    p.rule(316)
    for i, (group, name, n, ct, ap) in enumerate(rows()):
        y = 383 + i * 88 + (54 if i >= 2 else 0)
        if i in (0, 2):
            if i == 2:
                p.rule(y - 81)
            p.text(
                48,
                y - 52,
                "VALIDATION" if group == "validation" else "SEPARATE REGIONS",
                19,
                TEAL,
                True,
            )
        p.text(48, y, name, 29, INK, True)
        p.text(253, y + 2, f"/   {n}", 25, MUTED)
        for j, (x, pair) in enumerate(zip(starts, (ct, ap), strict=True)):
            before, after = pair
            color = TEAL if after >= before else ORANGE
            lo, hi = (-0.1, 1.0) if j == 0 else (0.0, 0.6)
            if not all(lo <= a <= hi for a in pair):
                raise ValueError("Observation outside display range")
            p.text(x + 85, y, f"{before:.3f}".replace("-", "−"), 25, GRAY, False, "ra")
            p.text(x + 102, y - 3, "→", 28, MUTED)
            p.text(x + 146, y, f"{after:.3f}", 25, color, True)
            a, b = [x + 266 + round(228 * (v - lo) / (hi - lo)) for v in pair]
            mid = y + 16
            p.pen.line((x + 266, mid, x + 494, mid), fill=TRACK, width=4)
            p.pen.line((a, mid, b, mid), fill=color, width=6)
            p.pen.ellipse(
                (a - 9, mid - 9, a + 9, mid + 9), fill="#ffffff", outline=GRAY, width=4
            )
            p.pen.ellipse((b - 7, mid - 7, b + 7, mid + 7), fill=color)
    p.rule(766)
    p.text(
        48,
        793,
        "Open circle   Unchanged      •      Filled circle   Smooth      /      Blue-green indicates a gain, rust a decrease.",
        22,
        MUTED,
    )
    p.text(
        48,
        834,
        "Display ranges    CT  −0.10 to 1.00      /      Precision  0 to 0.60       •       Nearby windows can be related.",
        22,
        MUTED,
    )
    return p.png()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "comparison.png")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    write(a.out, chart(), a.verify)
