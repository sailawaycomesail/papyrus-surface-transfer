"""Rebuild the pitch comparison from the released PHerc0814 stacks, offline."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

from cross_view import INK, MUTED, TEAL, read, write
from pitch_check import CONTROL, ROOT, digest, pearson, require, sha
from pitch_study import load_case, maps
from replica_figure import Plate

WINDOW = (0, 220)
LEFT = (40, 570, 1100)
SIDE = 500
RUST = "#a94321"
RULE = "#abbcb6"


def examples(rows):
    """First site on the first two distinct unflagged coarse grids, sorted by ID."""
    chosen = {}
    for name, row in sorted(rows.items()):
        key = row["segment"]
        if key != CONTROL and row["prior"] == 0:
            chosen.setdefault(key, name)
    names = list(chosen.values())[:2]
    require(
        len(names) == 2 and all(x.endswith("-1") for x in names),
        "Unexpected example roster",
    )
    return names


def panel(a):
    require(a.shape == (128, 128) and a.dtype == np.uint8, "Expected a CT plane")
    lo, hi = WINDOW
    # One linear display window for all six panels. Same display resize on each.
    values = np.clip(
        np.rint((a.astype(float) - lo) * (255 / (hi - lo))), 0, 255
    ).astype("u1")
    return Image.fromarray(values).resize((SIDE, SIDE), Image.Resampling.BILINEAR)


def gains(study, check):
    """Keep every paired site, including decreases. Use the original signed differences."""
    out = {"six": [], "control": []}
    for name, row in study["sites"].items():
        pair = check["sites"][name]
        require(
            row["prior"] == pair["prior"]
            and all(
                row["metrics"][m]["reference"] == pair["correlations"][m]
                for m in ("aligned", "native")
            ),
            "Unverified site",
        )
        which = "control" if row["segment"] == CONTROL else "six"
        out[which].append(
            pair["correlations"]["aligned"] - pair["correlations"]["native"]
        )
    for group, count in (("six", 18), ("control", 3)):
        v = out[group]
        ref = study["summary"][group]["aligned"]
        require(
            len(v) == ref["count"] == count
            and sum(d > 0 for d in v) == ref["higher"]
            and v.count(0) == ref["tied"] == 0
            and round(median(v), 9) == ref["median_change"],
            "Paired summary differs",
        )
    return out


def plot(p, groups):
    def x(d):
        require(-0.015 <= d <= 0.11, "Gain outside figure scale")
        return round(572 + 6400 * d)

    p.rule(1415)
    p.text(40, 1440, "Change in Pearson r", 32, INK, True)
    p.text(430, 1445, "Direct match minus enlarged native", 26, MUTED)
    p.text(1600, 1445, "Median change", 26, MUTED, False, "ra")
    for v, label in [
        (-0.01, "−0.01"),
        (0, "0"),
        (0.025, "+0.025"),
        (0.05, "+0.05"),
        (0.075, "+0.075"),
        (0.1, "+0.10"),
    ]:
        p.text(x(v), 1490, label, 22, MUTED, False, "ma")
        p.pen.line(
            (x(v), 1527, x(v), 1668),
            fill=INK if v == 0 else "#d6dcd4",
            width=3 if v == 0 else 2,
        )
    for group, label, y, color in (
        ("six", "Six coarse grids", 1568, TEAL),
        ("control", "46527 control", 1640, RUST),
    ):
        values = groups[group]
        p.text(40, y - 20, label, 28, INK, True)
        p.pen.line((x(-0.015), y, x(0.11), y), fill=RULE, width=2)
        placed = []
        for delta in sorted(values):
            px = x(delta)
            py = next(
                y + off
                for off in (0, -18, 18, -36, 36)
                if all((px - u) ** 2 + (y + off - v) ** 2 >= 17**2 for u, v in placed)
            )
            placed.append((px, py))
            p.pen.ellipse((px - 7, py - 7, px + 7, py + 7), fill=color)
        up = sum(v > 0 for v in values)
        require(up in (0, len(values)), "Mixed outcome requires revised label")
        summary = f"{len(values)} of {len(values)} " + ("higher" if up else "lower")
        p.text(40, y + 11, summary, 24, color, True)
        p.text(
            1600,
            y - 23,
            f"{median(values):+.4f}".replace("-", "−"),
            33,
            color,
            True,
            "ra",
        )


def figure():
    plan = read(ROOT / "plan.json")["segments"]
    study = read(ROOT / "study.json")
    check = read(ROOT / "check.json")
    require(check["study_sha256"] == digest(ROOT / "study.json"), "Changed study")
    rows = study["sites"]
    p = Plate(1640, 1800)
    p.text(
        40, 24, "PHerc0814    /    SEVEN SURFACES     ·     21 SITES", 23, TEAL, True
    )
    p.text(37, 65, "CT detail at two sampling pitches", 48, INK, True)
    p.text(
        40,
        135,
        "Each row shows plane 10 at one site. Pearson r compares each 21-plane December CT stack with the reference.",
        27,
        MUTED,
    )
    for x, (title, subtitle) in zip(
        LEFT,
        (
            ("Fine reference", "Published fine-scan layers"),
            ("Native, then enlarged", "≈ 37 µm steps  ·  bilinear"),
            ("Direct match", "9.4–9.5 µm steps  ·  direct CT"),
        ),
        strict=True,
    ):
        p.text(x, 195, title, 33, INK, True)
        p.text(x, 242, subtitle, 26, MUTED)
    for i, name in enumerate(examples(rows)):
        row = rows[name]
        recipe = plan[row["segment"]]["recipe"]
        source = load_case(name, row)
        v = maps(source, recipe, row["origin_rc"])
        require(
            recipe["level"] == 0
            and sha(v["native"]) == check["sites"][name]["restored_sha256"]["native"]
            and all(36 < d < 38 for d in recipe["native_pitch_rc_um"])
            and all(9.3 < d < 9.5 for d in recipe["aligned_pitch_rc_um"]),
            "Changed example",
        )
        y = 288 + 571 * i
        for x, m in zip(LEFT, ("reference", "native", "aligned"), strict=True):
            p.image.paste(panel(v[m][10]), (x, y))
            if m == "reference":
                p.text(x, y + SIDE + 13, "Site  " + name, 27, INK, True)
            else:
                score = pearson(v["reference"], v[m])
                require(
                    score == row["metrics"][m]["reference"], "Wrong 21-plane comparison"
                )
                p.text(
                    x,
                    y + SIDE + 11,
                    f"r = {score:.3f}",
                    30,
                    TEAL if m == "aligned" else INK,
                    True,
                )
    plot(p, gains(study, check))
    p.rule(1697)
    p.text(
        40,
        1713,
        "Each dot is one site. CT agreement measures image similarity and cannot confirm writing.",
        25,
        MUTED,
    )
    p.text(40, 1753, "Vesuvius Challenge data   ·   CC BY-NC 4.0", 21, MUTED)
    p.text(
        1600, 1753, f"Fixed CT window   {WINDOW[0]}–{WINDOW[1]}", 21, MUTED, False, "ra"
    )
    return p.png()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "comparison.png", help="New PNG file"
    )
    parser.add_argument(
        "--verify", action="store_true", help="Check an existing PNG byte for byte"
    )
    args = parser.parse_args()
    write(args.output, figure(), args.verify)
