"""Later illustration of boundary artifacts and the largest local losses."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from eight_controls import NAMES, blur, rank
from eight_data import ROOT, read, read_maps, require
from eight_eval import arrays
from nine_figure import paint
from replica_figure import INK, MUTED, TEAL, Plate

RED = "#983b20"


def losses(part):
    rows = [r for r in part["fields"] if r["status"] == "ok"]

    def key(r):
        a = r["scores"]
        return (a["hann"]["ap"] - a["isolated"]["ap"], r["origin"])

    return min(rows, key=key)


def frame(a, mask, side, marks=False):
    shade = a if marks else np.clip((a - 0.20) / 0.65, 0, 1)
    return paint(np.where(mask, shade, 0), mask).resize(
        (side, side), Image.Resampling.NEAREST
    )


def figure(cache):
    data = arrays(cache)
    report = read(ROOT / "controls.json")
    equal = read_maps(
        ROOT / "uniform.npz",
        **{k: v["equal"] for k, v in read(ROOT / "uniform.json").items()},
    )
    p = Plate(1672, 1820)
    p.text(
        48,
        32,
        "PHerc0841     /     FOLLOW-UP     •     SAME CT AND DETECTOR",
        22,
        TEAL,
        True,
    )
    p.text(45, 74, "Smoother seams can hide local errors", 46, INK, True)
    p.text(
        48,
        144,
        "A 256 × 256 example at row 640, column 3328. The ratios below use all 53,336 matched boundary positions.",
        24,
        MUTED,
    )
    titles = ["Isolated", "Gaussian blur", "Equal overlap", "Hann overlap"]
    for i, (seg, case) in enumerate(data.items()):
        coords = case["origins"]
        gates = case["valid"]["guard"]
        fixed = case["fixed"]["guard"]
        values = [
            fixed,
            blur(coords, fixed, gates),
            equal[seg],
            case["overlap"]["guard"],
        ]
        if i == 0:

            def block(a, coords=coords):
                return np.block(
                    [
                        [a[coords.index((r, c))] for c in (3328, 3456)]
                        for r in (640, 768)
                    ]
                )

            for j, (key, title, a) in enumerate(
                zip(NAMES, titles, values, strict=True)
            ):
                x = 48 + 400 * j
                p.text(x, 207, title, 26, INK, True)
                p.image.paste(frame(block(a), block(gates), 376), (x, 255))
                score = report["pooled"]["jumps"][key]["ratio"]
                p.text(
                    x + 188,
                    649,
                    f"Boundary jump    {score:.2f}×",
                    23,
                    TEAL if j == 3 else INK,
                    True,
                    "ma",
                )
            p.rule(711)
            p.text(
                48,
                746,
                "Largest drop in average precision on each surface",
                34,
                INK,
                True,
            )
            p.text(
                48,
                802,
                "Each row is one 128 × 128 field. The numbers below each map are field AP, on the same accepted centers.",
                23,
                MUTED,
            )
            for j, title in enumerate(["Marks", *titles]):
                p.text(314 + 266 * j + 114, 866, title, 22, INK, True, "ma")
        row = losses(report["segments"][seg])
        r, c = row["origin"]
        k = coords.index((r, c))
        keep = case["mask"][k] & gates[k]
        marks = case["labels"][k]
        y = 915 + 265 * i
        p.text(48, y + 22, "Surface " + chr(65 + i), 26, TEAL, True)
        p.text(48, y + 76, seg, 21, INK, True)
        p.text(48, y + 116, f"Row {r}   Col {c}", 19, MUTED)
        p.text(48, y + 162, f"{int(keep.sum()):,} centers", 20, MUTED)
        p.image.paste(frame(marks, keep, 210, True), (323, y))
        p.text(
            428, y + 219, f"{int(marks[keep].sum()):,} marked", 20, MUTED, True, "ma"
        )
        for j, (key, a) in enumerate(zip(NAMES, values, strict=True), 1):
            score = rank(marks[keep], a[k][keep])
            require(score == row["scores"][key], "Changed AP")
            x = 323 + j * 266
            p.image.paste(frame(a[k], keep, 210), (x, y))
            p.text(
                x + 105,
                y + 219,
                f"{score['ap']:.3f}",
                21,
                RED if j == 4 else INK,
                True,
                "ma",
            )
    p.rule(1715)
    p.text(
        48,
        1733,
        "Scores run from 0.20 to 0.85 for contrast. Gray means excluded. The upper row uses geometry only. The lower rows also require supervision.",
        20,
        MUTED,
    )
    p.text(
        48,
        1770,
        "Vesuvius Challenge data and annotation contributors   /   CC BY-NC 4.0   /   Post-outcome examples, selected to show failures",
        20,
        MUTED,
    )
    return p.png()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    raw = figure(args.cache)
    if args.out:
        with args.out.open("xb") as f:
            f.write(raw)
    else:
        require(raw == (ROOT / "controls.png").read_bytes(), "Figure changed")
    print("Verified control panel", len(raw))
