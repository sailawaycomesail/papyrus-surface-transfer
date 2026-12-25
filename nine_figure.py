"""Plot all three connected areas of validation, without interpolating field seams."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from cross_view import INK, MUTED, TEAL
from nine_eval import arrays
from nine_regions import areas, load_overlap
from nine_render import ROOT, require
from nine_study import read
from replica_figure import Plate

NAMES = ("unchanged", "axial", "guard", "reference")
TITLES = (
    "Published marks",
    "Unchanged XYZ",
    "Axial correction",
    "Local guard",
    "Fine reference",
)
PITCH = 280
DIGITS = "#813e24"


def paint(shade, visible):
    # Common linear probability scale. Area reduction is for display only.
    dark = np.array([16, 45, 50], float)
    white = np.array([255, 253, 244], float)
    a = np.rint(white + (dark - white) * shade[..., None]).astype("u1")
    a[~visible] = [211, 219, 214]
    return Image.fromarray(a)


def page(data, mode):
    ids, limits, org, keep, marks, values, report = data
    height = 1560
    p = Plate(1634, height)
    p.text(
        48,
        34,
        "PHerc0009B   /   20250919125754      •      78 FIELDS      /      3 VALIDATION AREAS",
        21,
        TEAL,
        True,
    )
    fixed = mode == "fixed"
    p.text(
        46,
        78,
        "Where the detector agrees with published ink marks"
        if fixed
        else "How overlapping windows change the same areas",
        44,
        INK,
        True,
    )
    p.text(
        48,
        150,
        (
            "Fixed study   ·   One pass per 128 × 128 patch"
            if fixed
            else "Exploratory replay   ·   Overlapping windows at stride 64"
        )
        + "   ·   Scores on 785,607 shared pixels",
        25,
        MUTED,
    )
    p.rule(214)
    for j, title in enumerate(TITLES):
        x = 179 + j * PITCH + 136
        p.text(x, 240, title, 24, INK, True, "ma")
        if j == 0:
            desc = "Validation only"
        else:
            desc = "Pooled AP  {:.3f}".format(
                report["all"]["common"][mode]["methods"][NAMES[j - 1]]["ap"]
            )
        p.text(x, 280, desc, 21, TEAL, True, "ma")
    for index, (boundary, summary) in enumerate(
        zip(limits, report["areas"], strict=True)
    ):
        ((r, u), (c, v)) = boundary
        top = 327 + index * 358
        row = summary["common"][mode]
        p.text(48, top + 18, f"{index + 1:02d}", 37, TEAL, True)
        p.text(48, top + 84, "Row", 18, MUTED)
        p.text(48, top + 111, str(r), 22, INK, True)
        p.text(48, top + 160, "Column", 18, MUTED)
        p.text(48, top + 187, str(c), 22, INK, True)
        p.text(48, top + 301, "AP", 21, DIGITS, True)
        rr = (ids == index + 1) & keep
        support = np.zeros((u - r, v - c), bool)
        tensors = [marks] + [values[name] for name in NAMES]
        tiles = np.zeros((5, u - r, v - c), float)
        for k, (y, x) in enumerate(org):
            i, j = np.where(rr[k])
            if len(i):
                a, b = i + y - r, j + x - c
                require(not support[a, b].any(), "Overlapping field addresses")
                support[a, b] = True
                for m, t in enumerate(tensors):
                    tiles[m, a, b] = t[k, i, j]
        require(
            int(support.sum()) == row["n_supervised"]
            and int(tiles[0].sum()) == row["n_positive"],
            "Figure denominator",
        )
        for j, img in enumerate(tiles):
            left = 179 + j * PITCH
            p.pen.rectangle((left, top, left + 270, top + 287), fill="#d3dbd6")
            frame = paint(img if j == 0 else np.clip((img - 0.2) / 0.65, 0, 1), support)
            # Every method uses the same crop, contrast and scale within the row.
            frame.thumbnail((270, 288), Image.Resampling.BOX)
            p.image.paste(
                frame,
                (left + (271 - frame.width) // 2, top + (288 - frame.height) // 2),
            )
            s = (
                f"{int(row['n_positive']):,} ink pixels"
                if j == 0
                else f"{row['methods'][NAMES[j - 1]]['ap']:.3f}"
            )
            p.text(left + 136, top + 301, s, 22, DIGITS, True, "ma")
    p.rule(1406)
    p.text(
        48,
        1426,
        "Darker means a higher detector score (0.20–0.85). Gray lies outside shared support. AP = average precision.",
        22,
        INK,
    )
    p.text(
        48,
        1464,
        "Rows show entire validation areas at different scales. These known marks provide a reference for detector agreement.",
        21,
        MUTED,
    )
    p.text(
        48,
        1505,
        "Vesuvius Challenge   /   CC BY-NC 4.0    •    Derived masks, CT transfers and detector maps    •    See DATA.md",
        19,
        MUTED,
    )
    return p.png()


def build(directory):
    _raw, original, valid, y, mask, origins = arrays(directory, False)
    overlap, _ = load_overlap(mask.shape, valid)
    ids, limits = areas(mask, origins)
    shared = mask & np.logical_and.reduce(list(valid.values()))
    report = read(ROOT / "regions.json")
    require(
        int(shared.sum()) == 785607 and limits == report["bounds_rc"],
        "Unexpected validation areas",
    )
    return {
        mode: page((ids, limits, origins, shared, y, scores, report), mode)
        for mode, scores in (("fixed", original), ("overlap", overlap))
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    for key, image in build(args.cache).items():
        if args.out:
            with (args.out / (key + ".png")).open("xb") as f:
                f.write(image)
        else:
            require(image == (ROOT / (key + ".png")).read_bytes(), "Figure differs")
        print(key, len(image))
