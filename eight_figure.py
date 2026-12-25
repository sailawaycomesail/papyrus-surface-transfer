"""Inspect all seven original regions and the first complete two-field CT example."""

import argparse
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

from cross_view import INK, MUTED, TEAL
from eight_data import ROOT, digest, read, require, scores
from eight_eval import arrays
from eight_grid import SEGMENTS
from eight_metrics import _components
from nine_figure import paint
from replica_figure import Plate

COLOR = "#9d4726"
STEP = 342


def ap(value):
    return f"{value:.3f}" if value is not None else "undefined"


def panels(case, segment, report):
    coords = np.asarray(case["origins"])
    m = case["mask"]
    area, starts = _components(m, coords)
    t, y, x = np.nonzero(m)
    row, col = y + coords[t, 0], x + coords[t, 1]
    for j, start in enumerate(starts):
        key = f"{segment}/{j + 1}"
        result = report["primary"]["areas"][key]
        require(report["area_index"][key]["first_rc"] == start, "Changed region order")
        use = area == j
        top, left = int(row[use].min()), int(col[use].min())
        shape = (int(row[use].max()) - top + 1, int(col[use].max()) - left + 1)
        take = use & case["valid"]["guard"][m]
        ij = row[take] - top, col[take] - left
        keep = np.zeros(shape, bool)
        keep[ij] = True
        fields = [
            case["labels"],
            case["fixed"]["guard"],
            case["overlap"]["guard"],
            case["overlap"]["reference"],
        ]
        maps = []
        for k, a in enumerate(fields):
            canvas = np.zeros(shape, np.float32)
            canvas[ij] = a[m][take]
            if k == 0:
                require(
                    int(keep.sum()) == result["n_supervised"]
                    and int(canvas.sum()) == result["n_positive"],
                    "Different support",
                )
            img = paint(canvas, keep)
            img.thumbnail((STEP - 12, 286), Image.Resampling.BOX)
            maps.append(img)
        yield j + 1, top, left, result, maps


def atlas(cases, report):
    p = Plate(1728, 2616)
    p.text(
        46,
        30,
        "PHerc0841    /    3 SURFACES     •     323 FIELDS     •     7 ANNOTATED AREAS",
        22,
        TEAL,
        True,
    )
    p.text(44, 75, "Do neighboring windows help the detector?", 47, INK, True)
    p.text(
        48,
        147,
        "The two middle columns use the same transferred CT. Only the detector’s view of the edges changes.",
        25,
        MUTED,
    )
    p.rule(203)
    p.text(48, 224, "Segment / area", 24, INK, True)
    for j, title in enumerate(
        [
            "Published marks",
            "Isolated tiles",
            "Overlapping tiles",
            "Fine scan · overlap",
        ]
    ):
        p.text(
            318 + j * STEP + 165, 224, title, 24, TEAL if j == 2 else INK, True, "ma"
        )
    index = 0
    for i, s in enumerate(SEGMENTS):
        for number, r, c, rec, images in panels(cases[s], s, report):
            y = 277 + index * 306
            p.text(48, y + 20, f"{chr(65 + i)}{number}", 38, TEAL, True)
            p.text(48, y + 84, s, 22, INK, True)
            p.text(48, y + 124, f"Row {r}   Col {c}", 19, MUTED)
            p.text(48, y + 168, f"{rec['n_supervised']:,} centers", 20, MUTED)
            p.text(48, y + 218, "Average precision", 19, INK, True)
            a, b = (rec[k]["guard"]["ap"] for k in ("fixed", "overlap"))
            p.text(
                48,
                y + 248,
                f"{ap(a)}   →   {ap(b)}",
                23,
                TEAL if a is not None and b is not None and b > a else COLOR,
                True,
            )
            for j, img in enumerate(images):
                x = 318 + j * STEP
                p.pen.rectangle((x, y, x + STEP - 13, y + 285), fill="#d3dbd6")
                p.image.paste(
                    img, (x + (STEP - 12 - img.width) // 2, y + (286 - img.height) // 2)
                )
            index += 1
    require(index == 7, "Unexpected area count")
    p.rule(2424)
    p.text(
        48,
        2454,
        "Darker means marked ink or higher model response. Gray areas fall outside the comparison.",
        24,
        INK,
        True,
    )
    p.text(
        48,
        2500,
        "Every row uses the same accepted centers across all four images. Scores run from 0 to 1. Image scale varies by row.",
        22,
        MUTED,
    )
    p.text(
        48,
        2543,
        "Vesuvius Challenge data and segmentation contributors   /   CC BY-NC 4.0   /   Agreement with existing marks only",
        21,
        MUTED,
    )
    return p.png()


def example(folder):
    seg = SEGMENTS[0]
    origins, valid, maps, count = scores(ROOT, seg)
    r, c = next(
        (r, c)
        for r, c in origins
        if all(
            (r + y, c + x) in origins
            for y in (-128, 0, 128)
            for x in (-128, 0, 128, 256)
        )
    )
    info = read(folder / "map.json")
    require(
        info["segment"] == seg
        and info["origin_rc"] == [r, c]
        and info["shape_rc"] == [128, 256],
        "Wrong region",
    )

    def image(key):
        a = tifffile.imread(folder / (key + ".tif"))
        require(digest(a) == info["files"][key]["array_sha256"], "Changed output")
        return a

    keep = image("valid") > 0
    result = [image(k) for k in ("isolated", "score", "spread")]
    for j in range(2):
        k = origins.index((r, c + j * 128))
        sl = np.s_[:, j * 128 : (j + 1) * 128]
        require(
            (count[k] == 4).all() and np.array_equal(keep[sl], valid[k, 5]),
            "Wrong crop mask",
        )
        for a, key in zip(result[:2], ("fixed", "overlap"), strict=True):
            require(
                np.array_equal(a[sl][keep[sl]], maps[key][k, 5][keep[sl]]),
                "Crop scores differ",
            )
    p = Plate(1680, 1175)
    p.text(
        48,
        30,
        f"PHerc0841    /    {seg}     •     ROW {r}     /     COLUMN {c}     •     128 × 256",
        22,
        TEAL,
        True,
    )
    p.text(46, 79, "One CT crop, two ways to run the same detector", 45, INK, True)
    arr = image("stack")[10]
    lo, hi = np.percentile(arr[keep], [1, 99])
    gray = np.rint(255 * np.clip((arr.astype(float) - lo) / (hi - lo), 0, 1)).astype(
        "u1"
    )
    images = [
        Image.fromarray(gray).convert("RGB"),
        paint(np.clip(result[2] / 0.15, 0, 1), keep),
        paint(result[0], keep),
        paint(result[1], keep),
    ]
    for i, (title, img) in enumerate(
        zip(
            (
                "Donor CT · plane 10",
                "Disagreement across four windows",
                "Isolated 128-pixel tiles",
                "Overlapping windows",
            ),
            images,
            strict=True,
        )
    ):
        left = 48 + i % 2 * 814
        y = 166 + (i // 2) * 454
        p.text(left, y, title, 26, TEAL if i == 3 else INK, True)
        p.image.paste(img.resize((768, 384), Image.Resampling.NEAREST), (left, y + 46))
    p.text(
        48,
        1083,
        "Dark scores run from 0 to 1. Disagreement is weighted standard deviation, shown from 0 to 0.15. CT uses percentiles 1–99.",
        22,
        MUTED,
    )
    p.text(
        48,
        1125,
        "Vesuvius Challenge data   /   CC BY-NC 4.0   /   The first two adjacent fields with a full surrounding ring. No label selection.",
        21,
        MUTED,
    )
    return p.png()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--cache", type=Path, help="Local annotation cache for the seven regions"
    )
    group.add_argument(
        "--example",
        type=Path,
        help="Output from eight_region.py for the specified example",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.cache:
        raw = atlas(arrays(args.cache), read(ROOT / "metrics.json"))
        name = "atlas.png"
    else:
        raw = example(args.example)
        name = "workflow.png"
    if args.out:
        with args.out.open("xb") as f:
            f.write(raw)
    else:
        require((ROOT / name).read_bytes() == raw, "Figure differs")
    print(name, len(raw))
