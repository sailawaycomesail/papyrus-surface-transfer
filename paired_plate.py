# SPDX-License-Identifier: MIT
"""Rebuild a static view of the saved result, including the two December traces."""

import argparse
import base64
from pathlib import Path

import field_return as field
import fine_projection as fine
import numpy as np
import paired_samples
from atlas_figure import SUB, TEAL, Art, S
from field_return import require
from fieldmap_plate import intersection, signed, tone
from PIL import Image, ImageDraw

DEST = paired_samples.ROOT / "comparison.png"


def array(src):
    return np.frombuffer(base64.b64decode(src, validate=True), dtype=np.uint8)


def plane(case, key):
    item = case["planes"][key]
    h, w = item["shape"]
    z = item["z"][1]
    require(w == h, "Expected square native image")
    cut = array(item["bytes"]).reshape(3, h, w)[1]
    size = 424 * S
    image = tone(cut).resize((size, size), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(image)
    for k in ("axial", "profile") if key == "december" else (key,):
        pts = intersection(np.asarray(case["edit"][k]), z)
        pts = (pts - item["origin"] + 0.5) * (size / w)
        color = {"axial": "#61f6ee", "profile": "#ffbf53"}.get(k, "#ffffff")
        if k == "profile":
            runs = [pts[i : i + 8] for i in range(0, 512, 12)]
        else:
            runs = [pts]
        for stroke, width in [("#132127", 11), (color, 6)]:
            for line in runs:
                draw.line([tuple(p) for p in line], fill=stroke, width=width)
    return image


def figure():
    rows = paired_samples.cases()
    try:
        case = next(rows)
    finally:
        rows.close()
    require(
        case["segment"] == "20250904233748"
        and case["center"] == [21, 70]
        and case["pulse"] == 48
        and case["gap"]["above_both"] == 2,
        "Unexpected case",
    )
    base, edit = [array(b).reshape(312, 312) for b in case["surface"]]
    require(
        np.count_nonzero(edit != base) == 94101
        and case["moved"] == 25
        and round(case["peak"], 2) == 5.45,
        "Unexpected saved edit",
    )
    p = Art(1352)
    p.text(
        60,
        35,
        "PHerc0343P    /    20250904233748    /    ROW 21, COLUMN 70    /    SAVED VC3D EDIT",
        20,
        TEAL,
        "Sans-Bold",
    )
    p.text(56, 81, "One edit, two December placements", 53, style="Serif")
    p.text(
        60,
        155,
        "The same fine-grid edit yields two different traces on the same December CT section.",
        25,
        SUB,
    )
    for i, (k, label) in enumerate(
        [("historical", "Historical"), ("fine", "Fine scan"), ("december", "December")]
    ):
        x = 60 + 448 * i
        p.text(x, 220, label, 25, style="Sans-Bold")
        p.text(
            x + 424, 225, "Z " + str(case["planes"][k]["z"][1]), 20, SUB, "Sans", "rt"
        )
        p.image.paste(plane(case, k), (x * S, 264 * S))
    p.text(60, 708, "White · shared", 21, SUB, "Sans-Bold")
    p.text(508, 708, "Native XY · ~475 µm wide", 21, SUB)
    p.text(956, 708, "Axial · solid", 20, TEAL, "Sans-Bold")
    p.text(1380, 708, "Profile · dashed", 20, "#994515", "Sans-Bold", "rt")
    for i, (label, img) in enumerate(
        [
            ("Before", tone(base)),
            ("After 48 pushes", tone(edit)),
            ("After minus before", signed(edit.astype(int) - base)),
        ]
    ):
        x = 60 + i * 448
        p.text(x, 778, label, 25, style="Sans-Bold")
        p.image.paste(
            img.resize((424 * S, 424 * S), Image.Resampling.NEAREST), (x * S, 820 * S)
        )
    p.text(
        60,
        1261,
        "Fine surface · 312 × 312 · peak shift 5.45 µm · grayscale window 32–160",
        20,
        SUB,
    )
    p.text(956, 1261, "Blue −32", 20, "#205290", "Sans-Bold")
    p.text(1380, 1261, "Orange +32", 20, "#994515", "Sans-Bold", "rt")
    p.text(
        60,
        1311,
        "Vesuvius Challenge contributors · CC BY-NC 4.0 · test by OpenAI Codex agents · no expert sheet assessment",
        18,
        SUB,
    )
    return p.bytes()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    g = cli.add_mutually_exclusive_group(required=True)
    g.add_argument("--output", type=Path)
    g.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    body = figure()
    if args.verify:
        require(body == field.blob(DEST), "Unexpected comparison plate")
    else:
        with fine.new_path(args.output).open("xb") as f:
            f.write(body)
    print("Paired surface and CT plate verified.")


if __name__ == "__main__":
    main()
