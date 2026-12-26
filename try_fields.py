# SPDX-License-Identifier: MIT
"""Recreate two phone-width CT comparisons from the archived native renders."""

import argparse
import base64
import itertools
import zlib
from io import BytesIO
from pathlib import Path

import numpy as np
import support_view as source
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent / "results" / "try"
CASES = {
    "center": ("saved", 78, (102, 133, 133), 16),
    "directed": ("directed", 91, (0, 134, 134), 535),
}
PAPER = "#fbfaf3"
INK = "#142e31"
MUTED = "#3e5c60"
RED = "#b33219"
TEAL = "#006659"
GOLD = "#ffc33d"
WIDTH, HEIGHT = 864, 1134
TOP, PIXEL = 230, 16
LEFT = (32, 304, 576)


def example(data, case):
    """Choose a named saved edit, then its peak original error outside the crop."""
    mode, row, expected, count = CASES[case]
    record = data["cases"][data["featured"][mode]]
    p = source.focus(record)
    raw = zlib.decompress(base64.b64decode(record["data"], validate=True))
    if (record["segment"], record["center_rc"], record["mode"], p) != (
        "20250902170447",
        [108, 69],
        mode,
        (4, row, 311),
    ) or source.sha(raw) != record["hash"]:
        raise ValueError("Wrong field or comparison")
    *views, outside = source.unpack(raw)
    if not (
        outside[p]
        and outside.sum() == count
        and tuple(a[p] for a in views) == expected
        and np.array_equal(views[1][outside], views[2][outside])
    ):
        raise ValueError("Unexpected edge measurements")
    tiles = np.stack([a[4, row - 8 : row + 8, 296:312] for a in views])
    return tiles, outside[4, row, 296:312]


def render(data, case):
    """Nearest-neighbor magnification. One display level per original byte."""
    tiles, risk = example(data, case)
    _, r, values, n = CASES[case]
    image = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    draw = ImageDraw.Draw(image)

    def text(x, y, s, size, color=INK, anchor="lt", bold=False):
        kwargs = {
            "font": ImageFont.load_default(size=size),
            "anchor": anchor,
            "stroke_width": int(bold),
        }
        x0, y0, x1, y1 = draw.textbbox((x, y), s, **kwargs)
        if x0 < 5 or y0 < 5 or x1 > WIDTH - 5 or y1 > HEIGHT - 5:
            raise ValueError("Text outside chart: " + s)
        draw.text((x, y), s, fill=color, **kwargs)

    text(32, 25, "PHerc0343P  /  VC3D", 24, TEAL, bold=True)
    text(832, 25, case.upper() + " BRUSH", 24, TEAL, "rt", True)
    draw.line((32, 65, 832, 65), "#b1c7bd", 2)
    headline = (
        "A gray pixel can still be clipped"
        if case == "center"
        else "Why did this pixel turn black?"
    )
    text(32, 84, headline, 46, INK, bold=True)
    text(32, 145, "One saved edit, three crops of the same scan.", 31, MUTED)
    names = ["Original", "Extended", "Shifted check"]
    for left, tile, label, value, color in zip(
        LEFT, tiles, names, values, (RED, TEAL, INK), strict=True
    ):
        cx = left + 128
        text(cx, 195, label, 29, INK, "mt", True)
        image.paste(
            Image.fromarray(tile).resize((256, 256), Image.Resampling.NEAREST),
            (left, TOP),
        )
        x, y = left + 15 * PIXEL, TOP + 8 * PIXEL
        draw.rectangle((x, y, x + 15, y + 15), outline=GOLD, width=3)
        text(cx, 500, str(value), 53, color, "mt", True)
    draw.rectangle((35, 576, 53, 594), outline="#975a08", width=3)
    text(66, 572, f"Row {r}, column 311    /    Plane 4 at +51.84 microns", 28)
    draw.line((32, 623, 832, 623), "#b1c7bd", 2)
    text(32, 644, f"Row {r}", 26, INK, bold=True)
    for x, name, color in [
        (211, "Original", RED),
        (416, "Extended", TEAL),
        (626, "Shifted", INK),
    ]:
        if color == INK:
            draw.ellipse((x + 5, 648, x + 19, 662), outline=color, width=3)
        elif color == RED:
            draw.line((x, 655, x + 12, 655), color, 4)
            draw.line((x + 19, 655, x + 31, 655), color, 4)
        else:
            draw.line((x, 655, x + 31, 655), color, 6)
        text(x + 42, 644, name, 26, color)

    def xy(i, v):
        return (80 + 49 * i, 835 - int(v))

    # All observed bytes in these two profiles fit the same 0–140 axis.
    series = tiles[:, 8, :]
    if series.max() > 140:
        raise ValueError("Profile exceeds chart scale")
    for i, flag in enumerate(risk):
        if flag:
            cx = xy(i, 0)[0]
            draw.rectangle((cx - 24, 695, min(cx + 24, 833), 835), fill="#f9e2cc")
    for tick in (0, 70, 140):
        y = 835 - tick
        text(65, y, str(tick), 23, MUTED, "rm")
        draw.line((80, y, 831, y), "#c0cdc2", 2)
    for k in (1, 0, 2):
        pts = [xy(i, v) for i, v in enumerate(series[k])]
        if k == 1:
            draw.line(pts, TEAL, 8, joint="curve")
        elif k == 0:
            for (ax, ay), (bx, by) in itertools.pairwise(pts):
                for j in range(2):
                    u, v = j * 0.5, j * 0.5 + 0.32
                    draw.line(
                        (
                            ax + (bx - ax) * u,
                            ay + (by - ay) * u,
                            ax + (bx - ax) * v,
                            ay + (by - ay) * v,
                        ),
                        RED,
                        4,
                    )
            x, y = pts[-1]
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=RED)
        else:
            for x, y in pts:
                draw.ellipse(
                    (x - 6, y - 6, x + 6, y + 6), fill=PAPER, outline=INK, width=3
                )
    text(80, 853, "Column 296", 24, MUTED)
    text(821, 853, "311", 24, MUTED, "rt")
    draw.rectangle((305, 855, 322, 872), fill="#f9e2cc", outline="#bc6a2e", width=1)
    text(331, 853, "Outside original crop", 24, MUTED)
    draw.rounded_rectangle((30, 893, 834, 997), radius=10, fill="#e1eee5")
    text(432, 906, "Extended crop vs. shifted check across five planes", 25, TEAL, "mt")
    text(432, 946, f"All {n} outside samples agree.", 33, TEAL, "mt", True)
    text(
        32,
        1014,
        "20250902170447   /   Control (108, 69)   /   16 by 16 pixels",
        25,
        MUTED,
    )
    text(
        32, 1052, "CT bytes 0-255   /   Fine scan at 2.215 microns per voxel", 25, MUTED
    )
    text(
        32,
        1091,
        "Vesuvius Challenge and contributors  /  CC BY-NC 4.0  /  OpenAI Codex",
        22,
        MUTED,
    )
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def build():
    data = source.release()
    if data["source"] != source.SOURCE:
        raise ValueError("Unexpected source evidence")
    return {name + ".png": render(data, name) for name in CASES}


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--verify", action="store_true", help="Compare both released PNGs byte for byte"
    )
    mode.add_argument(
        "--output",
        type=Path,
        metavar="NEW_FOLDER",
        help="Write both comparisons into a new folder",
    )
    args = cli.parse_args()
    try:
        figures = build()
        if args.output:
            args.output.mkdir()
        for name, body in figures.items():
            if args.verify:
                if (ROOT / name).read_bytes() != body:
                    raise ValueError("Changed chart: " + name)
            else:
                with (args.output / name).open("xb") as dst:
                    dst.write(body)
            print(name, source.sha(body))
    except (OSError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
