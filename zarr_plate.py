# SPDX-License-Identifier: MIT
"""Make the static, phone-sized center-layer comparison from the published CT."""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
import zarr_compare as source
from PIL import Image, ImageDraw, ImageFont


def build():
    stacks = source.measure(source.ARCHIVE)
    mask = np.isnan(stacks["partial"])
    changed = stacks["filled"] != stacks["full"]
    if not np.array_equal(changed, mask) or mask.sum() != 6202:
        raise ValueError("Unexpected omission experiment")
    gray = int(np.count_nonzero(changed & (stacks["filled"] > 0)))
    panel = Image.new("RGB", (900, 995), "#F7F7F1")
    canvas = ImageDraw.Draw(panel)
    ink, muted, accent = "#132F33", "#405B60", "#086356"

    def put(x, y, s, size, fill=ink):
        font = ImageFont.load_default(size=size)
        if canvas.textbbox((x, y), s, font=font, anchor="lt")[2] > 883:
            raise ValueError("Label overflow")
        canvas.text((x, y), s, font=font, fill=fill, anchor="lt")

    put(32, 30, "PHerc0343P    /    CENTER LAYER    /    8.64 MICRON CT", 23, accent)
    put(30, 80, "A missing block can look gray", 53)
    put(
        32, 158, "Same surface and depth. One CT block withheld on the left.", 27, muted
    )
    for col, (key, title) in enumerate(
        [("filled", "Zero fill"), ("full", "Both blocks present")]
    ):
        x = 32 + col * 428
        put(x, 229, title, 33)
        layer = stacks[key][1]
        raster = np.rint(np.clip(layer / 180, 0, 1) * 255).astype("u1")
        tile = (
            Image.fromarray(raster)
            .resize((404, 404), Image.Resampling.NEAREST)
            .convert("RGB")
        )
        panel.paste(tile, (x, 283))
        cx, cy = x + 19 * 4 + 2, 283 + 52 * 4 + 2
        for radius, color, width in [(19, "#172B2B", 10), (19, "#FFDA51", 5)]:
            canvas.ellipse(
                (cx - radius, cy - radius, cx + radius, cy + radius),
                outline=color,
                width=width,
            )
        put(x, 713, f"{layer[52, 19]:.2f}", 53, accent)
        put(x + 188, 731, "at row 52, col 19", 24, muted)
    canvas.line((32, 793, 866, 793), fill="#A5BDB8", width=2)
    put(32, 820, f"{gray:,} affected samples still read above zero.", 35)
    put(
        32,
        880,
        "Across three layers, 6,202 samples needed the withheld block.",
        26,
        muted,
    )
    put(
        32,
        936,
        "Display range 0 to 180   /   Vesuvius Challenge and contributors   /   CC BY-NC 4.0",
        21,
        muted,
    )
    data = BytesIO()
    panel.save(data, format="PNG", compress_level=9)
    return data.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path)
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    data = build()
    if args.verify:
        if data != (source.ROOT / "comparison.png").read_bytes():
            raise ValueError("Comparison differs from the reference rendering")
        print("Verified comparison against the two CT blocks")
    else:
        with args.output.open("xb") as out:
            out.write(data)


if __name__ == "__main__":
    main()
