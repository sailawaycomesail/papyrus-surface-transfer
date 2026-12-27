# SPDX-License-Identifier: MIT
"""Make the guide figure from the default cube and brush recipe. Pillow 13.0.0."""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np

import bounded_ct as bc
import bounded_edit as be
import range_recovery as rr


def build():
    from PIL import Image, ImageDraw, ImageFont

    cube = bc.fixture()
    stack = be.replay(be.EXAMPLE)
    old, new = stack["original_image"][4], stack["image"][4]
    volume = np.frombuffer(cube.data, np.uint8).reshape((64, 64, 64))
    page = Image.new("RGB", (1040, 1036), "#f4f6f2")
    draw = ImageDraw.Draw(page)
    ink, teal, muted = "#152c33", "#11645a", "#3d565f"

    def text(x, y, t, size, color=ink, limit=976):
        font = ImageFont.load_default(size=size)
        box = draw.textbbox((x, y), t, font=font, anchor="lt")
        rr.require(
            0 <= box[0] <= box[2] <= 1040
            and 0 <= box[1] <= box[3] <= 1036
            and box[2] - box[0] <= limit,
            "Caption overflow.",
        )
        draw.text((x, y), t, font=font, anchor="lt", fill=color)

    def panel(x, y, data, span=312, gain=1.5, mark=None):
        values = np.nan_to_num(data.astype(float), nan=0)
        rgb = np.clip(np.rint(gain * values), 0, 255).astype(np.uint8)
        rgb = np.repeat(rgb[:, :, None], 3, axis=2)
        rgb[~np.isfinite(data)] = (82, 54, 106)
        patch = Image.fromarray(rgb).resize((span, span), Image.Resampling.NEAREST)
        page.paste(patch, (x, y))
        if mark is not None:
            cx, cy = [round((v + 0.5) * span / len(data)) for v in mark]
            for r, width, color in [(14, 6, "#0c2929"), (13, 3, "#7afad5")]:
                draw.ellipse(
                    (x + cx - r, y + cy - r, x + cx + r, y + cy + r),
                    outline=color,
                    width=width,
                )

    text(32, 28, "PHerc0343P    /    8.64 micrometers    /    KEY 26/16/26", 23, teal)
    text(32, 69, "What changes when the surface moves?", 45)
    text(
        32,
        133,
        "A one-voxel lift at the center tapers to zero over 12 pixels.",
        27,
        muted,
    )
    for x, heading, image in zip(
        (32, 364, 696),
        ("Original surface", "After the edit", "Absolute change"),
        (old, new, np.abs(new - old)),
        strict=True,
    ):
        text(x, 195, heading, 29, ink, 312)
        panel(x, 237, image, gain=3 if x == 696 else 1.5)
    for i, (x, v) in enumerate(
        zip(
            (32, 364, 696),
            (old[32, 32], new[32, 32], abs(new[32, 32] - old[32, 32])),
            strict=True,
        )
    ):
        text(x, 567, f"{'Center' if i < 2 else 'Difference'}  {v:.4f}", 25, teal, 312)
    draw.line((32, 619, 1008, 619), fill="#adbfbb", width=2)
    x, y, z = np.rint(
        np.array(bc.cases()[cube.key]["xyz"]) - np.array(cube.origin_zyx[::-1])
    ).astype(int)
    panel(32, 653, volume[z], span=244, mark=(x, y))
    panel(292, 653, volume[:, y, :], span=244, mark=(x, z))
    text(32, 915, f"XY   /   Z {z + cube.origin_zyx[0]}", 23, muted)
    text(292, 915, f"XZ   /   Y {y + cube.origin_zyx[1]}", 23, muted)
    text(568, 657, "Original CT sections", 31)
    for i, line in enumerate(
        [
            "Rings mark the nearest voxel",
            "before the edit. Its value is 72.",
            "The surface interpolates",
            "between neighboring voxels.",
        ]
    ):
        text(568, 715 + i * 37, line, 25, muted, 440)
    text(568, 893, "Purple indicates no support.", 24, teal, 440)
    text(
        32,
        971,
        "Display gain 1.5x for CT, 3x for change. Intensities above are unscaled.",
        21,
        muted,
    )
    text(
        32,
        1003,
        "Vesuvius Challenge and contributors   /   CC BY-NC 4.0   /   OpenAI Codex",
        18,
        muted,
    )
    buffer = BytesIO()
    page.save(buffer, format="PNG")
    return buffer.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, help="Write a new file instead of verifying"
    )
    args = parser.parse_args()
    data = build()
    if args.out:
        rr.deposit(args.out, data)
    elif (bc.ROOT / "results/bounded/preview.png").read_bytes() != data:
        raise SystemExit("Figure differs.")
    print(len(data), rr.sha(data))
