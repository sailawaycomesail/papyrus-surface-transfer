# SPDX-License-Identifier: MIT
"""Draw the layer 13 comparison from the first PHerc0814 example. Pillow 13.0.0."""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
import physical as ph

PAPER, INK, MUTED = "#f6f5ef", "#143437", "#49625f"
RUST, TEAL, EDGE = "#a34417", "#006356", "#b9cac2"
OUTSIDE = (95, 65, 126)


def measurements():
    """Use the viewer's intersection of all three sampling masks."""
    data = ph.example()
    physical, valid = ph.layers(data)
    integer, inside = ph.draw(data, ph.STEPS * ph.VOXEL)
    common = valid & inside & inside[::-1]
    a, b = ph.rounded(integer), ph.rounded(physical)
    ph.require(common[:, 32, 32].all(), "Missing center sample.")
    ph.require(np.array_equal(b[common], data["layers"][common]), "Reference differs.")
    return a, b, common


def error_color(delta):
    ratio = np.minimum(1.0, np.asarray(delta)[..., None] / 32)
    return np.rint([22, 37, 39] + ratio * [233, 117, 13]).astype(np.uint8)


def build():
    from PIL import Image, ImageDraw, ImageFont

    k = 13
    a, b, common = measurements()
    x0, x1, x2 = 32, 378, 724
    span = 325
    positions = (x0, x1, x2)
    values = (int(a[k, 32, 32]), int(b[k, 32, 32]))
    old = ph.STEPS[k] * ph.VOXEL
    new = ph.DEPTH[k]
    ph.require(
        max(a[:, 32, 32].max(), b[:, 32, 32].max()) <= 160,
        "Center profile exceeds chart scale.",
    )
    error = np.abs(a[k].astype(np.int16) - b[k])
    changed = int(np.count_nonzero(error[common[k]]))
    count = int(common[k].sum())
    page = Image.new("RGB", (1080, 980), PAPER)
    draw = ImageDraw.Draw(page)

    def text(x, y, s, size, color=INK, limit=1016, right=False, weight=0):
        f = ImageFont.load_default(size=size)
        style = {"font": f, "anchor": "rt" if right else "lt", "stroke_width": weight}
        box = draw.textbbox((x, y), s, **style)
        ph.require(
            0 <= box[0] <= box[2] <= page.width
            and 0 <= box[1] <= box[3] <= page.height
            and box[2] - box[0] <= limit,
            "Figure label overflow: " + s,
        )
        draw.text((x, y), s, fill=color, **style)

    def patch(x, image, is_error=False):
        y = 222
        rgb = (
            error_color(image) if is_error else np.repeat(image[..., None], 3, axis=-1)
        )
        rgb[~common[k]] = OUTSIDE
        page.paste(
            Image.fromarray(rgb).resize((span, span), Image.Resampling.NEAREST), (x, y)
        )
        cx, cy = x + span // 2, y + span // 2
        for color, width, radius in (("#123538", 5, 11), ("#67ffdc", 2, 10)):
            draw.ellipse(
                (cx - radius, cy - radius, cx + radius, cy + radius),
                outline=color,
                width=width,
            )
            for dx, dy in ((-1, 0), (1, 0), (0, 1), (0, -1)):
                draw.line(
                    (cx + dx * 9, cy + dy * 9, cx + dx * 23, cy + dy * 23),
                    fill=color,
                    width=width,
                )

    draw.rectangle((0, 0, 1079, 6), fill=TEAL)
    text(x0, 30, "PHerc0814    /    " + ph.EXAMPLE, 25, TEAL)
    draw.rounded_rectangle((877, 19, 1048, 59), 6, fill=INK)
    text(907, 29, f"LAYER  {k}", 23, PAPER, 140)
    text(x0, 79, "One pixel, two sampling depths", 55, weight=1)
    text(
        x0,
        143,
        f"A shift of {new - old:.4f} micrometers along the normal restores the published value.",
        27,
        MUTED,
    )
    for x, label, col in zip(
        positions,
        ("One voxel per layer", "Matched depth", "Absolute change"),
        (RUST, TEAL, INK),
        strict=True,
    ):
        text(x, 184, label, 34, col, span)
    patch(x0, a[k])
    patch(x1, b[k])
    patch(x2, error, True)
    for x, v, note, color in zip(
        positions,
        (*values, abs(values[0] - values[1])),
        (f"+{old:.4f} micrometers", f"+{new:.4f} micrometers", "CT intensity units"),
        (RUST, TEAL, INK),
        strict=True,
    ):
        text(x, 563, str(v), 52, color, 73, weight=1)
        text(x + 76, 579, note, 23, MUTED, span - 76)
    text(x0, 630, "CT scale   0 to 255", 24, MUTED, span)
    draw.rectangle((x1, 628, x1 + 23, 651), fill=OUTSIDE)
    text(x1 + 35, 630, "Outside shared area", 24, MUTED, span - 35)
    text(x2, 630, "0", 24, MUTED)
    scale = error_color(np.linspace(0, 32, 237))[None, :, :]
    page.paste(Image.fromarray(scale).resize((237, 21)), (x2 + 29, 630))
    text(1048, 630, "32+", 24, MUTED, right=True)

    draw.line((32, 675, 1048, 675), fill=EDGE, width=2)
    text(32, 697, "Center CT by layer", 30, INK, 300)
    for x, color, label in ((337, RUST, "One voxel"), (512, TEAL, "Matched")):
        draw.line((x, 709, x + 28, 709), fill=color, width=5)
        text(x + 38, 698, label, 24, color, 134)
    chart = Image.new("RGB", (590 * 3, 150 * 3), PAPER)
    trace = ImageDraw.Draw(chart)

    def px(j):
        return 6 + 28 * j

    def py(v):
        return round(139 - 0.8 * int(v))

    cx = px(k)
    trace.rectangle(((cx - 9) * 3, 0, (cx + 9) * 3, 449), fill="#ebdfb9")
    for level in (0, 80, 160):
        y = py(level)
        trace.line((0, 3 * y, 1715, 3 * y), fill=EDGE, width=4)
        text(77, 745 + y - 8, str(level), 21, MUTED, right=True)
    for layer in (0, 5, 10, k, 15, 20):
        text(
            83 + px(layer) + 11,
            900,
            str(layer),
            21,
            INK if layer == k else MUTED,
            right=True,
        )
    for arr, color, width in ((b, TEAL, 5), (a, RUST, 3)):
        points = [(px(j) * 3, py(v) * 3) for j, v in enumerate(arr[:, 32, 32])]
        trace.line(points, fill=color, width=width * 3, joint="curve")
        x, y = points[k]
        trace.ellipse(
            (x - 15, y - 15, x + 15, y + 15), fill=color, outline=PAPER, width=3
        )
    page.paste(chart.resize((590, 150), Image.Resampling.LANCZOS), (83, 745))

    draw.line((684, 698, 684, 915), fill=EDGE, width=2)
    text(712, 697, f"Layer {k} mismatches", 30, INK, 336)
    text(712, 744, "One voxel", 26, RUST)
    text(1048, 740, f"{changed:,}", 32, RUST, right=True)
    text(712, 787, "Matched", 26, TEAL)
    text(1048, 783, "0", 32, TEAL, right=True)
    text(712, 835, "Against the published CT", 23, MUTED, 338)
    text(712, 866, f"at {count:,} pixels covered by", 23, MUTED, 338)
    text(712, 897, "all three viewer methods.", 23, MUTED, 338)
    draw.line((32, 936, 1048, 936), fill=EDGE, width=2)
    text(
        32,
        952,
        "Vesuvius Challenge and contributors    /    CC BY-NC 4.0    /    OpenAI Codex",
        20,
        MUTED,
    )
    buffer = BytesIO()
    page.save(buffer, format="PNG")
    return buffer.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, help="Write a new PNG instead of checking the guide figure."
    )
    args = parser.parse_args()
    raw = build()
    if args.out:
        with args.out.open("xb") as f:
            f.write(raw)
    elif (ph.ROOT / "preview.png").read_bytes() != raw:
        raise SystemExit("Figure differs.")
    print(len(raw), ph.digest(raw))
