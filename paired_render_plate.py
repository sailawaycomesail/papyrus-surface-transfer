"""Draw the first scored window and smallest local gain for each scroll."""

import argparse
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from paired_coords import VIEWS, check
from paired_layers import DATA
from paired_view import scaled
from paired_window import Inputs, run


def selections(rows):
    """Follow plan order, retaining the first row in case of an exact tie."""
    for sample in dict.fromkeys(row["sample"] for row in rows):
        ids = [
            i
            for i, row in enumerate(rows)
            if row["sample"] == sample and "detail" in row
        ]
        check(ids, "No scored row for this scroll")
        weakest = min(
            ids, key=lambda i: rows[i]["detail"]["villa"] - rows[i]["detail"]["affine"]
        )
        yield sample, (ids[0], weakest)


def build():
    doc, pictures = run(Inputs())
    summary = doc["summary"]["all"]["detail"]
    counts = summary["affine"]
    groups = list(selections(doc["rows"]))
    width = 1040
    bottom = 212 + 934 * len(groups)
    output = Image.new("RGB", (width, bottom + 184), "#f8f7f1")
    draw = ImageDraw.Draw(output)
    ink, cool, warm = "#142c36", "#006355", "#983717"
    subdued = "#425863"

    def line(x, y, text, size, color=ink, limit=1014, right=False, center=False):
        font = ImageFont.load_default(size=size)
        anchor = "mt" if center else ("rt" if right else "lt")
        args = {"font": font, "anchor": anchor}
        left, _, end, low = draw.textbbox((x, y), text, **args)
        check(left >= 20 and end <= limit and low < output.height, f"Overflow: {text}")
        draw.text((x, y), text, fill=color, **args)
        return left

    line(28, 24, "THREE SCROLLS     /     PAIRED RENDERS     /     LEVEL 2", 27, cool)
    line(26, 73, "How closely does the texture match?", 52)
    line(
        28,
        148,
        f"Villa local beat affine in {counts['wins']} of {summary['scored']} scored windows."
        f" {summary['planned'] - summary['scored']} could not be scored.",
        28,
        subdued,
    )
    for group, (sample, indices) in enumerate(groups):
        top = 212 + group * 934
        draw.rectangle((0, top, width - 1, top + 68), fill=ink)
        line(28, top + 17, sample, 35, "#ffffff")
        entries = [r for r in doc["rows"] if r["sample"] == sample]
        n = sum("detail" in row for row in entries)
        line(1012, top + 21, f"{n} of {len(entries)} scored", 28, "#ffffff", right=True)
        for which, idx in enumerate(indices):
            row = doc["rows"][idx]
            stack = scaled(*pictures[idx])
            score = row["detail"]
            y = top + 94 + which * 420
            label = ("First scored window", "Smallest local gain")[which]
            lost = score["villa"] < score["affine"]
            if lost and which:
                label = "Lowest gain (affine wins)"
            accent = warm if lost else cool
            line(28, y, label, 32, accent, limit=414)
            line(
                1012,
                y + 2,
                f"Segment {row['segment']}   /   stratum {row['stratum']}",
                29,
                subdued,
                right=True,
            )
            for col, (method, name) in enumerate(
                (
                    ("replacement", "Replacement"),
                    ("affine", "Affine"),
                    ("villa", "Villa local"),
                )
            ):
                x = 28 + 332 * col
                pixels = stack[VIEWS.index(method)]
                check(pixels.shape == (64, 64), "Expected a 64 x 64 patch")
                tile = Image.fromarray(pixels).resize(
                    (320, 320), Image.Resampling.NEAREST
                )
                output.paste(tile, (x, y + 45))
                caption = f"{name}   r = {score[method]:.4f}" if col else "Replacement"
                left = line(
                    x + 160,
                    y + 376,
                    caption,
                    30,
                    accent if col == 2 else ink,
                    limit=x + 318,
                    center=True,
                )
                check(left >= x + 2, "Caption outside tile")
    draw.line((28, bottom, 1012, bottom), fill=subdued, width=2)
    line(
        28,
        bottom + 23,
        "Pearson r compares each mapped original with the replacement.",
        28,
    )
    line(
        28,
        bottom + 63,
        "Each square shows 64 x 64 pixels at 5x. Contrast is fixed within a row.",
        26,
        subdued,
    )
    line(
        28,
        bottom + 100,
        "Detail is clipped at +/-3 reference SD for display. No ink labels were used.",
        25,
        subdued,
    )
    line(
        28,
        bottom + 144,
        "Vesuvius Challenge and contributors   /   CC BY-NC 4.0   /   Prepared with OpenAI Codex",
        21,
        cool,
    )
    buf = BytesIO()
    output.save(buf, format="PNG")
    return buf.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", type=Path, help="write a new PNG instead of verifying"
    )
    args = parser.parse_args()
    data = build()
    if args.write:
        with args.write.open("xb") as f:
            f.write(data)
    else:
        check(data == (DATA / "preview.png").read_bytes(), "Plate mismatch")
