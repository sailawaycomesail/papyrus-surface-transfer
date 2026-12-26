"""Draw two prespecified PHerc0009B comparisons from the exact scored arrays."""

import argparse
from base64 import b64decode
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from canvas_score import DATA, compare, require
from canvas_view import encode


def build():
    doc, views = compare()
    fields = doc["fields"]
    j = min(
        range(len(fields)),
        key=lambda i: fields[i]["detail"]["villa"] - fields[i]["detail"]["affine"],
    )
    drawing = Image.new("RGB", (1040, 1160), "#f7f6ee")
    d = ImageDraw.Draw(drawing)
    dark, teal, muted = "#142d35", "#076353", "#344f57"

    def line(x, y, text, size, color=dark, limit=1018):
        font = ImageFont.load_default(size=size)
        require(
            d.textbbox((x, y), text, font=font, anchor="lt")[2] <= limit, "Overflow"
        )
        d.text((x, y), text, font=font, fill=color, anchor="lt")

    line(
        28,
        26,
        "PHerc0009B    /    TWO RENDERS OF THE SAME SCAN    /    LEVEL 2",
        24,
        teal,
    )
    line(26, 72, "Where does the original texture land?", 49)
    line(
        28,
        139,
        "A local map beat resizing in 78 of 78 windows on one segment.",
        30,
        muted,
    )
    for row, i in enumerate([0, j]):
        y = 200 + row * 425
        origin = fields[i]["origin"]
        title = "First window" if row == 0 else "Smallest advantage over affine"
        line(28, y, f"{title}    /    tile origin {origin[0]}, {origin[1]}", 27, teal)
        stack = np.frombuffer(b64decode(encode(views[i])), dtype="u1").reshape(
            6, 64, 64
        )
        for col, (m, label, key) in enumerate(
            [
                (0, "Replacement", None),
                (2, "Resize", "resize") if not row else (4, "Affine", "affine"),
                (5, "Villa local", "villa"),
            ]
        ):
            x = 28 + col * 332
            tile = (
                Image.fromarray(stack[m])
                .resize((320, 320), Image.Resampling.NEAREST)
                .convert("RGB")
            )
            drawing.paste(tile, (x, y + 44))
            score = "reference" if not key else f"r = {fields[i]['detail'][key]:.4f}"
            line(x, y + 378, f"{label}  {score}", 24, limit=x + 321)
    line(
        28,
        1051,
        "Detail after averaging 109 depths. Each square shows 64 x 64 pixels.",
        26,
        muted,
    )
    line(
        28,
        1090,
        "These correlations measure texture agreement. No ink labels were scored.",
        24,
        muted,
    )
    line(
        28,
        1130,
        "Vesuvius Challenge and contributors   /   CC BY-NC 4.0   /   Prepared with OpenAI Codex",
        19,
        teal,
    )
    out = BytesIO()
    drawing.save(out, format="PNG")
    return out.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", type=Path, help="write a new PNG instead of verifying")
    args = p.parse_args()
    data = build()
    if args.write:
        with args.write.open("xb") as f:
            f.write(data)
    else:
        require(data == (DATA / "preview.png").read_bytes(), "Plate mismatch")
