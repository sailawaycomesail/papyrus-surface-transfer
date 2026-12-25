"""Display every w016 detector output on a common scale, without label overlays."""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cross_predict import ROOT, VIEWS, load, validate
from cross_view import INK, MUTED, PAPER, TEAL, TITLE, read, write


def palette(scores):
    """One monotone luminance ramp for all conditions, clamped only for display."""
    anchors = np.array(
        [[28, 39, 53], [52, 80, 98], [97, 140, 145], [225, 181, 103], [255, 243, 176]]
    )
    scaled = np.clip((np.asarray(scores, dtype=float) + 1.4) / 3, 0, 1) * 4
    return np.rint(
        np.stack([np.interp(scaled, np.arange(5), a) for a in anchors.T], axis=-1)
    ).astype(np.uint8)


def draw():
    scores = load(ROOT / "scores.npz")
    validate(scores, read(ROOT / "scores.json"), True)
    stats = read(ROOT / "results.json")["metrics"]
    canvas = Image.new("RGB", (1668, 1254), PAPER)
    pencil = ImageDraw.Draw(canvas)

    def label(x, y, txt, size=20, color=INK, bold=False):
        f = ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size)
        pencil.text((x, y), txt, fill=color, font=f)

    label(
        45,
        28,
        "PHerc0139    /    w016                          FIXED DETECTOR    •    ONLINE VALIDATION",
        20,
        TEAL,
        True,
    )
    label(42, 69, "The same model, six CT inputs", 45, INK, True)
    label(
        45,
        139,
        "Each column shows the same two regions. Average precision uses all 178,146 validation pixels across both.",
        24,
        MUTED,
    )
    origins = scores["origin_rc"] // 128
    seen = set()
    for i, key in enumerate(VIEWS):
        x = 45 + i * 267
        label(x, 212, TITLE[key], 23, TEAL if key == "smooth" else INK, True)
        ap = stats["all"]["original"][key]["ap"]
        label(x, 247, f"AP  {ap:.3f}", 23, TEAL if key == "smooth" else MUTED)
        for j, (start, region) in enumerate([(14, "left"), (28, "right")]):
            y = 304 + j * 437
            pencil.rectangle((x, y, x + 245, y + 409), fill="#d5dcd7")
            for k, (r, c) in enumerate(origins):
                if not start <= c < start + 3:
                    continue
                a = scores[key][k]
                if not (38 <= r < 43 and np.isfinite(a).all()):
                    raise ValueError("Unexpected score or origin")
                tile = Image.fromarray(palette(a)).resize(
                    (82, 82), Image.Resampling.LANCZOS
                )
                canvas.paste(tile, (int(x + 82 * (c - start)), int(y + 82 * (r - 38))))
                seen.add((key, k))
    if len(seen) != len(origins) * len(VIEWS):
        raise ValueError("A tile was omitted")
    pencil.line((45, 1173, 1625, 1173), fill="#b8c6c1", width=2)
    label(45, 1194, "Logit", 19, INK, True)
    label(118, 1194, "−1.4", 19, MUTED)
    ramp = np.tile(np.linspace(-1.4, 1.6, 192), (19, 1))
    canvas.paste(Image.fromarray(palette(ramp)), (173, 1198))
    label(377, 1194, "+1.6", 19, MUTED)
    label(
        470,
        1194,
        "Gray gaps have no selected tile. Scores are uncalibrated. Vesuvius Challenge data · CC BY-NC 4.0",
        19,
        MUTED,
    )
    buf = BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "detector.png")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    write(a.out, draw(), a.verify)
