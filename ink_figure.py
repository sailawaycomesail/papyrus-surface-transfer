"""Render the first preselected tile from each held-out segment, offline."""

import json

import numpy as np
from ink import MANIFEST, OUT
from PIL import Image, ImageDraw
from probes import font


def heatmap(values):
    """One fixed display scale for binary labels and unbounded regression scores."""
    low = np.array([18, 37, 52])
    high = np.array([255, 209, 103])
    x = np.clip(values, 0, 1)[..., None]
    return np.rint(low + x * (high - low)).astype("u1")


def main():
    summary = json.loads((OUT / "scores.json").read_text())
    with np.load(OUT / "heldout.npz", allow_pickle=False) as data:
        native, identity, smooth = [
            data[k + "_display"] / 3 for k in ("native", "identity", "smooth")
        ]
        iy, sy = data["identity"][:5], data["smooth"][:5]
        labels = data["labels"][:5]
    if (labels == 255).any():
        raise ValueError("Only fully supervised demonstration tiles are displayed")
    top, step, size = 217, 222, 190
    width, height = 1530, top + step * 5 + 126
    img = Image.new("RGB", (width, height), "#f6f5f0")
    draw = ImageDraw.Draw(img)

    def label(x, y, s, sz=18, bold=False, color="#173436"):
        draw.text((x, y), s, font=font(sz, bold), fill=color)

    label(42, 27, "Ink prediction on five held-out papyrus segments", 39, True)
    ncc = summary["geometry"]["ct_agreement"]
    ap = summary["segment_macro"]
    line = (
        f"Smooth registration raised median CT correlation from {ncc['identity']['median_ncc']:.3f} to {ncc['smooth']['median_ncc']:.3f}. "
        f"Mean segment average precision fell from {ap['identity']['ap']:.3f} to {ap['smooth']['ap']:.3f}."
    )
    label(44, 88, line, 20)
    cols = [270, 474, 678, 899, 1103, 1307]
    for i, j, text in [
        (0, 2, "SURFACE CT"),
        (3, 3, "ANNOTATION"),
        (4, 5, "HELD-OUT MODEL SCORES"),
    ]:
        label(cols[i], 136, text, 15, True, "#16715d")
        draw.line((cols[i], 160, cols[j] + size, 160), fill="#a1bab1", width=2)
    label(43, 175, "PHerc0139", 20, True)
    for x, name in zip(
        cols,
        (
            "Native reference",
            "Unchanged XYZ",
            "Smooth warp",
            "Published ink",
            "Unchanged XYZ",
            "Smooth warp",
        ),
    ):
        label(x, 176, name, 18, True)
    for i, site in enumerate(MANIFEST["tiles"][:5]):
        y = top + step * i
        ident = site["segment"]
        wrap = MANIFEST["segments"][ident]["label_path"].split("-w")[1].split("_")[0]
        stats = summary["segments"][ident]["metrics"]
        draw.line((43, y - 11, 1497, y - 11), fill="#ced3cf")
        label(43, y + 2, "w" + wrap, 26, True)
        label(43, y + 42, ident, 17)
        label(
            43,
            y + 72,
            "Tile " + ", ".join(map(str, site["tile"])),
            16,
            False,
            "#3e5c5c",
        )
        label(43, y + 118, "Segment AP", 16, True)
        label(
            43,
            y + 148,
            f"{stats['identity']['ap']:.3f}  →  {stats['smooth']['ap']:.3f}",
            21,
            True,
            "#146d5b",
        )
        for j, a in enumerate(
            [native[i], identity[i], smooth[i], labels[i], iy[i], sy[i]]
        ):
            if j < 3:
                pixels = np.clip((a - 25) * 255 / 150, 0, 255).astype("u1")
            elif j == 3:
                pixels = heatmap(a)
            else:
                pixels = heatmap((a - 0.05) / 0.65)
            resample = Image.Resampling.NEAREST if j == 3 else Image.Resampling.BILINEAR
            img.paste(
                Image.fromarray(pixels).resize((size, size), resample), (cols[j], y)
            )
    y = top + 5 * step - 7
    label(
        43,
        y,
        "First selected 128 × 128 tile per segment. AP uses all eight tiles in that segment. Images show the mean of native layer indices 13 to 15.",
        17,
    )
    label(
        43,
        y + 33,
        "Gold indicates annotated ink or a higher model score. The display spans scores 0.05 to 0.70. Model outputs are uncalibrated.",
        17,
    )
    label(
        43,
        y + 66,
        "PHerc0139  ·  9.362 µm voxels  ·  Vesuvius Challenge data and derived images under CC BY-NC 4.0.",
        16,
        False,
        "#42615f",
    )
    img.save(OUT / "comparison.png")


if __name__ == "__main__":
    main()
