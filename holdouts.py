"""Re-render every axial holdout from the acquired 64-cubes, without snapping."""

from __future__ import annotations

import json

import numpy as np
from coarse import PAIRS
from ct import Volume
from PIL import Image, ImageDraw, ImageFont
from register import OUT
from scipy import ndimage


def comparison(report, old, new, point):
    # Each source box is centered at x. Sampling the central 48x48 leaves
    # eight voxels on each side, enough for the measured lateral shifts.
    x = np.asarray(point["old_xyz"])
    old_start = np.rint(x[::-1] - 31.5).astype(int)
    new_start = old_start + [
        (int(np.rint(report["coarse_shift_z"] / 64)) - 1) * 64,
        0,
        0,
    ]
    a = old.chunk(tuple(old_start // 64)).astype(np.float32)
    b = new.box(new_start, (192, 64, 64)).astype(np.float32)
    j, i = np.indices((48, 48))
    xyz = np.stack([i - 23.5, j - 23.5, np.zeros_like(j)], axis=0) + x[:, None, None]
    matrix = np.array(report["matrix"])
    shift = np.array(report["training_median_translation_xyz"])
    affine = np.einsum("ij,jhw->ihw", matrix[:, :3], xyz) + matrix[:, 3, None, None]

    def sample(image, origin, locations):
        coords = locations[::-1] - origin[:, None, None]
        if (coords < 0).any() or (
            coords > np.array(image.shape)[:, None, None] - 1
        ).any():
            raise ValueError("Patch crosses cached box boundary")
        return ndimage.map_coordinates(image, coords, order=1)

    patches = np.stack(
        [
            sample(a, old_start, xyz),
            sample(b, new_start, xyz),
            sample(b, new_start, xyz + shift[:, None, None]),
            sample(b, new_start, affine),
        ]
    )
    # One black/white point for all versions in a row.
    lo, hi = np.percentile(patches, [1, 99])
    pixels = np.clip(255 * (patches - lo) / max(1, hi - lo), 0, 255).astype(np.uint8)
    out = [Image.fromarray(row).convert("RGB") for row in pixels]
    out.append(Image.fromarray(np.stack([pixels[0], pixels[3], pixels[3]], axis=-1)))
    return out


def render(sample):
    rep = json.loads((OUT / f"{sample}.json").read_text())
    old, new = (Volume(sample, i) for i in PAIRS[sample])
    points = [p for p in rep["points"] if p["split"] == "test"]
    canvas = Image.new("RGB", (1136, 1480), "#f4f5f4")
    pen = ImageDraw.Draw(canvas)
    ink = "#172b37"
    accent = "#09685e"

    def label(x, y, text, size=15, color=ink):
        pen.text((x, y), text, font=ImageFont.load_default(size), fill=color)

    label(24, 18, f"{sample}    /    {len(points)} held-out locations", 28)
    label(
        24,
        60,
        "48 x 48 source voxels per tile. Same intensity window across each group. Error is the 3-D distance to the local CT match.",
        16,
    )
    label(
        24,
        84,
        "Overlay shows source in red and affine in cyan. Gray indicates agreement. No test-location adjustment was applied.",
        16,
    )
    for col in range(2):
        for k, title in enumerate(
            ["Source", "Unchanged", "Translation", "Affine", "Overlay"]
        ):
            label(24 + col * 558 + 106 * k, 121, title, 16, accent)
    for i, p in enumerate(points):
        x = 24 + (i // 10) * 558
        y = 150 + (i % 10) * 129
        center = ", ".join(f"{v:.1f}" for v in p["old_xyz"])
        label(x, y, f"{i + 1:02}    XYZ  ({center})", 14)
        label(x + 365, y, f"Error   {p['residual_voxels']:.2f} voxels", 14, accent)
        for k, tile in enumerate(comparison(rep, old, new, p)):
            canvas.paste(
                tile.resize((100, 100), Image.Resampling.BILINEAR),
                (x + 106 * k, y + 20),
            )
    label(
        24,
        1450,
        "Vesuvius Challenge CT Scans of Herculaneum Papyri   /   CC BY-NC 4.0   /   Axial samples from original and December 2026 reconstructions",
        14,
    )
    canvas.save(OUT / f"holdout-{sample}.png")


if __name__ == "__main__":
    for sample in PAIRS:
        render(sample)
