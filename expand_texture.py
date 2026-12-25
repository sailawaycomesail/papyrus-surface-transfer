"""Compare predicted CT resampling on four planes just outside each test template."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256

import numpy as np
from ct import Volume
from expand_measure import OUTPUT, SOURCES, extra_catalog, public_reference
from expand_models import apply_transform, inverse, project, save
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates


def ncc(a, b):
    x, y = a.ravel().astype(float), b.ravel().astype(float)
    x -= x.mean()
    y -= y.mean()
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    return float((x @ y) / scale) if scale > 1.0e-8 else None


def compare(old, new, point, reference, affine, selected):
    # Central indices 12…51 supplied the templates. The auxiliary planes use 8, 10,
    # 53 and 55. The Gaussian preprocessing in matching does reach nearby voxels.
    base = np.rint(np.asarray(point["old_xyz"])[::-1] - 31.5).astype(int)
    offset = base - np.array([64, 0, 0])
    a = old.chunk(tuple(base // 64))
    b = new.box(offset, (192, 64, 64))
    if (
        sha256(a).hexdigest() != point["old_block_sha256"]
        or sha256(b).hexdigest() != point["new_window_sha256"]
    ):
        raise ValueError("CT input changed")
    grid = np.stack(
        np.meshgrid([8, 10, 53, 55], np.arange(8, 56), np.arange(8, 56), indexing="ij"),
        axis=-1,
    )
    xyz = (grid + base)[..., ::-1].astype(float)

    def lookup(coords):
        position = coords[..., ::-1] - offset
        if (position < 0).any() or (position > np.asarray(b.shape) - 1).any():
            return None
        return map_coordinates(
            b, np.moveaxis(position, -1, 0), order=1, output=np.float32
        )

    source = a[[8, 10, 53, 55], 8:56, 8:56].astype(np.float32)
    views = {
        "source": source,
        "identity": lookup(xyz),
        "published": lookup(project(xyz, reference)),
        "affine": lookup(apply_transform(affine, xyz)),
        "selected": lookup(apply_transform(selected, xyz)),
    }
    scores = {
        name: (ncc(source, row) if row is not None else None)
        for name, row in views.items()
        if name != "source"
    }
    return scores, views


def summary(rows):
    comparable = [r["ncc"] for r in rows if None not in r["ncc"].values()]
    if not comparable:
        raise ValueError("No comparable texture windows")
    return {
        "attempted": len(rows),
        "comparable": len(comparable),
        "median_ncc": {
            key: float(np.median([d[key] for d in comparable])) for key in comparable[0]
        },
        "selected_higher_than_published": sum(
            d["selected"] > d["published"] for d in comparable
        ),
    }


def run(sample):
    report = json.loads((OUTPUT / f"{sample}.json").read_text())
    with extra_catalog():
        old, new = [Volume(sample, report[field]) for field in ("old_id", "new_id")]
    ref = inverse(public_reference(sample)["transformation_matrix"])
    affine, chosen = [
        json.loads((OUTPUT / "transforms" / f"{sample}-{kind}.json").read_text())
        for kind in ("affine", "selected")
    ]
    rows = []
    views = None
    for i, p in enumerate(report["points"]):
        if p["split"] != "test":
            continue
        scores, images = compare(old, new, p, ref, affine, chosen)
        row = {
            "index_in_report": i,
            "old_xyz": p["old_xyz"],
            "reliable_match": p["reliable"],
            "ncc": scores,
        }
        rows.append(row)
        if len(rows) == 1:
            views = images
    record = {
        "sample": sample,
        "selected_model": report["selected_model"],
        "summary": summary(rows),
        "sites": rows,
    }
    save(OUTPUT / "texture" / f"{sample}.json", record)
    print(sample, record["summary"], flush=True)
    return record, views


def figure(items):
    """Each row is the first test location, always displayed regardless of score."""
    step = 166
    canvas = Image.new("RGB", (1180, 196 + step * len(items) + 85), "#f5f4ef")
    draw = ImageDraw.Draw(canvas)
    ink = "#193334"
    green = "#0b6b5a"

    def label(x, y, text, size=16, color=ink):
        draw.text((x, y), text, font=ImageFont.load_default(size), fill=color)

    label(30, 22, "CT texture on ten December reconstructions", 34)
    label(
        30,
        75,
        "First test location on each scan. The displayed slice is 21.5 voxels above the center, beyond the 40-voxel matching template.",
        17,
    )
    label(
        30,
        103,
        "Each row uses a common intensity window. The numbers at right are median four-plane correlations across all comparable sites.",
        17,
    )
    heads = ["Source", "Same XYZ", "Published", "Affine", "Selected"]
    for col, text in enumerate(heads):
        label(199 + col * 146, 151, text, 17)
    label(30, 151, "Scan and fit", 17)
    label(937, 151, "Published to selected", 17)
    for i, (record, views) in enumerate(items):
        y = 189 + i * step
        draw.line((30, y - 8, 1150, y - 8), fill="#c8cfca")
        label(30, y + 8, record["sample"], 22)
        label(30, y + 44, record["selected_model"].capitalize(), 18, green)
        label(30, y + 90, "Source Z center", 14)
        label(30, y + 111, f"{record['sites'][0]['old_xyz'][2]:,.1f}", 17)
        frames = [None if a is None else a[2] for a in views.values()]
        lo, hi = np.percentile(np.stack([a for a in frames if a is not None]), [1, 99])
        for col, arr in enumerate(frames):
            x = 199 + 146 * col
            if arr is None:
                label(x, y + 65, "Out of window", 14)
            else:
                values = np.clip(255 * (arr - lo) / max(1, hi - lo), 0, 255).astype(
                    np.uint8
                )
                tile = Image.fromarray(values).resize(
                    (134, 134), Image.Resampling.BILINEAR
                )
                canvas.paste(tile, (x, y))
        n = record["summary"]
        m = n["median_ncc"]
        label(937, y + 25, f"{m['published']:.3f}  to  {m['selected']:.3f}", 23, green)
        label(937, y + 68, f"{n['comparable']} of {n['attempted']} comparable", 17)
        label(937, y + 100, f"Same XYZ   {m['identity']:.3f}", 16)
    label(
        30,
        190 + len(items) * step,
        "Vesuvius Challenge CT Scans of Herculaneum Papyri   /   CC BY-NC 4.0   /   Published baseline from campbelltron1, ScrollPrize/villa #3139",
        15,
    )
    label(
        30,
        216 + len(items) * step,
        "Tiles span 48 source voxels per side. Smooth fits include the affine component. See EXPANSION.md for the comparison protocol.",
        15,
    )
    canvas.save(OUTPUT / "comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", nargs="*")
    args = parser.parse_args()
    rows = [run(sample) for sample in args.samples or SOURCES]
    if not args.samples:
        figure(rows)
