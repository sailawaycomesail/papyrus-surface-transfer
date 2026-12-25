"""Freeze all PHerc0009B validation locations and geometry before inference."""

import argparse
import json
from pathlib import Path

import numpy as np

from nine_labels import masks
from nine_render import (
    DEC,
    DEPTH,
    FINE,
    OLD,
    ORDER,
    ROOT,
    SHAPES,
    SIDE,
    boxes,
    chunks,
    digest,
    geometry,
    grids,
    interpolate,
    require,
)
from ray_fields import metric


def tiles(canvas, origins):
    return np.stack([canvas[r : r + SIDE, c : c + SIDE] for r, c in origins])


def roster(validation, supervision):
    require(
        validation.dtype == supervision.dtype == bool
        and validation.shape == supervision.shape
        and not (validation & ~supervision).any(),
        "Invalid support",
    )
    h, w = validation.shape
    out = [
        [r, c]
        for r in range(0, h, SIDE)
        for c in range(0, w, SIDE)
        if validation[r : r + SIDE, c : c + SIDE].any()
    ]
    require(
        all(r + SIDE <= h and c + SIDE <= w for r, c in out),
        "Partial field contains validation",
    )
    require(tiles(validation, out).sum() == validation.sum(), "Validation loss")
    return out


def build(directory, fetch):
    v, s = masks(directory, fetch)
    origins = roster(v, s)
    require(len(origins) == 78 and v.sum() == 786840, "Changed support")
    g = grids(fetch)
    fields = []
    footprints = {OLD: set(), DEC: set()}
    pilot = json.loads((ROOT / "pilot.json").read_bytes())["fields"]
    for origin, mask in zip(origins, tiles(v, origins), strict=True):
        r, c = origin
        x = interpolate(g["fine"], origin)
        margin = float(np.minimum(x, SHAPES[FINE][::-1] - 1 - x).min())
        require(margin > 54, "Fine position too close to volume boundary")
        views = geometry(g, origin)
        regions = boxes(views)
        for key, box in regions.items():
            footprints[key].update(chunks(box))
        stats = {
            name: metric(*views[name], views["native"][1], DEPTH)
            for name in ("native", "wide", "smooth", "guard")
        }
        valids = {k: a[-1] for k, a in views.items()}
        valids["reference"] = np.ones_like(mask)
        fields.append(
            {
                "origin": origin,
                "file": f"fields/r{r}-c{c}.npz",
                "boxes": regions,
                "fine_margin": round(margin, 6),
                "valid": digest(np.stack([valids[k] for k in ORDER])),
                "validation": int(mask.sum()),
                "mask": digest(mask),
                "validation_omitted": {
                    k: int((mask & ~valids[k]).sum()) for k in ORDER
                },
                "validation_restored": int(
                    (mask & ~valids["native"] & valids["guard"]).sum()
                ),
                "ray_check": stats,
            }
        )
    overlap = {
        k: sum(
            any(",".join(map(str, point)) in rec["inputs"][k] for rec in pilot)
            for point in keys
        )
        for k, keys in footprints.items()
    }
    require(not any(overlap.values()), "Overlap with orientation pilot")
    return {
        "validation": int(v.sum()),
        "order": list(ORDER),
        "fields": fields,
        "unique_chunks": {k: len(a) for k, a in footprints.items()},
        "pilot_overlap": overlap,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    result = build(a.cache, a.fetch)
    require(result == json.loads((ROOT / "plan.json").read_bytes()), "Changed plan")
    print(len(result["fields"]), "verified fields", result["unique_chunks"])
