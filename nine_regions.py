"""Exploratory connected-area and patch-edge checks after the frozen study."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import find_objects, label

from nine_eval import arrays
from nine_metrics import _row
from nine_plan import tiles
from nine_render import NAMES, ORDER, ROOT, digest, require
from nine_study import read


def areas(mask, origins):
    coords = np.asarray(origins)
    low = coords.min(axis=0)
    raster = np.zeros(coords.max(axis=0) + 128 - low, bool)
    for (r, c), a in zip(coords - low, mask, strict=True):
        raster[r : r + 128, c : c + 128] = a
    ids, n = label(raster)
    require(n == 3, "Unexpected number of connected validation areas")
    limits = []
    for box in find_objects(ids):
        limits.append(
            [
                [int(s.start + off), int(s.stop + off)]
                for s, off in zip(box, low, strict=True)
            ]
        )
    return tiles(ids, coords - low), limits


def load_overlap(shape, valid):
    info = read(ROOT / "overlap.json")
    with np.load(ROOT / "overlap.npz", allow_pickle=False) as data:
        a, q = data["scores"], data["count"]
    require(
        info["order"] == list(ORDER)
        and a.shape == (shape[0], 9, 128, 128)
        and a.dtype == "<f4"
        and digest(a) == info["scores"],
        "Overlap score identity",
    )
    require(
        q.shape == shape
        and q.dtype == np.uint8
        and digest(q) == info["count"]
        and q.min() >= 1
        and q.max() <= 4,
        "Overlap coverage",
    )
    require(
        np.isfinite(a).all() and 0 <= a.min() <= a.max() <= 1,
        "Bad overlap probabilities",
    )
    for i, k in enumerate(NAMES):
        require(not a[:, i][~valid[k]].any(), "Overlap outside validity")
    return {k: a[:, i] for i, k in enumerate(ORDER)}, q


def compare(y, mask, valid, scores, context):
    common = mask & np.logical_and.reduce(list(valid.values()))

    def table(keep, keys):
        return {
            "fixed": _row({k: scores[k] for k in keys}, y, keep),
            "overlap": _row({k: context[k] for k in keys}, y, keep),
        }

    return {
        "common": table(common, ORDER),
        "guard_accepted": table(mask & valid["guard"], ["guard", "raw"]),
        "restored": table(mask & valid["guard"] & ~valid["native"], ["guard", "raw"]),
    }


def run(directory):
    raw, scores, valid, y, mask, origins = arrays(directory, False)
    scores["raw"] = raw
    require(np.isfinite(raw).all(), "Missing raw scores")
    context, counts = load_overlap(mask.shape, valid)
    ids, limits = areas(mask, origins)
    i, j = np.indices((128, 128))
    edge = np.minimum.reduce([i, j, 127 - i, 127 - j]) < 8

    def test(points):
        return compare(y, mask & points, valid, scores, context)

    report = {
        "scope": "Exploratory. Three connected components of validation before geometric censoring. No changes to the primary analysis.",
        "order": list(ORDER),
        "bounds_rc": limits,
        "all": test(mask),
        "areas": [test(ids == k) for k in (1, 2, 3)],
        "leave_one_area_out": [test(ids != k) for k in (1, 2, 3)],
        "edge8": test(edge),
        "inside": test(~edge),
        "n_contexts_validation": {
            str(k): int((mask & (counts == k)).sum()) for k in range(1, 5)
        },
    }
    primary = read(ROOT / "metrics.json")["common"]["pooled"]
    fixed = report["all"]["common"]["fixed"]
    require(
        all(fixed["methods"][k] == primary["methods"][k] for k in NAMES),
        "Primary mismatch",
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    args = p.parse_args()
    result = run(args.cache)
    require(result == read(ROOT / "regions.json"), "Area report differs")
    print("Verified all connected regions, deletions, edge and interior scores")
