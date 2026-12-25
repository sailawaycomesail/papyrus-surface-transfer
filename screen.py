"""Write a separate TIFXYZ grid restricted to supported vertices. Runs entirely offline."""

import argparse
import json
import numpy as np
from PIL import Image
from mesh import RESULTS, PAIRS, load_grid, save_grid, valid_mask


def select(sample, segment, output, allow_extrapolation=False):
    data = json.loads((RESULTS / "support.json").read_text())
    rows = [
        g
        for s in data["samples"]
        if s["sample"] == sample
        for g in s["grids"]
        if g["segment"] == segment
    ]
    if len(rows) != 1:
        raise ValueError("Choose one segment listed in results/support.json")
    row = rows[0]
    grid, meta = load_grid(RESULTS / row["grid"])
    flags = np.asarray(Image.open(RESULTS / row["mask"]))
    if not np.array_equal(flags > 0, valid_mask(grid)):
        raise ValueError("Support map and grid disagree")
    required = 13 if allow_extrapolation else 15
    keep = (flags & required) == required
    expected = row["both_nonzero" if allow_extrapolation else "all_checks"]
    if not keep.any() or int(keep.sum()) != expected:
        raise ValueError("Empty output or inconsistent mask")
    if output.exists() or output.suffix != ".tifxyz":
        raise ValueError("Choose a new directory ending in .tifxyz")
    grid[~keep] = -1
    save_grid(
        output,
        grid,
        meta,
        {"bbox": [grid[keep].min(0).tolist(), grid[keep].max(0).tolist()]},
    )
    print(str(output), expected, "of", row["retained"], "vertices kept")


if __name__ == "__main__":
    from pathlib import Path

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sample", choices=list(PAIRS))
    ap.add_argument("segment")
    ap.add_argument("output", type=Path)
    ap.add_argument(
        "--allow-extrapolation",
        action="store_true",
        help="Keep vertices outside the training hull if both coarse bins are nonzero",
    )
    args = ap.parse_args()
    select(args.sample, args.segment, args.output, args.allow_extrapolation)
