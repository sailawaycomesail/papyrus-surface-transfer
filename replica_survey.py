"""Pick smaller PHerc0814 windows with entirely separate native CT chunk positions."""

from __future__ import annotations

import argparse

import numpy as np

from cross_surface import METHODS
from ink import separate
from ink_split import lock_or_compare, read, xyz_chunks
from pooled_grid import cells
from replica_plan import EXTENT, ROOT, mapped, previous, prior

# The original 128-aligned design could not supply a separate site on this small trace.
# Keep a common side in each trial. Use only geometry and prior access records.
SIDES = (64, 48, 32, 24)
STEP = 16
MIN_SITES = 16


def support_tables(prev):
    all_grids = [mapped(prev, m) for m in METHODS]
    good = np.logical_and.reduce([cells(q) for q in all_grids])
    lo = np.minimum.reduce(all_grids)
    hi = np.maximum.reduce(all_grids)
    return good, lo, hi


def candidates(i, j, side):
    # Partition by the midpoint of the patch in the full UV canvas.
    origins = [np.arange(0, n - side + 1, STEP) for n in EXTENT]
    loc = np.array([i, j])
    centers = (loc + 0.5) * np.asarray(EXTENT) / 8
    rc = [
        a[(a + side // 2) * 8 // n == k]
        for a, n, k in zip(origins, EXTENT, loc, strict=True)
    ]
    coords = [(int(r), int(c)) for r in rc[0] for c in rc[1]]
    return sorted(
        coords,
        key=lambda x: (int(np.sum((np.asarray(x) + side / 2 - centers) ** 2 * 256)), x),
    )


def envelope(tables, origin, side):
    good, lo, hi = tables
    start = np.array(origin) // 5
    last = (np.array(origin) + side - 1) // 5
    if (last >= good.shape).any() or not good[
        start[0] : last[0] + 1, start[1] : last[1] + 1
    ].all():
        return None
    index = np.s_[start[0] : last[0] + 2, start[1] : last[1] + 2]
    # Valid bilinear interpolation is convex. All 21 depth planes fall within
    # 11 voxels of the grid. Keep a small centered XY check inside that bound.
    lower = np.floor(lo[index].min((0, 1)) - 11).astype(int)
    upper = np.ceil(hi[index].max((0, 1)) + 11).astype(int)
    mid = (np.array(origin) + side // 2) // 5
    ij = np.s_[mid[0] : mid[0] + 2, mid[1] : mid[1] + 2]
    padding = np.array([side // 2, side // 2, 0])
    lower = np.minimum(lower, np.floor(lo[ij].min((0, 1)) - padding).astype(int))
    upper = np.maximum(upper, np.ceil(hi[ij].max((0, 1)) + padding).astype(int))
    return {"origin_rc": list(origin), "lo": lower.tolist(), "hi": upper.tolist()}


def disjoint(layer, row):
    a, b = (np.array(row[k][::-1]) // 64 for k in ("lo", "hi"))
    if np.any(a < 0) or np.any(b >= layer.shape):
        return False
    return not layer[a[0] : b[0] + 1, a[1] : b[1] + 1, a[2] : b[2] + 1].any()


def trial(tables, prior_mask, roster, side):
    veto = prior_mask.copy()
    taken = roster.copy()
    for r in roster:
        veto[tuple(np.array(r["footprint_zyx"]).T)] = True
    counts = {"incomplete": 0, "blocked": 0}
    rows = []
    for i, j in np.ndindex(8, 8):
        for origin in candidates(i, j, side):
            r = envelope(tables, origin, side)
            if not r:
                counts["incomplete"] += 1
                continue
            if not disjoint(veto, r) or not all(
                separate(r, prior_box) for prior_box in taken
            ):
                counts["blocked"] += 1
                continue
            r["stratum"] = [i, j]
            r["footprint_zyx"] = sorted(map(list, xyz_chunks(r["lo"], r["hi"])))
            veto[tuple(np.array(r["footprint_zyx"]).T)] = True
            rows.append(r)
            taken.append(r)
            break
    return {"side": side, "sites": rows, "rejections_until_first_acceptance": counts}


def build(prev):
    _, _, mask = prior()
    plan = read(ROOT / "plan.json")
    if plan["survey"]:
        raise ValueError("Expected no available aligned sites")
    tables = support_tables(prev)
    trials = []
    for side in SIDES:
        selection = trial(tables, mask, plan["validation"], side)
        n = len(selection["sites"])
        print("Side", side, "sites", n, flush=True)
        trials.append({"side": side, "count": n})
        if n >= MIN_SITES:
            break
    return {"trials": trials, **selection}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    result = build(previous())
    lock_or_compare(ROOT / "survey.json", result)
