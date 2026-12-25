"""Freeze PHerc0814 windows using only survey history, mesh geometry and mask support."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from baselines import evaluate
from cross_surface import DEPTH, METHODS, move
from cross_survey import PLATES, RADIUS
from ct import CACHE
from ink import digest, separate
from ink_split import actual_chunks, lock_or_compare, read
from mesh import load_grid, project, read_registration, save_grid, valid_mask
from pooled_grid import lattice, patch, points
from refine import fit
from replica_geometry import EXTENT, ROOT, SAMPLE, SHAPE, T2, original

REG = read_registration(SAMPLE)
AXIAL = evaluate(REG)[0]
SMOOTH = fit(REG)
GRID_NAME = "PHerc0814-46527-20261223201937.tifxyz"


def axial(a):
    v = a.copy()
    v[..., :2] += AXIAL["xy_shift"]
    v[..., 2] = a[..., 2] * AXIAL["z_scale"] + AXIAL["z_shift"]
    return v


def previous():
    fine, warp = original()
    prev = move(fine, warp, REG["source_shape_zyx"])
    ref, _ = load_grid(CACHE / T2)
    if not np.array_equal(prev, ref):
        raise ValueError("Revision 2 disagrees with published t2 XYZ")
    return prev


def mapped(q, m):
    if m == "previous":
        return q
    fn = {
        "unchanged": lambda a: a,
        "axial": axial,
        "affine": lambda a: project(a, REG["matrix"]),
        "smooth": SMOOTH,
    }[m]
    return move(q, fn, REG["target_shape_zyx"]).astype(float)


def export(prev, folder):
    out = mapped(prev, "smooth").astype(np.float32)
    valid = valid_mask(out)
    good = out[valid]
    if not np.array_equal(valid, valid_mask(prev)):
        raise ValueError("Unexpected loss of supported geometry")
    record = {
        "shape_rc": list(SHAPE),
        "canvas_rc": list(EXTENT),
        "scale": [0.2, 0.2],
        "previous_xyz": digest(prev),
        "december_xyz": digest(out),
        "valid": len(good),
        "missing": int((~valid).sum()),
        "bbox": [good.min(0).tolist(), good.max(0).tolist()],
    }
    if folder.exists() or folder.suffix != ".tifxyz":
        raise ValueError("Choose a new .tifxyz directory")
    save_grid(
        folder,
        out,
        {"format": "tifxyz", "type": "seg", "scale": record["scale"]},
        record,
    )
    lock_or_compare(ROOT / "grid.json", record)
    print("Valid and missing vertices", record["valid"], record["missing"])


def windows(prev, p, survey, *, endpoints=False):
    q, off = patch(prev, p, (128, 128))
    views = {}
    for m in METHODS:
        control = mapped(q, m)
        xyz, norm, ok = lattice(control, off)
        views[m] = (control, xyz, norm, ok)
    mask = np.logical_and.reduce([v[3] for v in views.values()])
    if not mask.any() or (survey and not mask.all()):
        raise ValueError("Unsupported survey window or empty tile")
    for m, (control, center, unit, _) in views.items():
        xyz = points(center, unit, mask, DEPTH[[0, -1]] if endpoints else DEPTH)
        xy = None
        if survey and m in PLATES:
            y, x = np.mgrid[-RADIUS : RADIUS + 1, -RADIUS : RADIUS + 1]
            xy = center[64, 64] + np.stack([x, y, np.zeros_like(x)], axis=-1)
        yield m, xyz, mask, xy, control


def footprint(prev, p, survey=False):
    used = set()
    lo = []
    hi = []
    for m, xyz, mask, xy, _ in windows(prev, p, survey, endpoints=True):
        shape = np.asarray(
            REG["source_shape_zyx" if m == "previous" else "target_shape_zyx"]
        )[::-1]
        for a in [xyz, xy] if xy is not None else [xyz]:
            if (a < 0).any() or (np.ceil(a) >= shape).any():
                raise ValueError("Outside CT")
            used.update(actual_chunks(a))
            lo.append(a.reshape(-1, 3).min(0))
            hi.append(a.reshape(-1, 3).max(0))
    return {
        "origin_rc": p,
        "lo": np.floor(np.min(lo, axis=0)).astype(int).tolist(),
        "hi": np.ceil(np.max(hi, axis=0)).astype(int).tolist(),
        "supported": int(mask.sum()),
        "support_hash": digest(mask),
        "footprint_zyx": sorted(map(list, used)),
    }


def candidates(i, j):
    shape = np.array(EXTENT) // 128
    a = np.array([i, j]) * shape // 8
    b = (np.array([i, j]) + 1) * shape // 8
    cells = [
        (r, c) for r in range(int(a[0]), int(b[0])) for c in range(int(a[1]), int(b[1]))
    ]

    def key(rc):
        return int(np.sum((np.asarray(rc) * 2 - a - b + 1) ** 2)), rc

    return [[r * 128, c * 128] for r, c in sorted(cells, key=key)]


def prior():
    with np.load(ROOT / "history.npz", allow_pickle=False) as h:
        a, b, blocked = h["confirmed"], h["possible_sparse"], h["blocked"]
    if (
        blocked.shape != (313, 91, 91)
        or not np.array_equal(blocked, a | b)
        or digest(blocked)
        != "b244b57b315ca027635bc57f5c8ba5ed411af559f1fc019fa18e4d2c1a73feb9"
    ):
        raise ValueError("Wrong PHerc0814 history")
    return a, b, blocked


def plan(prev):
    confirm, uncertain, blocked = prior()
    validation = []
    roster = read(ROOT / "origins.json")
    if len(roster) != 17 or roster != sorted(
        [list(x) for x in set(map(tuple, roster))]
    ):
        raise ValueError("Unexpected validation list")
    allval = set()
    for p in roster:
        r = footprint(prev, p)
        idx = tuple(np.asarray(r["footprint_zyx"]).T)
        r["confirmed_history"] = int(confirm[idx].sum())
        r["possible_history"] = int(uncertain[idx].sum())
        r["fresh"] = not bool(blocked[idx].any())
        validation.append(r)
        allval.update(map(tuple, r["footprint_zyx"]))
    veto = blocked.copy()
    veto[tuple(np.array(sorted(allval)).T)] = True
    seen = validation.copy()
    selected = []
    empty = []
    excluded = {"incomplete": 0, "overlap": 0}
    for i, j in np.ndindex(8, 8):
        for p in candidates(i, j):
            q, off = patch(prev, p, (128, 128))
            if not lattice(q, off)[2].all():
                excluded["incomplete"] += 1
                continue
            r = footprint(prev, p, True)
            idx = tuple(np.asarray(r["footprint_zyx"]).T)
            if veto[idx].any() or any(not separate(r, o) for o in seen):
                excluded["overlap"] += 1
                continue
            r["stratum"] = [i, j]
            selected.append(r)
            seen.append(r)
            veto[idx] = True
            break
        else:
            empty.append([i, j])
    return {
        "validation": validation,
        "survey": selected,
        "empty": empty,
        "exclusions": excluded,
        "validation_positions": len(allval),
        "survey_positions": sum(len(x["footprint_zyx"]) for x in selected),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    prev = previous()
    if args.export:
        export(prev, args.export)
    result = plan(prev)
    lock_or_compare(ROOT / "plan.json", result)
    print(
        "Survey",
        len(result["survey"]),
        "sites",
        result["survey_positions"],
        "positions",
        result["exclusions"],
    )
    print(
        "Validation",
        len(result["validation"]),
        "tiles",
        result["validation_positions"],
        "positions",
        sum(x["fresh"] for x in result["validation"]),
        "without pre-run overlap",
    )


if __name__ == "__main__":
    main()
