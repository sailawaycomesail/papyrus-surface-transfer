"""Check the fixed PHerc0139 evaluation patches and rebuild the training roster.

Evaluation uses archived geometry and supervision for selection. Neither ink class
values nor decoded CT enter these checks. All bounding boxes have inclusive ends.
"""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from ink import (
    CACHE,
    HERE,
    MANIFEST,
    SAMPLE,
    SIZE,
    bounds,
    controls,
    evaluate,
    fit,
    load_grid,
    local,
    map_controls,
    read_labels,
    read_registration,
    sampling_points,
    separate,
)
from label_bundle import supported

OUT = HERE / "results" / "ink_transfer"
ORIG = HERE / "results" / "ink"
PROSPECTIVE = HERE / "results" / "prospective"
SEGMENTS = tuple(MANIFEST["segments"])
METHODS = ("native", "identity", "axial", "affine", "smooth")
REG = read_registration(SAMPLE)
AXIAL = evaluate(REG)[0]
SMOOTH = fit(REG)


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def lock_or_compare(path, data):
    raw = (
        json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()
    if not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    elif path.read_bytes() != raw:
        raise ValueError(f"Mismatch with archived {path.name}")


def boxes(lo, hi, size=64):
    return set(
        itertools.product(
            *(
                range(int(a) // size, int(b) // size + 1)
                for a, b in zip(lo, hi, strict=True)
            )
        )
    )


def xyz_chunks(lo, hi):
    return boxes(lo[::-1], hi[::-1])


def slices(origin):
    r, c = origin
    return np.s_[r : r + SIZE, c : c + SIZE]


def historic(s, *, classes=False):
    meta = MANIFEST["segments"][s]
    labels = ["supervision"] + (["inklabels"] if classes else [])
    for key, digest in meta["sha256"].items():
        if key.startswith(meta["grid_path"]) or any(
            "/" + x + ".zarr/" in key for x in labels
        ):
            local(key, digest)
    grid, info = load_grid(CACHE / meta["grid_path"])
    maps = [
        read_labels(CACHE / meta["label_path"] / (name + ".zarr")) for name in labels
    ]
    if not np.allclose(info["scale"], [0.05, 0.05]) or any(
        a.shape != tuple(20 * np.array(grid.shape[:2])) for a in maps
    ):
        raise ValueError("Different annotation canvas")
    if int(maps[0].sum()) != meta["supervised_px"]:
        raise ValueError("Wrong supervision")
    return grid, *maps


def geometry(grid, origin):
    rc = np.asarray(origin)
    if (
        rc.shape != (2,)
        or rc.dtype.kind not in "iu"
        or np.any(rc < 0)
        or np.any(rc % 16)
    ):
        raise ValueError("Invalid UV origin")
    a = rc // 20
    b = (rc + SIZE - 1) // 20 + 2
    q = grid[a[0] : b[0], a[1] : b[1]].astype(float)
    if q.shape[:2] != tuple(b - a):
        raise ValueError("Canvas edge")
    mapped = map_controls(q, REG, AXIAL, SMOOTH)
    for k, g in mapped.items():
        shape = REG["source_shape_zyx" if k == "identity" else "target_shape_zyx"]
        if not supported(g, shape).all():
            raise ValueError("Bad control cell")
    return mapped, rc - a * 20


def prior():
    old = set(map(tuple, read(PROSPECTIVE / "prior-chunks.json")[SAMPLE]))
    for x in read(PROSPECTIVE / (SAMPLE + "-plan.json"))["sites"]:
        z, y, x = x["block_zyx"]
        old.update((z + d, y, x) for d in (-1, 0, 1))
    for t in MANIFEST["tiles"]:
        old.update(xyz_chunks(t["lo"], t["hi"]))
    if any(
        read(f)["sample"] == SAMPLE
        for f in (HERE / "results" / "render").glob("*/manifest.json")
    ):
        raise ValueError("Reconcile new PHerc0139 render inputs")
    return old


def actual_chunks(xyz):
    points = xyz.reshape(-1, 3)
    return xyz_chunks(np.floor(points.min(0)), np.ceil(points.max(0)))


def verify(rows):
    used = prior()
    native = {(t["segment"], *t["tile"]) for t in MANIFEST["tiles"]}
    seen = []
    for s in SEGMENTS:
        grid, sup = historic(s)
        sites = [r for r in rows if r["segment"] == s]
        if not sites:
            raise ValueError("Missing segment")
        for row in sites:
            o = row["origin_rc"]
            mapped, offset = geometry(grid, o)
            lo, hi = bounds(mapped)
            count = int(sup[slices(o)].sum())
            if not (
                count == row["n_supervised"] >= 8192
                and lo.tolist() == row["lo"]
                and hi.tolist() == row["hi"]
            ):
                raise ValueError("Test geometry mismatch")
            if not all(separate(row, x) for x in [*seen, *MANIFEST["tiles"]]):
                raise ValueError("Overlapping boxes")
            footprint = {
                k: actual_chunks(sampling_points(g, offset)) for k, g in mapped.items()
            }
            union = set.union(*footprint.values())
            if union & used or sorted(map(list, union)) != row["all_ct_chunks_zyx"]:
                raise ValueError("Test CT footprint mismatch or reuse")
            if (
                sorted(map(list, footprint["identity"]))
                != row["identity_ct_chunks_zyx"]
                or {k: len(v) for k, v in footprint.items()}
                != row["method_chunk_counts"]
            ):
                raise ValueError("Incorrect method footprint")
            uv = {(s, *idx) for idx in boxes(o, np.array(o) + 127, 128)}
            if (
                uv & native
                or sorted([list(x[1:]) for x in uv]) != row["legacy_surface_tile_rc"]
            ):
                raise ValueError("Native chunk reuse")
            used.update(union)
            native.update(uv)
            seen.append(row)
    if seen != rows:
        raise ValueError("Unexpected segment or order")


def training(rows):
    """Separate the entire training pool from all test boxes, even across folds."""
    test_ct = {tuple(c) for r in rows for c in r["all_ct_chunks_zyx"]}
    test_uv = {(r["segment"], *t) for r in rows for t in r["legacy_surface_tile_rc"]}
    result = []
    for s in SEGMENTS:
        grid, sup = historic(s)
        h, w = np.array(sup.shape) // SIZE
        sums = sup[: h * SIZE, : w * SIZE].reshape(h, SIZE, w, SIZE).sum(axis=(1, 3))
        for ij in np.argwhere(sums >= 2048):
            if (s, *ij) in test_uv:
                continue
            try:
                q, _ = controls(grid, ij)
            except ValueError:
                continue
            lo, hi = bounds(map_controls(q, REG, AXIAL, SMOOTH))
            row = dict(
                segment=s,
                tile=ij.tolist(),
                lo=lo.tolist(),
                hi=hi.tolist(),
                n_supervised=int(sums[tuple(ij)]),
            )
            if not xyz_chunks(lo, hi) & test_ct and all(separate(row, x) for x in rows):
                result.append(row)
    if {r["segment"] for r in result} != set(SEGMENTS):
        raise ValueError("Training split missing a segment")
    return result


def freeze():
    d = read(OUT / "freeze.json")
    for f, h in d["files"].items():
        if sha(HERE / f) != h:
            raise ValueError("Changed frozen input " + f)
    return d


if __name__ == "__main__":
    check = read(OUT / "test.json")
    verify(check)
    fit_rows = training(check)
    lock_or_compare(OUT / "train.json", fit_rows)
    for group, sites in [("train", fit_rows), ("evaluation", check)]:
        print(
            group,
            len(sites),
            sum(r["n_supervised"] for r in sites),
            "supervised pixels",
            [sum(r["segment"] == s for r in sites) for s in SEGMENTS],
        )
