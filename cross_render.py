"""Render the PHerc0139 w016 surface on either side of the reconstruction change."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile

from cross_surface import (
    GRID_NAME,
    LAYERS,
    METHODS,
    REG,
    ROOT,
    controls,
    move,
    original,
    positions,
    transform,
)
from ct import fetch
from ink import CACHE, MANIFEST, digest, local, render, separate
from ink_split import OUT, SEGMENTS, actual_chunks, lock_or_compare, prior, read
from mesh import load_grid, valid_mask

VIEWS = ("pooled", *METHODS)


def pooled(raw):
    """Use the catalogued XY pyramid and the center 84 of 109 slices."""
    a = np.frombuffer(raw, dtype="u1").reshape(109, 128, 128)
    return np.rint(
        a[13:97].reshape(21, 4, 128, 128).mean(axis=1, dtype=np.float32)
    ).astype("u1")


def history():
    chunks = prior()
    rows = read(OUT / "test.json")
    for r in rows:
        chunks.update(map(tuple, r["all_ct_chunks_zyx"]))
    boxes = read(OUT / "train.json") + rows + MANIFEST["tiles"]
    archived = read(OUT / "source-check.json")["chunk_hashes"]
    for s in SEGMENTS:
        record = MANIFEST["segments"][s]
        for key, h in record["sha256"].items():
            if key.startswith(record["grid_path"]):
                local(key, h)
        grid, _ = load_grid(CACHE / record["grid_path"])
        for key in archived:
            if not key.startswith(record["layers_path"]):
                continue
            r, c = np.asarray(key.split("/")[-2:], int) * 128
            # Include two extra control vertices on every side of the old render.
            q = grid[
                max(0, r // 20 - 2) : (r + 127) // 20 + 4,
                max(0, c // 20 - 2) : (c + 127) // 20 + 4,
            ]
            q = q[valid_mask(q)]
            if not len(q):
                raise ValueError("Unresolved earlier surface chunk")
            boxes.append({"lo": np.floor(q.min(0) - 16), "hi": np.ceil(q.max(0) + 16)})
    return chunks, boxes


def geometry():
    grid, warp = original()
    prev = move(grid, warp, REG["source_shape_zyx"])
    if digest(prev) != read(ROOT / "grid.json")["previous_xyz"]:
        raise ValueError("Historical grid changed")
    return prev


def prepare(prev, origin, method):
    # All four alternatives transform the same stored float32 control points.
    q, offset = controls(prev, origin)
    q = transform(q, method)
    if not valid_mask(q).all():
        raise ValueError("Incomplete transfer")
    return positions(q.astype(np.float64), offset)


def plan(prev):
    chunks, boxes = history()
    origins = read(ROOT / "origins.json")
    if len(origins) != 23 or sorted(set(map(tuple, origins))) != list(
        map(tuple, origins)
    ):
        raise ValueError("Unexpected validation sites")
    result = []
    union = set()
    for p in origins:
        if np.any(np.asarray(p) % 128):
            raise ValueError("Expected aligned UV origin")
        used = set()
        low = []
        high = []
        for m in METHODS:
            xyz = prepare(prev, p, m)
            used.update(actual_chunks(xyz))
            low.append(xyz.reshape(-1, 3).min(0))
            high.append(xyz.reshape(-1, 3).max(0))
        box = {
            "lo": np.floor(np.min(low, axis=0)).astype(int).tolist(),
            "hi": np.ceil(np.max(high, axis=0)).astype(int).tolist(),
        }
        row = dict(
            origin_rc=p,
            **box,
            footprint_zyx=sorted(map(list, used)),
            prior_chunks=sorted(map(list, used & chunks)),
            prior_boxes=sum(not separate(box, old) for old in boxes),
        )
        row["fresh"] = not row["prior_chunks"] and row["prior_boxes"] == 0
        result.append(row)
        union.update(used)
    print(
        f"Sites {len(result)}, separate from known prior work {sum(r['fresh'] for r in result)}, chunks {len(union)}, repeated {len(union & chunks)}",
        flush=True,
    )
    return result


def render_cases(prev, rows, workers, destination):
    def one(row):
        p = row["origin_rc"]
        path = LAYERS + "2/0/" + "/".join(str(i // 128) for i in p)
        layer = fetch(path)
        arrays = {"pooled": pooled(layer)}
        for method in METHODS:
            xyz = prepare(prev, p, method)
            if not actual_chunks(xyz) <= set(map(tuple, row["footprint_zyx"])):
                raise ValueError("Unexpected CT request")
            vol = REG["old_id" if method == "previous" else "new_id"]
            arrays[method] = render(vol, xyz)
        return arrays, (path, hashlib.sha256(layer).hexdigest())

    loaded = []
    pins = {}
    with ThreadPoolExecutor(workers) as pool:
        for i, (a, (k, v)) in enumerate(pool.map(one, rows)):
            print("Rendered", i + 1, rows[i]["origin_rc"], flush=True)
            loaded.append(a)
            pins[k] = v
    values = {m: np.stack([a[m] for a in loaded]) for m in VIEWS}
    values["origin_rc"] = np.asarray([row["origin_rc"] for row in rows], dtype=np.int32)
    manifest = {
        "layer_sha256": pins,
        "arrays": {m: digest(a) for m, a in values.items()},
    }
    lock_or_compare(ROOT / "stacks.json", manifest)
    with destination.open("xb") as fp:
        np.savez_compressed(fp, **values)


def read_grid(folder):
    grid, meta = load_grid(folder)
    if (
        meta.get("scale") != [0.2, 0.2]
        or digest(grid) != read(ROOT / "grid.json")["december_xyz"]
    ):
        raise ValueError("Expected the December w016 lattice in pooled UV space")
    return grid


def patch(folder, origin, size):
    q, offset = controls(read_grid(folder), origin, size)
    return render(REG["new_id"], positions(q, offset, size))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("plan")
    stacks = sub.add_parser("stacks")
    stacks.add_argument("output", type=Path)
    stacks.add_argument("--workers", type=int, choices=range(1, 6), default=3)
    single = sub.add_parser("patch")
    single.add_argument("row", type=int)
    single.add_argument("column", type=int)
    single.add_argument("output", type=Path)
    single.add_argument("--size", type=int, default=128)
    single.add_argument("--grid", type=Path, default=ROOT / GRID_NAME)
    args = parser.parse_args()
    if args.action != "plan" and args.output.exists():
        parser.error("Choose a new output path")
    if args.action == "patch":
        a = patch(args.grid, (args.row, args.column), args.size)
        with args.output.open("xb") as fp:
            tifffile.imwrite(fp, a, photometric="minisblack", metadata={"axes": "ZYX"})
        if not np.array_equal(a, tifffile.imread(args.output)):
            raise OSError("TIFF readback mismatch")
        print(a.shape, digest(a))
        return
    prev = geometry()
    rows = plan(prev)
    lock_or_compare(ROOT / "plan.json", rows)
    if args.action == "stacks":
        render_cases(prev, rows, args.workers, args.output)


if __name__ == "__main__":
    main()
