# SPDX-License-Identifier: MIT
"""Assemble a w023 CT crop or independently verify its graded annotation subset."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from clearance_audit import cohort
from nine_labels import dimensions, parts
from w023_predict import (
    CROP,
    PARENT,
    ROOT,
    SHAPE,
    SIZE,
    TOP,
    check,
    pinned,
    plan,
    sha,
    source,
)
from w029_ct import get, pool

SEGMENT = "20240304161941-w023_20240304161941_flatboi"
BASE = f"PHerc1667/segments/{SEGMENT}/"
CT = BASE + "surface-volumes/2.399um-0.22m-78keV-volume-20251217075048.zarr/2/"
INK = BASE + "ink-labels/2.399um-volume-20251217075048/20260918/inklabels.zarr/"
GRADE = "e1f0ff7b6277af1ab06a22606988901951dc526eaff2ad6e6c0233cbc52e048a"
CENTRE = "a10237be6ddf663ef985470ae42dcc47f3c8800c64f63c4f3dcb5198604cfdfe"
REFERENCE = "b83f8e3e055e9194687fff8090fd73a534cb662498f02baa08d501668b57d187"
COHORT = (
    "9b71b9d2afa7e6e41d7a5f29f13d4d5d127bc5315126737969f93a71d3f65de4",
    "9c7a8b5605a6a8523c91e84094f53857310e2e009746c34fa483544699abeb0c",
    "7529a0d9a37b5115fb13e94b910137b8746209c74f45ef90cab79e161e93a5f3",
)


def historical():
    return json.loads(pinned(ROOT / "grade.json", GRADE))


def roster():
    """Return global origins, joint 128-square masks and flags from the geometry audit."""
    origins, masks, screen = cohort("w023")
    check(
        tuple(sha(x) for x in (origins, masks, screen)) == COHORT
        and origins.dtype == np.int32
        and origins.shape == (52, 2)
        and masks.dtype == bool
        and masks.shape == (52, 128, 128)
        and screen.dtype == bool
        and screen.shape == (52,)
        and screen.sum() == 18
        and masks[screen].sum() == 233005
        and masks.sum() == 589349,
        "Unexpected w023 cohort",
    )
    return origins, masks, screen


def tiles(a, origins):
    """A stack of crop views in census order, using absolute top-left origins."""
    check(a.shape == SIZE, "Expected the complete inner rectangle")
    return np.stack([a[r : r + 128, c : c + 128] for r, c in origins - TOP])


def rectangles():
    origins, masks, screen = roster()
    parent = np.zeros(SHAPE[1:], bool)
    cleared = np.zeros_like(parent)
    for (r, c), tile, flag in zip(origins - CROP, masks, screen, strict=True):
        parent[r : r + 128, c : c + 128] = tile
        if flag:
            cleared[r : r + 128, c : c + 128] = tile
    check(sha(parent) == source()["mask"], "Incomplete mask reconstruction")
    return parent[128:-128, 128:-128], cleared[128:-128, 128:-128]


def assemble(cache, fetch=False):
    """Read the 99 exact level-2 tiles. Requests never include mark arrays."""
    ledger = source()
    files = ledger["files"]
    check(len(files) == 100, "Expected 99 CT tiles and their descriptor")

    def read(key, length=None):
        return get(cache, key, files[key], length, fetch)[0]

    header = json.loads(read(CT + ".zarray"))
    check(
        header["shape"] == [109, *PARENT]
        and header["dtype"] == "|u1"
        and header["chunks"] == [109, 128, 128]
        and header["order"] == "C"
        and header["compressor"] is None,
        "Wrong scan, plane order or chunking",
    )
    coords = [(r, c) for r in range(0, SHAPE[1], 128) for c in range(0, SHAPE[2], 128)]

    def tile(pos):
        r, c = pos
        key = CT + f"0/{(r + CROP[0]) // 128}/{(c + CROP[1]) // 128}"
        return pool(read(key, 109 * 128**2))

    data = np.empty(SHAPE, np.uint8)
    with ThreadPoolExecutor(max_workers=2) as workers:
        for (r, c), x in zip(coords, workers.map(tile, coords), strict=True):
            data[:, r : r + 128, c : c + 128] = x
    plan(data)
    return data


def intersect_block(dst, block, at, top):
    """Copy the overlap of a YX block and a subregion in global coordinates."""
    r, c = at[0] - top[0], at[1] - top[1]
    y, x = max(0, r), max(0, c)
    b, d = min(dst.shape[0], r + block.shape[0]), min(dst.shape[1], c + block.shape[1])
    if b > y and d > x:
        dst[y:b, x:d] = block[y - r : b - r, x - c : d - c]


def marks(cache, fetch=False):
    """Return September marks only on the preselected validation/supervision mask."""
    ref = historical()
    check(ref["prefix"] == INK, "Wrong mark source")

    def read(key):
        return get(cache, INK + key, ref["inputs"][key], None, fetch)[0]

    attrs = json.loads(read("zarr.json"))["attributes"]
    rep = attrs["ink_republish"]
    scale = attrs["ome"]["multiscales"][0]["datasets"][2]["coordinateTransformations"]
    check(
        rep["atlas_sample"] == "PHerc1667"
        and rep["atlas_segment"] == SEGMENT
        and scale == [{"type": "scale", "scale": [9.596, 9.596]}],
        "Different annotation scale or segment",
    )
    header = read("2/zarr.json")
    check(
        dimensions(header)[0] == PARENT
        and json.loads(header)["dimension_names"] == ["y", "x"],
        "Wrong annotation order",
    )
    a = np.zeros(SIZE, np.uint8)
    for pos, block in parts(header, read("2/c/0/0")):
        intersect_block(a, block, pos, TOP)
    mask, _ = rectangles()
    a[~mask] = 0
    check_marks(a)
    return a


def check_marks(a):
    origins, masks, _ = roster()
    check(a.dtype == np.uint8 and a.shape == SIZE, "Expected a byte reference plane")
    values = tiles(a, origins)[masks]
    check(
        sha(values) == historical()["mark_sha256"]
        and np.all((values == 0) | (values == 255))
        and np.count_nonzero(values) == 122060
        and np.count_nonzero(a) == 122060,
        "Incorrect marks or values outside grading support",
    )


def make_reference(ct, a):
    plan(ct)
    check_marks(a)
    mask, cleared = rectangles()
    return {
        "origin": np.asarray(TOP, dtype="<i4"),
        "center": ct[10, 128:-128, 128:-128],
        "mask": mask,
        "clearance": cleared,
        "marks": a,
    }


def reference():
    """Portable ROI with absolute origin, central CT plane, both masks and marks."""
    with np.load(
        BytesIO(pinned(ROOT / "reference.npz", REFERENCE)), allow_pickle=False
    ) as z:
        a = dict(z)
    mask, cleared = rectangles()
    check(
        set(a) == {"origin", "center", "mask", "clearance", "marks"}
        and np.array_equal(a["origin"], TOP)
        and a["center"].shape == SIZE
        and a["center"].dtype == np.uint8
        and sha(a["center"]) == CENTRE
        and np.array_equal(a["mask"], mask)
        and np.array_equal(a["clearance"], cleared),
        "Incorrect reference crop",
    )
    check_marks(a["marks"])
    return a


def new_file(x):
    check(
        not x.exists() and not x.is_symlink() and x.parent.is_dir(),
        "Supply a new file in an existing directory",
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    for k in ("ct", "marks"):
        p = sub.add_parser(k)
        p.add_argument("--cache", type=Path, required=True)
        p.add_argument(
            "--fetch", action="store_true", help="Fetch missing pinned public inputs"
        )
        if k == "ct":
            p.add_argument(
                "--out", type=Path, required=True, help="New .npy for w023_predict.py"
            )
            p.add_argument(
                "--tiff", type=Path, help="Optional 21-page stack for ink_sweep.py"
            )
        else:
            p.add_argument(
                "--ct",
                type=Path,
                help="Also verify the complete reference from this CT .npy",
            )
            p.add_argument(
                "--out",
                type=Path,
                help="With --ct, save a reconstructed reference archive",
            )
    a = cli.parse_args()
    if a.out:
        new_file(a.out)
    if a.action == "ct":
        if a.tiff:
            new_file(a.tiff)
            check(
                a.tiff.resolve() != a.out.resolve(), "Use different paths for CT files"
            )
        x = assemble(a.cache, a.fetch)
        with a.out.open("xb") as f:
            np.save(f, x, allow_pickle=False)
        if a.tiff:
            import tifffile

            with a.tiff.open("xb") as f:
                tifffile.imwrite(
                    f, x, metadata=None, photometric="minisblack", software=False
                )
        print(f"99 pooled tiles, SHA-256 {sha(x)}")
    else:
        if a.out and not a.ct:
            cli.error("--out requires --ct for the central plane")
        m = marks(a.cache, a.fetch)
        published = reference()
        check(np.array_equal(published["marks"], m), "Mark values differ")
        if a.ct:
            arrays = make_reference(np.load(a.ct, mmap_mode="r", allow_pickle=False), m)
            for key, x in arrays.items():
                check(np.array_equal(x, published[key]), "Different reference " + key)
            if a.out:
                with a.out.open("xb") as f:
                    np.savez_compressed(f, **arrays)
        print("All 589,349 graded annotation bytes match.")


if __name__ == "__main__":
    main()
