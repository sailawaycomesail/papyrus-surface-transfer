# SPDX-License-Identifier: MIT
"""Rebuild the PHerc1667 w029 CT volumes for the retrospective native Villa test.

Copies no annotation values. Source and output hashes are pinned to two complete
rectangles, with 128 CT pixels outside each edge of the intended output.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
from w029_ct import HEADER, SOURCE, get, plan, pool

SPEC = ((23, 53, 8, 5), (33, 37, 9, 6))
DIGEST = "c4499ad8d5d42e9ad39335d00f6759086fab80d08bff53d02e102b49977e46ed"


def check(x, msg):
    if not x:
        raise ValueError(msg)


def encoded(obj):
    return (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode()


def read_manifest(path):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == DIGEST, "Unrecognized CT input manifest")
    info = json.loads(raw)
    check(
        info["header"] == SOURCE + ".zarray" and info["header_sha256"] == HEADER,
        "Wrong source grid",
    )
    old = set(plan())
    touched = set()
    for k, (area, (row, col, h, w)) in enumerate(
        zip(info["areas"], SPEC, strict=True), 1
    ):
        check(
            area["name"] == f"area{k}.zarr"
            and area["shape_zyx"] == [21, h * 128, w * 128],
            "Unexpected bounds",
        )
        check(
            area["origin_rc"] == [row * 128, col * 128] and len(area["tiles"]) == h * w,
            "Unexpected origin or count",
        )
        for index, t in enumerate(area["tiles"]):
            i, j = divmod(index, w)
            r, c = row + i, col + j
            where = (128 * r, 128 * c)
            check(
                t["source"] == SOURCE + f"0/{r}/{c}" and t["chunk"] == f"0.{i}.{j}",
                "Wrong CT key",
            )
            check(
                tuple(t["origin_rc"]) == where and t["local_rc"] == [128 * i, 128 * j],
                "Wrong CT address",
            )
            check(
                t["prior"] == (where in old) and where not in touched,
                "Inconsistent prior support",
            )
            touched.add(where)
    check(len(touched) == 94 and old <= touched, "Missing CT fields")
    return info["areas"]


def read_tile(t, cache, fetch):
    raw, _ = get(cache, t["source"], t["source_sha256"], 109 * 128 * 128, fetch)
    result = pool(raw)
    check(sha256(result.tobytes()).hexdigest() == t["input_sha256"], "Wrong decoded CT")
    check(
        int(np.count_nonzero(result[2:19].any(axis=0))) == t["signal"] == 128**2,
        "Unexpected signal coverage",
    )
    return result


def dump(folder, a, tiles):
    header = {
        "zarr_format": 2,
        "shape": list(a.shape),
        "chunks": [21, 128, 128],
        "dtype": "|u1",
        "compressor": None,
        "fill_value": 0,
        "order": "C",
        "filters": None,
        "dimension_separator": ".",
    }
    folder.mkdir()
    for t in tiles:
        y, x = t["local_rc"]
        raw = a[:, y : y + 128, x : x + 128].tobytes()
        check(sha256(raw).hexdigest() == t["input_sha256"], "Chunk mismatch")
        with (folder / t["chunk"]).open("xb") as f:
            f.write(raw)
    with (folder / ".zattrs").open("xb") as f:
        f.write(encoded({"_ARRAY_DIMENSIONS": ["z", "y", "x"]}))
    with (folder / ".zarray").open("xb") as f:
        f.write(encoded(header))


def make(path, cache, out, fetch=False):
    check(
        not out.exists() and not out.is_symlink() and out.parent.is_dir(),
        "Choose a new output directory",
    )
    check(
        not cache.resolve().is_relative_to(out.resolve()),
        "Cache must be outside output",
    )
    areas = read_manifest(path)
    get(cache, SOURCE + ".zarray", HEADER, None, fetch)
    rendered = []
    with ThreadPoolExecutor(max_workers=3) as workers:
        for area in areas:
            a = np.empty(area["shape_zyx"], dtype=np.uint8)
            for t, tile in zip(
                area["tiles"],
                workers.map(lambda t: read_tile(t, cache, fetch), area["tiles"]),
                strict=True,
            ):
                y, x = t["local_rc"]
                a[:, y : y + 128, x : x + 128] = tile
            check(
                sha256(a.tobytes()).hexdigest() == area["ct_sha256"],
                "Mosaic hash mismatch",
            )
            check(
                sha256(a[2:19].tobytes()).hexdigest() == area["crop17_sha256"],
                "Depth crop mismatch",
            )
            rendered.append(a)
    out.mkdir()
    for k, (area, a) in enumerate(zip(areas, rendered, strict=True), 1):
        dump(out / area["name"], a, area["tiles"])
        _, h, w = a.shape
        print(f"Area {k}  {area['name']}  --roi 128 {h - 128} 128 {w - 128}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch missing CT chunks from the official public data store",
    )
    args = p.parse_args()
    make(args.manifest, args.cache, args.out, args.fetch)
