# SPDX-License-Identifier: MIT
"""Build the full PHerc0500P2 8.86 µm input stack from the published 2.215 µm scan.

The verified source ledger lists every stored chunk. Omitted chunks use the
source array's zero fill. A failed download of a listed chunk is an error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent / "results" / "fragment"
LEDGER = "dc48213ea53ff11cd7f9127eef4745d9e192d2f737d049e06da6585d7f90d8e5"
CT = "9ec0ced646e90e7e2389963e60aadf4ca01f00758c3b0dab9f51be1372ed211a"
MASK = "76294b992f2ea33a98f64796b285373a6960a5fb23db1a92b07b63648605a916"
SHAPE = (21, 6190, 3470)


def sha(a):
    if isinstance(a, np.ndarray):
        a = memoryview(np.ascontiguousarray(a))
    return hashlib.sha256(a).hexdigest()


def check(flag, msg):
    if not flag:
        raise ValueError(msg)


def ledger(path=ROOT / "source.json"):
    data = path.read_bytes()
    check(sha(data) == LEDGER, "Wrong source ledger")
    doc = json.loads(data)
    keys = {(e["row"], e["col"]) for e in doc["stored"]}
    check(
        len(keys) == len(doc["stored"]) == 943
        and all(0 <= r < 49 and 0 <= c < 28 for r, c in keys)
        and doc["zero_fill"] == 429
        and doc["sha256"] == CT
        and doc["valid_sha256"] == MASK
        and tuple(doc["parent_zyx"]) == SHAPE
        and doc["source_zyx"] == [118, *SHAPE[1:]],
        "Changed parent or chunk layout",
    )
    return doc


def verify(a):
    check(
        a.shape == SHAPE
        and a.dtype == np.uint8
        and a.flags.c_contiguous
        and sha(a) == CT,
        "Different 21-plane parent stack",
    )
    valid = np.any(a[2:19], axis=0)
    check(sha(valid) == MASK and valid.sum() == 14024871, "Changed signal mask")
    return valid


def stack(path):
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    return a, verify(a)


def tile(raw, entry):
    check(
        len(raw) == 118 * 128**2 and sha(raw) == entry["sha256"],
        "Missing or changed 118-plane source chunk",
    )
    # Group consecutive depth planes after removing 17 at each end.
    z = np.frombuffer(raw, dtype="u1").reshape(118, 128, 128)[17:101]
    a = np.rint(z.reshape(21, 4, 128, 128).mean(1)).astype("u1")
    check(sha(a) == entry["pooled"], "Different pooled CT")
    return a


def place(a, r, c, v):
    check(
        0 <= r * 128 < a.shape[1]
        and 0 <= c * 128 < a.shape[2]
        and v.shape == (a.shape[0], 128, 128),
        "Invalid tile address or extent",
    )
    dst = a[:, r * 128 : (r + 1) * 128, c * 128 : (c + 1) * 128]
    dst[:] = v[:, : dst.shape[1], : dst.shape[2]]


def build(cache, out, jobs=3, fetch=False):
    check(
        1 <= jobs <= 6
        and out.suffix == ".npy"
        and out.parent.is_dir()
        and not out.exists()
        and not out.is_symlink(),
        "Use a fresh .npy output and 1 to 6 workers",
    )
    doc = ledger()
    # Keep I/O and the model in separate environments. The scorer needs only NumPy and PyTorch.
    import ct
    from p2_render import metadata

    prefix = doc["source_prefix"]
    pins = metadata()["layers"]
    check(prefix[:-2] + ".zarray" in pins, "Unexpected source location")

    def read(key, expected):
        path = cache / key
        if not path.is_file() and not fetch:
            raise FileNotFoundError(
                f"Missing {key}. To retrieve missing items, use --fetch"
            )
        if path.is_file():
            check(
                not path.is_symlink() and path.stat().st_size <= 2_000_000,
                "Unexpected cache entry",
            )
            raw = path.read_bytes()
        else:
            check(
                ct.CACHE.resolve() == cache.resolve(),
                "SCROLL_CACHE must point to --cache",
            )
            raw = ct.fetch(key)
        check(sha(raw) == expected, "Source digest mismatch for " + key)
        return raw

    for k, h in pins.items():
        read(k, h)

    def one(e):
        k = prefix + str(e["row"]) + "/" + str(e["col"])
        return e, tile(read(k, e["sha256"]), e)

    a = np.zeros(SHAPE, dtype="u1")
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for i, (e, v) in enumerate(pool.map(one, doc["stored"]), 1):
            place(a, e["row"], e["col"], v)
            if i % 100 == 0 or i == 943:
                print(i, "of 943 verified", flush=True)
    verify(a)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        p = Path(tmp) / "input.npy"
        np.save(p, a, allow_pickle=False)
        stack(p)
        os.link(p, out)
    print("Verified", CT, SHAPE)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch only missing source objects from the official public S3 bucket",
    )
    p.add_argument("--jobs", type=int, default=3, choices=range(1, 7))
    a = p.parse_args()
    os.environ["SCROLL_CACHE"] = str(a.cache.resolve())
    build(a.cache, a.out, a.jobs, a.fetch)
