# SPDX-License-Identifier: MIT
"""Replay real surface points on verified PHerc0343P blocks, with optional Villa reads."""

import argparse
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import range_recovery as rr

POINTS = rr.ROOT / "results/range/vertices.json"
PIN = "26daac8bd3cdf7177aba1c5f831b368240d547159c25ed7e2834c4cf5780a4e0"
HEADER = {
    "shape": [5398, 5057, 5057],
    "chunks": [128, 128, 128],
    "zarr_format": 2,
    "dimension_separator": "/",
    "filters": None,
    "compressor": None,
    "fill_value": 0,
    "order": "C",
    "dtype": "|u1",
}


def controls():
    raw = POINTS.read_bytes().replace(b"\r\n", b"\n")
    rr.require(rr.sha(raw) == PIN, "Use the original surface point file.")
    points = json.loads(raw)["vertices"]
    index = {x["key"]: x for x in points}
    rr.require(
        len(points) == len(index) == 23, "Expected one vertex per sampled address."
    )
    cases = [c for s in rr.plan() for c in s["cases"]]
    rr.require(set(index) == {rr.key(c["q"]) for c in cases}, "Wrong keys.")
    for c in cases:
        p = index[rr.key(c["q"])]
        rr.require(c["reference_sha256"] == p["source_sha256"], "Reference changed.")
    rr.require(
        {k for k, p in index.items() if p["verified_replacement"]}
        == {rr.key(c["q"]) for c in cases if c["exact"]},
        "Wrong recovery set.",
    )
    return index


def scalar(block, p):
    """Evaluate all eight trilinear weights exactly at the recorded mesh vertex."""
    rr.require(len(block) == rr.N, "Expected one native block.")
    origin = list(map(int, p["key"].split("/")))
    xyz = p["xyz"]
    rr.require(len(origin) == len(xyz) == 3, "Expected three axes.")
    pos = [Fraction(x) - 128 * i for x, i in zip(xyz[::-1], origin, strict=True)]
    rr.require(all(8 <= x < 119 for x in pos), "Neighborhood outside block.")
    total = Fraction()
    for bits in product((0, 1), repeat=3):
        n = 0
        weight = Fraction(1)
        for x, bit in zip(pos, bits, strict=True):
            n = n * 128 + int(x) + bit
            t = x - int(x)
            weight *= t if bit else 1 - t
        total += weight * block[n]
    return total


def compare_rejected(cache, points):
    """Test the danger of accepting a block on a plausible point sample alone."""
    same = total = 0
    for slab in rr.plan():
        data = rr.read_range(slab, cache)
        for case in slab["cases"]:
            if case["exact"]:
                continue
            raw = rr.extract(slab, data, case["q"])
            rr.check(raw, rr.N, case["candidate_sha256"])
            rr.require(rr.sha(raw) != case["reference_sha256"], "Unexpected duplicate.")
            p = points[rr.key(case["q"])]
            same += int(scalar(raw, p) == p["exact_value"])
            total += 1
    rr.require((same, total) == (12, 20), "Point controls changed.")
    return same, total


def villa(blocks, points):
    """A missing-file control and a fresh open on the restored store. No remote sources."""
    import numpy as np
    from vc_reader.reader import open_zarr

    xyz = np.array([points[k]["xyz"] for k in blocks], dtype=np.float32)
    zyx = np.ascontiguousarray(xyz[:, ::-1])
    shifts = np.indices((17, 17, 17)).reshape(3, -1).T.astype(np.float32) - 8
    neighborhoods = zyx[:, None, :] + shifts[None, :, :]

    def read(root):
        with open_zarr(root, threads=1, cache_writes=False, auth="anonymous") as r:
            center = r.sample(zyx, order=1, dtype=np.float64)
            n = r.sample(neighborhoods, order=1, dtype=np.float32)
            render = r.render_points(
                xyz[None, :, :],
                np.broadcast_to(np.array([0, 0, 1], np.float32), (1, len(blocks), 3)),
                np.ones((1, len(blocks)), np.uint8),
                offsets=(0,),
            )[0]
            return center, n, render

    with TemporaryDirectory() as temp:
        root = Path(temp) / "0"
        root.mkdir()
        (root / ".zarray").write_text(json.dumps(HEADER))
        missing = read(root)
        rr.require(all(not a.any() for a in missing), "Missing-file behavior changed.")
        for key, b in blocks.items():
            path = root / key
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(b)
        center, n, render = read(root)
        rr.require(n.shape == (len(blocks), 4913), "Wrong neighborhood.")
        for i, key in enumerate(blocks):
            p = points[key]
            rr.require(
                float(center[i]) == p["exact_value"]
                and float(render[i]) == p["render"],
                "Different point value. Check the Villa build.",
            )
            rr.require(
                rr.sha(n[i].astype("<f4").tobytes()) == p["neighborhood_sha256"],
                "Different neighborhood. Check the Villa build.",
            )
        return int(np.count_nonzero(n))


def replay(cache, all_keys=False, use_villa=False):
    points = controls()
    keys = (
        sorted(k for k, p in points.items() if p["verified_replacement"])
        if all_keys
        else [rr.EXAMPLE]
    )
    blocks = {}
    lines = []
    for key in keys:
        p = points[key]
        b = rr.verified_block(cache, key)
        rr.check(b, rr.N, p["source_sha256"])
        value = scalar(b, p)
        rr.require(
            value == p["exact_value"], "Original surface intensity did not match."
        )
        blocks[key] = b
        lines.append(
            f"{key}  mesh {p['segment']}  row {p['rc'][0]}  column {p['rc'][1]}  CT {float(value):.4f}"
        )
    if all_keys:
        same, total = compare_rejected(cache, points)
        lines.append(
            f"{same} of {total} rejected blocks matched one point. All remain rejected."
        )
    if use_villa:
        count = villa(blocks, points)
        lines.append(
            f"Villa matched {len(blocks)} original renders and {count:,} nonzero neighborhood values. The empty copy returned zero."
        )
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache",
        type=Path,
        required=True,
        help="Ranges previously saved by range_recovery.py",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Check all seven blocks and 20 rejected candidates",
    )
    parser.add_argument(
        "--villa",
        action="store_true",
        help="Also sample with the pinned stock CPU reader",
    )
    args = parser.parse_args()
    try:
        print("\n".join(replay(args.cache, args.all, args.villa)))
    except rr.Refused as error:
        parser.exit(1, "Stopped. " + str(error) + "\n")
    except (ImportError, ValueError, OSError, RuntimeError):
        parser.exit(1, "Stopped. Check your range cache and reader installation.\n")
