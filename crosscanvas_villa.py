"""Rebuild historical render coordinates for 15 replacement meshes.

See CROSSCANVAS_VILLA.md for the CPU setup. No images or label data are read.
OpenAI Codex agents wrote this driver. Vesuvius Challenge geometry and
derivatives are CC BY-NC 4.0. See DATA.md and LICENSE.
"""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
from urllib.request import urlopen
import zipfile

import numpy as np

from canvas_villa import BASE, PIN, array_digest, build, check, verify_python

INDEX = Path(__file__).resolve().parent / "results" / "paired" / "geometry.json"
EXPECTED = "2ea1b19ea0404a34358be576bfcd2aacbf12adab15816274b9373d214d78a398"
MEMBERS = (
    "rows",
    "cols",
    "distance",
    "valid",
    "source_stored",
    "target_stored",
    "source_full",
    "target_full",
    "max_distance",
)


def pairs():
    raw = INDEX.read_bytes().replace(b"\r\n", b"\n")
    check(
        sha256(raw).hexdigest() == EXPECTED,
        "Wrong geometry manifest. Restore the pinned file.",
    )
    index = json.loads(raw)
    check(
        index["villa"] == PIN and len(index["pairs"]) == 15,
        "Unexpected Villa or segment count",
    )
    return index["pairs"]


def geometry(cache, item, fetch=False):
    """Get just the six coordinate TIFFs and two descriptors for a pair."""
    for key, obj in item["objects"].items():
        path = cache / key
        size = obj["bytes"]
        check(not path.is_symlink(), "A cache object is a link")
        missing = not path.exists()
        if missing:
            if not fetch:
                raise FileNotFoundError(
                    f"Missing {key}. Use --fetch in a dedicated cache."
                )
            url = BASE + key
            with urlopen(url, timeout=90) as r:
                check(
                    r.status == 200 and r.geturl() == url,
                    "Unexpected geometry response",
                )
                data = r.read(size + 1)
        else:
            check(
                path.is_file() and path.stat().st_size == size, f"Wrong size for {key}"
            )
            data = path.read_bytes()
        check(
            len(data) == size and sha256(data).hexdigest() == obj["sha256"],
            f"Changed geometry at {key}",
        )
        if missing:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(data)
    return cache / item["source"], cache / item["target"]


def verify(data, item):
    """Accept equivalent NPZ compression but require identical arrays, including holes."""
    m = item["map"]
    check(set(data) == set(MEMBERS), "Unexpected field entries")
    check(array_digest(data) == m["arrays_sha256"], "Coordinate field digest mismatch")
    valid = data["valid"]
    check(
        list(valid.shape) == m["target_shape"] and int(valid.sum()) == m["accepted"],
        "Wrong number of supported controls",
    )
    check(float(data["max_distance"]) == m["radius"], "Wrong matching radius")


def read_map(path, item):
    """Load one map from the output directory after checking the pinned arrays."""
    n = int(np.prod(item["map"]["target_shape"]))
    # 3 float32 arrays and one boolean mask, plus the small geometry fields.
    limit = 13 * n + 65536
    check(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= limit,
        "Unexpected map size or type",
    )
    with zipfile.ZipFile(path) as z:
        members = z.infolist()
        check(
            len(members) == len(MEMBERS)
            and set(z.namelist()) == {k + ".npy" for k in MEMBERS},
            "Unexpected map members",
        )
        check(sum(e.file_size for e in members) <= limit, "Unexpected decoded size")
    with np.load(path, allow_pickle=False) as z:
        data = dict(z)
    verify(data, item)
    return data


def replay(item, output, cache, fetch=False, check_only=False):
    """Keep a good existing map. Never overwrite a mismatched file."""
    name = item["segment"] + ".npz"
    path = output / name
    if check_only or path.exists():
        read_map(path, item)
        return "verified"
    data = build(*geometry(cache, item, fetch))
    verify(data, item)
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    output.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(buf.getvalue())
    read_map(path, item)
    return "built"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache", type=Path, help="dedicated root for the pinned mesh files"
    )
    p.add_argument(
        "--output", type=Path, required=True, help="directory of SEGMENT.npz maps"
    )
    p.add_argument("--segment", help="one 14-digit segment ID, default all 15")
    p.add_argument(
        "--fetch",
        action="store_true",
        help="allow missing geometry downloads from public S3",
    )
    p.add_argument(
        "--check-only",
        action="store_true",
        help="check existing maps offline without Villa",
    )
    args = p.parse_args()
    roster = pairs()
    if args.segment is not None:
        if args.segment not in roster:
            p.error("Unknown segment. See results/paired/geometry.json.")
        roster = {args.segment: roster[args.segment]}
    if args.check_only:
        if args.fetch or args.cache is not None:
            p.error("--check-only uses just the map directory")
    else:
        if args.cache is None:
            p.error("--cache is required to rebuild")
        verify_python()
    for segment, item in roster.items():
        status = replay(item, args.output, args.cache, args.fetch, args.check_only)
        pin = item["map"]
        print(
            segment,
            status,
            pin["accepted"],
            "accepted,",
            pin["unmapped_t2"],
            "unmapped,",
            pin["arrays_sha256"],
            flush=True,
        )


if __name__ == "__main__":
    main()
