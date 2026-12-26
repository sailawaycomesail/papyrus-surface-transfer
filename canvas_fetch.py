"""Get a small, pinned example from public S3. Never fetch annotation pixels."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

from canvas_guard import Refused, index, lookup

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
DATA = Path(__file__).resolve().parent / "results" / "canvas"
SOURCES = "c5e2593477a274f0b0f59ba3f387a639efea6ef42602e6fd0730c1b8752a76c9"


def headers(rows):
    for row in rows:
        label = row["labels"]
        yield label["key"] + "/zarr.json", label["zarr_json_sha256"], 65536
        for role in ("target", "replacement"):
            r = row[role]
            yield r["key"] + "/.zattrs", r["zattrs_sha256"], 65536
            yield r["key"] + "/0/.zarray", r["zarray_sha256"], 65536


def windows():
    src = (DATA / "sources.json").read_bytes()
    if sha256(src).hexdigest() != SOURCES:
        raise Refused("Unexpected window index.")
    doc = json.loads(src)
    for j, role in enumerate(("original", "replacement")):
        key = doc[role] + "2/"
        yield key + ".zarray", doc["level2_headers"][j], 65536
        for tile in doc["tiles"]:
            y, x = tile["origin"]
            yield key + f"0/{y // 128}/{x // 128}", tile[role], 109 * 128**2


def acquire(root, key, digest, limit):
    parts = key.split("/")
    if not key.startswith("PHerc") or any(
        p in (".", "..", "") or "\\" in p or ":" in p for p in parts
    ):
        raise Refused("Unsafe cache key.")
    folder = root
    for name in parts[:-1]:
        folder = folder / name
        if folder.is_symlink():
            raise Refused("Cache links are unsupported.")
        folder.mkdir(exist_ok=True)
    path = root / key
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise Refused("Expected a regular cache object.")
    fresh = not path.exists()
    if fresh:
        with urlopen(BASE + key, timeout=40) as r:
            if r.geturl() != BASE + key or r.status != 200:
                raise Refused("Unexpected response.")
            raw = r.read(limit + 1)
    else:
        with path.open("rb") as f:
            raw = f.read(limit + 1)
    if len(raw) > limit or sha256(raw).hexdigest() != digest:
        raise Refused(
            "Changed object. No replacement written. Check the public version and your cache."
        )
    if fresh:
        with path.open("xb") as f:
            f.write(raw)
    return len(raw), fresh


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache",
        type=Path,
        required=True,
        help="dedicated folder for incomplete example stores",
    )
    a = p.add_mutually_exclusive_group(required=True)
    a.add_argument("--segment", help="download five small headers for one segment")
    a.add_argument(
        "--headers", action="store_true", help="download all 80 headers, about 163 kB"
    )
    a.add_argument(
        "--windows",
        action="store_true",
        help="download the 78 pairs of image tiles, about 279 MB",
    )
    args = p.parse_args()
    try:
        rows = index()
        if args.segment is not None:
            rows = [lookup(rows, args.segment)]
        if args.cache.is_symlink():
            raise Refused("Use a regular folder.")
        tasks = list(windows() if args.windows else headers(rows))
        args.cache.mkdir(parents=True, exist_ok=True)
        count = size = 0
        for key, digest, limit in tasks:
            n, fresh = acquire(args.cache, key, digest, limit)
            size += n
            count += int(fresh)
        print(f"{len(tasks)} verified objects, {size} bytes, {count} downloaded.")
        print("Partial examples only. Keep separate from your working data.")
    except Refused as exc:
        p.exit(1, f"STOP  {exc}\n")
    except (OSError, ValueError):
        p.exit(
            1,
            "STOP  Check connectivity and the example folder. Re-run to verify and resume.\n",
        )


if __name__ == "__main__":
    main()
