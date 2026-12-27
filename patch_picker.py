# SPDX-License-Identifier: MIT
"""Build the offline level-2 crop picker from the pinned public object list."""

import argparse
import json
from pathlib import Path

from canvas_guard import sha
from historical_reader import require
from mirror_index import DATA, ROOT, DEMO, profile_data, unpack
from paired_patch import plan, windows, EXAMPLE


def roster():
    profiles = profile_data()
    records = []
    for sample, seg in windows():
        p = profiles[seg]
        ny, nx = p["grid"]
        sizes = [size for size, _ in unpack(p)]
        n = min(
            (n for n, b in enumerate(sizes) if b),
            key=lambda k: (2 * (k // nx) + 1 - ny) ** 2 + (2 * (k % nx) + 1 - nx) ** 2,
        )
        y, x = divmod(n, nx)
        d, h, w = p["shape"]
        start = (
            list(EXAMPLE)
            if seg == DEMO
            else [y * 128, x * 128, min(128, h - y * 128), min(128, w - x * 128)]
        )
        doc = plan(seg, start)
        shared = [row for row in doc["objects"] if row["role"] != "image"]
        records.append(
            {
                "sample": sample,
                "id": seg,
                "dims": [d, h, w],
                "grid": [ny, nx],
                "sizes": sizes,
                "listed": p["listed"],
                "start": start,
                "shared": len(shared),
                "bytes": sum(s["size"] for s in shared),
                "validation": any(s["role"] == "validation" for s in shared),
                "local": sorted(map(int, p["known"])),
            }
        )
    require(
        len(records) == 16
        and sum(x["listed"] for x in records) == 58684
        and sum(len(x["sizes"]) for x in records) == 66933,
        "Changed inventory.",
    )
    return records


def build():
    template = (ROOT / "patch_picker.html.in").read_text()
    data = json.dumps(roster(), separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    require(template.count("%%ROSTER%%") == 1, "Wrong template.")
    return template.replace("%%ROSTER%%", data).encode()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--write",
        type=Path,
        help="Create a new page instead of verifying the bundled one",
    )
    args = p.parse_args()
    b = build()
    if args.write:
        with args.write.open("xb") as f:
            f.write(b)
    else:
        require((DATA / "choose.html").read_bytes() == b, "Viewer mismatch.")
    print(len(b), sha(b))
