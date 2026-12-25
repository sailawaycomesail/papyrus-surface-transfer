"""Build or verify the standalone, label-free viewer for continuous CT scores."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
from io import BytesIO
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results" / "continuous"
CASES = {"w016": ("PHerc0139", 7020, 7220), "46527": ("PHerc0814", 2130, 3455)}
SCORES = ("isolated", "blended", "spread")
KEYS = {"ct", "support", *SCORES}


def check_arrays(arrays, shape):
    """Support is shared by both predictions and the weighted population spread."""
    if set(arrays) != KEYS or any(a.shape != tuple(shape) for a in arrays.values()):
        raise ValueError("Wrong map keys or dimensions")
    use = arrays["support"]
    if use.dtype != np.bool_ or arrays["ct"].dtype != np.uint8:
        raise ValueError("Expected boolean support and uint8 CT")
    for name in SCORES:
        a = arrays[name]
        limit = 0.5 if name == "spread" else 1.0
        if (
            a.dtype != np.float32
            or not np.isnan(a[~use]).all()
            or not np.all((a[use] >= 0) & (a[use] <= limit))
        ):
            raise ValueError(f"Invalid {name} values, support or dtype")


def encode(a):
    """Each member is a little-endian row-major buffer. Pack boolean bits LSB first."""
    if a.dtype == np.bool_:
        a = np.packbits(a, bitorder="little")
    elif a.dtype == np.float32:
        a = a.astype("<f4", copy=False)
    return base64.b64encode(a.tobytes()).decode("ascii")


def read_maps(folder=ROOT):
    folder = Path(folder)
    index = json.loads((folder / "index.json").read_bytes())
    if not isinstance(index, list) or not index:
        raise ValueError("Expected a nonempty map index")
    records = []
    ids = set()
    for entry in index:
        key, case, group = entry["id"], entry["case"], entry["group"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", key) or key in ids:
            raise ValueError("Invalid or repeated map ID")
        ids.add(key)
        if case not in CASES or group not in ("fresh", "reserved", "local"):
            raise ValueError("Unknown surface or missing group")
        if (key == "local") != (group == "local") or (
            group == "local" and len(index) != 1
        ):
            raise ValueError("A local map requires a separate single-map index")
        sample, rows, cols = CASES[case]
        r, c = entry["origin_rc"]
        h, w = entry["shape_rc"]
        if not all(type(i) is int for i in (r, c, h, w)) or not (
            0 <= r < r + h <= rows and 0 <= c < c + w <= cols and max(w, h) <= 1024
        ):
            raise ValueError("Map extends outside the pooled UV canvas")
        path = folder / (key + ".npz")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError("Archive digest mismatch for " + key)
        with np.load(BytesIO(raw), allow_pickle=False) as source:
            if sorted(source.files) != sorted(KEYS):
                raise ValueError("Unexpected archive members")
            arrays = {name: source[name] for name in sorted(KEYS)}
        check_arrays(arrays, (h, w))
        records.append(
            {
                "id": key,
                "case": case,
                "sample": sample,
                "group": group,
                "origin": [r, c],
                "shape": [h, w],
                "sha256": entry["sha256"],
                "supported": int(arrays["support"].sum()),
                "arrays": {k: encode(v) for k, v in arrays.items()},
            }
        )
    return records


def build(folder=ROOT):
    # The five study examples fit below 15 MB as raw base64. No JS codecs,
    # web server or network requests are needed to read their float32 values.
    maps = read_maps(folder)
    local = maps[0]["group"] == "local"
    payload = json.dumps(maps, allow_nan=False, separators=(",", ":"))
    template = (
        Path(__file__).with_name("continuous_view.html.in").read_text(encoding="utf-8")
    )
    if local:
        template = (
            template.replace("Surface maps · ", "Local export · ")
            .replace("SURFACE TRANSFER &nbsp; / &nbsp; INK DETECTOR", "LOCAL EXPORT")
            .replace(
                "These areas have no ink annotations.",
                "This local crop is separate from the published examples.",
            )
            .replace(" --published", "")
            .replace(
                "Run from the project directory with a new output folder. This page works offline. Rebuilding the crop may require cached inputs or data access.",
                "This offline file contains your local maps. Retain the original archives for reuse.",
            )
        )
    marker = "/*PATCHES*/[]"
    if template.count(marker) != 1:
        raise ValueError("Expected exactly one map insertion point")
    return template.replace(marker, payload.replace("<", r"\u003c")).encode("utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        type=Path,
        default=ROOT,
        help="Directory with index.json and the NPZs",
    )
    p.add_argument(
        "--out", type=Path, default=ROOT, help="Destination directory for review.html"
    )
    p.add_argument(
        "--verify", action="store_true", help="Check the existing HTML without writing"
    )
    args = p.parse_args()
    html = build(args.source)
    path = args.out / "review.html"
    if args.verify:
        if path.read_bytes() != html:
            raise ValueError("Saved viewer differs from the source archives")
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(html)
    print(len(html), "bytes", hashlib.sha256(html).hexdigest())


if __name__ == "__main__":
    main()
