# SPDX-License-Identifier: MIT
"""Build an offline two-volume CT inspector. The HTML embeds the original bytes."""

from __future__ import annotations

import argparse
import json
import math
import zlib
from base64 import b64encode
from hashlib import sha256
from pathlib import Path

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results" / "bands"
EXAMPLE = ROOT / "example"
PAGE = ROOT / "review.html"
MAX_DEPTH = 1024
SIDE = 128
SHOWN = ("origin_zyx", "span", "pitch_um", "name", "credit", "simulated")
NAMES = ("published", "restored", "support")
CHECK = {
    "published": "1bd0f799cc12603ec921422b174654d3988d550ebaf2eeef1c20cbb9b3850c40",
    "restored": "8c5a16913d587d9c63fc3345bf92563626f8dcf25cc35955cb4979628ee389c0",
    "support": "1b56965b4572b29e37805d74dcdb53302f49fcba7ad6c9c4fd0092af6e3072cd",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_tiff(path):
    """Read bounded, ordinary ZYX stacks without external image references."""
    require(
        path.is_file() and path.stat().st_size <= 64 * 1024**2,
        f"Missing or oversized file {path.name}",
    )
    with tifffile.TiffFile(path, is_ome=False) as tif:
        require(
            1 <= len(tif.pages) <= MAX_DEPTH,
            f"{path.name} must have 1 to {MAX_DEPTH} slices",
        )
        out = np.empty((len(tif.pages), SIDE, SIDE), dtype=np.uint8)
        for i, page in enumerate(tif.pages):
            require(
                page.shape == (SIDE, SIDE)
                and page.dtype == np.uint8
                and page.bitspersample == 8
                and page.samplesperpixel == 1
                and page.photometric == 1
                and page.tags.valueof("Orientation", 1) == 1
                and not page.subifds,
                f"{path.name}, page {i} must be upright 128 × 128 unsigned 8-bit grayscale",
            )
            out[i] = page.asarray(maxworkers=1)
    return out


def indices(x, n):
    return (
        isinstance(x, list)
        and len(x) == n
        and all(type(i) is int and 0 <= i <= 2**53 - 1024 for i in x)
    )


def report_meta(report, depth):
    require(
        isinstance(report, dict) and all(k in report for k in SHOWN),
        "report.json needs " + ", ".join(SHOWN),
    )
    origin, span = report["origin_zyx"], report["span"]
    require(
        indices(origin, 3)
        and indices(span, 2)
        and origin[0] <= span[0] < span[1] <= origin[0] + depth,
        "Invalid absolute origin or half-open band limits",
    )
    pitch = report["pitch_um"]
    require(
        type(pitch) in (int, float) and 0 < pitch <= 1e6 and math.isfinite(pitch),
        "Use a positive finite pitch in micrometers",
    )
    require(type(report["simulated"]) is bool, "simulated must be true or false")
    for k in ("name", "credit"):
        s = report[k]
        require(
            isinstance(s, str) and s.strip() and len(s) <= 8192 and "\x00" not in s,
            f"Invalid {k} in report.json",
        )
    return {k: report[k] for k in SHOWN}


def encode(report, arrays):
    before, after, mask = arrays
    require(
        before.ndim == 3
        and before.shape[1:] == (SIDE, SIDE)
        and 1 <= len(before) <= MAX_DEPTH
        and all(a.shape == before.shape and a.dtype == np.uint8 for a in arrays),
        "Use matching 128-square unsigned byte stacks",
    )
    meta = report_meta(report, len(before))
    start, stop = (k - meta["origin_zyx"][0] for k in meta["span"])
    require(mask.max() <= 1, "support.tif should contain only 0 and 1")
    require(
        not mask[:start].any() and not mask[stop:].any(),
        "Replacement support outside the stated band",
    )
    changed = before != after
    assigned = mask.astype(bool)
    require(
        not np.any(changed & ~assigned), "Changed CT byte outside replacement support"
    )
    meta.update(
        shape_zyx=list(before.shape),
        replaced=int(assigned.sum()),
        changed=int(changed.sum()),
        sha256={
            k: sha256(a.tobytes()).hexdigest()
            for k, a in zip(NAMES, arrays, strict=True)
        },
    )
    # One copy of shared voxels. A substituted zero can still carry support.
    raw = b"".join(
        (
            before.tobytes(),
            np.packbits(mask, bitorder="little").tobytes(),
            after[assigned].tobytes(),
        )
    )
    payload = b64encode(zlib.compress(raw, level=6)).decode("ascii")
    return meta, payload


def inputs(folder):
    info = folder / "report.json"
    require(
        info.is_file() and info.stat().st_size < 8 * 1024**2,
        "Missing or oversized report.json",
    )
    report = json.loads(info.read_bytes())
    return encode(report, tuple(read_tiff(folder / (name + ".tif")) for name in NAMES))


def build(folder, *, bundled=False):
    meta, payload = inputs(folder)
    if bundled:
        require(
            meta["sha256"] == CHECK and meta["simulated"], "Wrong bundled CT example"
        )
    template = (HERE / "band.html.in").read_text(encoding="utf-8")
    script = (HERE / "band_app.js").read_text(encoding="utf-8")
    require(
        all(template.count(k) == 1 for k in ("@@PACK@@", "@@META@@", "@@APP@@"))
        and "</script" not in script.lower(),
        "Invalid explorer template",
    )
    # Insert report fields last. They are never interpreted as HTML or JavaScript.
    data = json.dumps(meta, separators=(",", ":"), sort_keys=True, allow_nan=False)
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return (
        template.replace("@@APP@@", script)
        .replace("@@PACK@@", payload)
        .replace("@@META@@", data)
        .encode("utf-8")
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "input_dir",
        nargs="?",
        type=Path,
        help="Folder with the three TIFFs and report.json",
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--out", type=Path, help="New standalone HTML file, never overwritten"
    )
    mode.add_argument(
        "--verify", action="store_true", help="Rebuild the released example in memory"
    )
    args = ap.parse_args()
    if args.verify and args.input_dir is not None:
        ap.error("--verify uses the bundled example without an input argument")
    if not args.verify and args.input_dir is None:
        ap.error("Supply an input directory before --out")
    try:
        if args.verify:
            page = build(EXAMPLE, bundled=True)
            require(PAGE.read_bytes() == page, "Stored page differs from this rebuild")
        else:
            if args.out.exists() or args.out.is_symlink():
                ap.error("Choose an unused HTML filename")
            page = build(args.input_dir)
            with args.out.open("xb") as f:
                f.write(page)
            print("Local HTML contains CT bytes. Retain the source restrictions.")
    except (
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
        OverflowError,
        IndexError,
    ) as exc:
        ap.error(str(exc))
    print(f"{len(page)} bytes  SHA-256 {sha256(page).hexdigest()}")


if __name__ == "__main__":
    main()
