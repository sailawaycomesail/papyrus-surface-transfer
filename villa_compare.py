# SPDX-License-Identifier: MIT
"""Compare two local Villa uint8 LZW TIFFs in one portable, offline HTML file.

The comparison covers the shared parent coordinates in matching .tif.roi.json
sidecars. Without sidecars, use equally sized, already registered TIFFs.
For a large image, select a crop in the reported coordinate system.
No CT, annotations, model weights or network are used.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
MAX_PIXELS = 4_194_304
MAX_SIDE = 8192
MAX_SEGMENT = 16 * 1024 * 1024


def require(ok, message):
    if not ok:
        raise ValueError(message)


def integers(row, n):
    return (
        isinstance(row, (list, tuple))
        and len(row) == n
        and all(type(v) is int and 0 <= v <= 2**31 - 1 for v in row)
    )


def metadata(path, shape):
    """Read only Villa's adjacent ROI record. Never follow the input path."""
    meta = path.with_suffix(path.suffix + ".roi.json")
    if not meta.exists() and not meta.is_symlink():
        return None
    require(meta.is_file() and meta.stat().st_size <= 65_536, "Unexpected ROI metadata")
    data = json.loads(meta.read_bytes())
    require(isinstance(data, dict), "Expected a Villa ROI metadata object")
    roi = data.get("roi_row_start_stop_col_start_stop")
    parent = data.get("parent_shape_yx")
    identity = data.get("input")
    level = data.get("input_resolution")
    require(
        integers(roi, 4)
        and integers(parent, 2)
        and isinstance(identity, str)
        and bool(identity.strip())
        and type(level) in (str, int)
        and str(level).strip()
        and data.get("parent_grid_retained") is True,
        "Expected retained parent coordinates, input, level and dimensions in the sidecar",
    )
    r, end, c, right = roi
    require(
        (end - r, right - c) == shape and end <= parent[0] and right <= parent[1],
        "TIFF and ROI sidecar dimensions disagree",
    )
    return (identity, str(level), tuple(parent)), (r, end, c, right)


def frame(paths, shapes, crop, origin):
    """Find the exact intersection in the common, zero-based row/column frame."""
    a, b = [metadata(p, s) for p, s in zip(paths, shapes, strict=True)]
    if a is None and b is None:
        require(
            shapes[0] == shapes[1],
            "Without sidecars the maps must have equal dimensions",
        )
        origin = (0, 0) if origin is None else origin
        require(integers(origin, 2), "Use a nonnegative row and column origin")
        r, c = origin
        h, w = shapes[0]
        boxes = [(r, r + h, c, c + w)] * 2
    else:
        require(
            a is not None and b is not None,
            "Only one ROI sidecar found. Provide both matching sidecars",
        )
        require(origin is None, "Origin cannot override retained parent coordinates")
        require(
            a[0] == b[0],
            "ROI sidecars disagree on input, resolution or parent dimensions",
        )
        boxes = [a[1], b[1]]
    y, stop, x, right = (
        fn(p, q) for fn, p, q in zip((max, min, max, min), *boxes, strict=True)
    )
    require(y < stop and x < right, "The two parent regions do not intersect")
    if crop is None:
        crop = (y, x, stop - y, right - x)
    require(integers(crop, 4), "Crop must be four nonnegative integers")
    top, left, h, w = crop
    require(
        h > 0
        and w > 0
        and y <= top
        and x <= left
        and top + h <= stop
        and left + w <= right,
        f"Crop outside common area. Rows [{y}, {stop}), columns [{x}, {right})",
    )
    require(
        h * w <= MAX_PIXELS and max(h, w) <= MAX_SIDE,
        f"Select a smaller --crop ROW COL HEIGHT WIDTH within rows [{y}, {stop}), "
        f"columns [{x}, {right}). Limit {MAX_PIXELS:,} pixels and {MAX_SIDE:,} per side",
    )
    return tuple(crop), [(box[0], box[2]) for box in boxes], a is not None


def page_of(tiff):
    """Restrict decoding to the unsigned single-channel native output convention."""
    require(len(tiff.pages) == 1, "Expected a single-page TIFF")
    page = tiff.pages[0]
    require(
        page.dtype == np.uint8
        and page.ndim == 2
        and page.samplesperpixel == 1
        and page.compression == 5
        and page.photometric == 1
        and page.tags.valueof("Orientation", 1) == 1
        and not page.subifds
        and min(page.shape) > 0,
        "Expected upright, single-channel uint8 LZW TIFF with black at zero",
    )
    return page


def read_crop(page, stream, box, start):
    """Decode only intersecting TIFF tiles or strips, including padded edge tiles."""
    top, left, h, w = box
    r, c = top - start[0], left - start[1]
    height, width = page.shape
    require(0 <= r <= height - h and 0 <= c <= width - w, "Invalid file coordinates")
    sy, sx = (
        (page.tilelength, page.tilewidth)
        if page.is_tiled
        else (min(height, page.rowsperstrip), width)
    )
    require(
        sy > 0 and sx > 0 and sy * sx <= MAX_SEGMENT,
        "TIFF tile or strip exceeds 16 MiB",
    )
    across = (width + sx - 1) // sx
    require(
        len(page.dataoffsets)
        == len(page.databytecounts)
        == across * ((height + sy - 1) // sy),
        "Unexpected TIFF tile count",
    )
    length = os.fstat(stream.fileno()).st_size
    out = np.empty((h, w), np.uint8)
    for y in range(r // sy * sy, r + h, sy):
        for x in range(c // sx * sx, c + w, sx):
            index = y // sy * across + x // sx
            start, n = page.dataoffsets[index], page.databytecounts[index]
            require(
                0 < n <= 2 * MAX_SEGMENT and start >= 8 and start + n <= length,
                "Missing or truncated TIFF tile",
            )
            stream.seek(start)
            raw = stream.read(n)
            require(len(raw) == n, "Short TIFF read")
            try:
                tile, location, _ = page.decode(raw, index)
            except Exception as exc:
                raise ValueError(
                    "Cannot decode LZW data. Check imagecodecs and TIFF integrity"
                ) from exc
            require(
                location == (0, 0, y, x, 0)
                and tile is not None
                and tile.dtype == np.uint8
                and tile.shape
                == (1, sy if page.is_tiled else min(sy, height - y), sx, 1),
                "Changed TIFF segment shape or location",
            )
            i, j = max(r, y), max(c, x)
            end, right = min(r + h, y + sy), min(c + w, x + sx)
            out[i - r : end - r, j - c : right - c] = tile[
                0, i - y : end - y, j - x : right - x, 0
            ]
    return out


def maps(a, b, *, crop=None, origin=None):
    """Return two uint8 arrays, shared rectangle, both file origins and metadata status."""
    paths = (Path(a), Path(b))
    with ExitStack() as stack:
        require(all(p.is_file() for p in paths), "Provide two local TIFF files")
        streams = [stack.enter_context(p.open("rb")) for p in paths]
        pages = [
            page_of(stack.enter_context(tifffile.TiffFile(f, is_ome=False)))
            for f in streams
        ]
        box, starts, checked = frame(paths, [p.shape for p in pages], crop, origin)
        scores = [
            read_crop(p, f, box, start)
            for p, f, start in zip(pages, streams, starts, strict=True)
        ]
    return (*scores, box, starts, checked)


def render(template, data):
    """Inline the UI and numeric data without linking to any local assets."""
    text = (HERE / template).read_text(encoding="utf-8")
    code = (HERE / "native_view.js").read_text(encoding="utf-8")
    require(text.count("__VIEWER__") == text.count("__DATA__") == 1, "Bad template")
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    return text.replace("__VIEWER__", code).replace("__DATA__", raw).encode("utf-8")


def build(a, b, *, crop=None, origin=None, names=("Map A", "Map B")):
    """Generate self-contained HTML. Path names and input metadata stay local."""
    require(
        len(names) == 2
        and all(
            isinstance(s, str) and s.isprintable() and 0 < len(s.strip()) <= 32
            for s in names
        ),
        "Choose short, nonempty display names of at most 32 characters",
    )
    first, second, box, starts, checked = maps(a, b, crop=crop, origin=origin)
    data = {
        "bbox": box,
        "starts": starts,
        "names": [s.strip() for s in names],
        "frame": "parent" if checked else "manual" if origin is not None else "image",
        "maps": [
            base64.b64encode(x.tobytes()).decode("ascii") for x in (first, second)
        ],
    }
    return render("villa_compare.html.in", data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a", type=Path, help="First local score TIFF")
    p.add_argument("b", type=Path, help="Second local score TIFF")
    p.add_argument(
        "--names",
        nargs=2,
        metavar=("A", "B"),
        default=("Map A", "Map B"),
        help="Short labels shown in the browser",
    )
    p.add_argument(
        "--origin",
        nargs=2,
        type=int,
        metavar=("ROW", "COL"),
        help="Common top-left address when neither file has a sidecar",
    )
    p.add_argument(
        "--crop",
        nargs=4,
        type=int,
        metavar=("ROW", "COL", "HEIGHT", "WIDTH"),
        help="Window inside the common parent frame or shared image frame",
    )
    p.add_argument(
        "--output",
        "-o",
        required=True,
        type=Path,
        help="New HTML file containing the chosen pixels",
    )
    args = p.parse_args()
    if args.output.exists() or args.output.is_symlink():
        p.error("Choose a new output path")
    try:
        raw = build(
            args.a, args.b, crop=args.crop, origin=args.origin, names=args.names
        )
        with args.output.open("xb") as f:
            f.write(raw)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        p.error(str(exc))
    print(
        f"Wrote {len(raw):,} bytes. Open the HTML locally. It contains both score crops."
    )


if __name__ == "__main__":
    main()
