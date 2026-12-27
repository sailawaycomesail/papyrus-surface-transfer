# SPDX-License-Identifier: MIT
"""Decode a checked historical cutout at level 2, optionally comparing it with Villa.

Call the mirror verifier first. These functions expect the resulting local snapshot,
not untrusted files. A missing outer object is never evidence for sparse fill.
"""

import json
from pathlib import Path
import struct

from canvas_guard import Refused, index, lookup, sha
from historical_reader import cases, local_assets, require

TILE = 128
STRIDE = 4
INNER = TILE * STRIDE
FILL = 2**64 - 1
BLOSC_SEGMENT = "20240304141531"


def _window(row, origin, shape):
    require(isinstance(row, dict), "Expected a catalog record.")
    pinned = lookup(index(), row.get("segment"))
    require(pinned == row, "Check the historical catalog row.")
    for pair in (origin, shape):
        require(
            isinstance(pair, (tuple, list))
            and len(pair) == 2
            and all(type(i) is int for i in pair),
            "Use integer row, column, height and width.",
        )
    y, x = origin
    h, w = shape
    depth, rows, cols = pinned["target"]["shape_zyx"]
    require(
        [rows, cols] == pinned["labels"]["canvas_yx"]
        and not (rows % STRIDE or cols % STRIDE)
        and min(y, x) >= 0
        and 1 <= min(h, w) <= max(h, w) <= 512
        and y + h <= rows // STRIDE
        and x + w <= cols // STRIDE,
        "Expected a 1 to 512 pixel window inside the level-2 canvas.",
    )
    return pinned, (depth, rows // STRIDE, cols // STRIDE)


def _file(root, key):
    path = Path(root)
    require(not path.is_symlink(), "Use a local copy without symlinks.")
    for part in key.split("/"):
        require(
            part not in ("", ".", "..") and ":" not in part and "\\" not in part,
            "Invalid object path.",
        )
        path = path / part
        require(not path.is_symlink(), "Unexpected symlink in cutout.")
    require(path.is_file(), "Missing cutout object. Run the mirror check first.")
    return path


def _read(root, key, limit):
    try:
        with _file(root, key).open("rb") as f:
            raw = f.read(limit + 1)
        require(0 < len(raw) <= limit, "Empty or oversized cutout object.")
        return raw
    except OSError:
        raise Refused("Cannot read cutout object.") from None


def _unpack(frame, size):
    from numcodecs import blosc

    require(16 <= len(frame) <= size + 64, "Invalid Blosc frame length.")
    n, block, used = struct.unpack_from("<III", frame, 4)
    require(
        n == size and 0 < block <= n and used == len(frame) and frame[3] == 1,
        "Unexpected Blosc dimensions.",
    )
    try:
        data = blosc.decompress(frame)
    except (ValueError, TypeError, RuntimeError, OverflowError):
        raise Refused("Cannot decompress this Blosc frame.") from None
    require(len(data) == size, "Unexpected decoded length.")
    return data


def _shard(raw, rows, cols):
    """Validate a complete, single-shard v3 index before reading any tile."""
    import google_crc32c

    nrows = (rows + TILE - 1) // TILE
    ncols = (cols + TILE - 1) // TILE
    start = len(raw) - nrows * ncols * 16 - 4
    require(start >= 0, "Short annotation shard.")
    trailer = raw[start:-4]
    require(
        google_crc32c.value(trailer) == int.from_bytes(raw[-4:], "little"),
        "Bad index CRC32C.",
    )
    blocks = {}
    for i, (offset, size) in enumerate(struct.iter_unpack("<QQ", trailer)):
        if (offset, size) == (FILL, FILL):
            continue
        require(
            16 <= size <= INNER * INNER + 64 and offset + size <= start,
            "Invalid annotation block range.",
        )
        blocks[divmod(i, ncols)] = (offset, offset + size)
    end = 0
    for left, right in sorted(blocks.values()):
        require(left >= end, "Overlapping annotation blocks.")
        end = right
    return blocks


def _tiles(origin, shape):
    y, x = origin
    h, w = shape
    for r in range(y // TILE, (y + h - 1) // TILE + 1):
        for c in range(x // TILE, (x + w - 1) // TILE + 1):
            y0, x0 = r * TILE, c * TILE
            top, bot = max(y, y0), min(y + h, y0 + TILE)
            left, right = max(x, x0), min(x + w, x0 + TILE)
            src = (slice(top - y0, bot - y0), slice(left - x0, right - x0))
            dst = (slice(top - y, bot - y), slice(left - x, right - x))
            yield (r, c), src, dst


def _layout(root, row, dims):
    base = row["target"]["key"] + "/2/"
    compressed = row["segment"] == BLOSC_SEGMENT
    sep = "." if compressed else "/"
    expected = {
        "zarr_format": 2,
        "shape": list(dims),
        "chunks": [dims[0], TILE, TILE],
        "dtype": "|u1",
        "compressor": {"id": "blosc", "clevel": 3} if compressed else None,
        "fill_value": 0,
        "order": "C",
        "filters": None,
        "dimension_separator": sep,
    }
    raw = _read(root, base + ".zarray", 65536)
    try:
        meta = json.loads(raw)
    except (ValueError, RecursionError):
        raise Refused("Invalid level-2 image descriptor.") from None
    require(
        json.dumps(meta, sort_keys=True) == json.dumps(expected, sort_keys=True),
        "Unexpected historical image layout.",
    )
    return base, sep, compressed


def _annotations(root, row):
    case = cases()[row["segment"]]
    prefix = row["labels"]["key"].rsplit("/", 1)[0] + "/"
    for name in case["arrays"]:
        rel = name + ".zarr/0/"
        # These exact, release-pinned headers specify one shard, 512x512 inner
        # chunks, byte values, zero fill, Blosc and a little-endian end index.
        desc = rel + "zarr.json"
        require(
            sha(_read(root, prefix + desc, 65536)) == case["extras"][desc],
            "Changed annotation descriptor.",
        )
        yield "label" if name == "inklabels" else name, prefix + rel + "c/0/0"


def decode(root, row, origin, shape):
    """Decode a local verified snapshot directly. No Villa or remote access."""
    import numpy as np

    row, dims = _window(row, origin, shape)
    depth, rows, cols = dims
    base, sep, compressed = _layout(root, row, dims)
    image = np.empty((depth, *shape), dtype="u1")
    size = depth * TILE * TILE
    tiles = list(_tiles(origin, shape))
    for (r, c), src, dst in tiles:
        key = base + sep.join(("0", str(r), str(c)))
        raw = _read(root, key, size + 64 if compressed else size)
        if compressed:
            raw = _unpack(raw, size)
        require(len(raw) == size, "Short historical image tile.")
        block = np.frombuffer(raw, dtype="u1").reshape(depth, TILE, TILE)
        image[(..., *dst)] = block[(..., *src)]
    result = {"image": image}
    for name, key in _annotations(root, row):
        raw = _read(root, key, 2 * 1024 * 1024)
        blocks = _shard(raw, rows, cols)
        a = np.zeros(shape, dtype="u1")
        for pos, src, dst in tiles:
            if pos in blocks:
                lo, hi = blocks[pos]
                buf = _unpack(raw[lo:hi], INNER * INNER)
                tile = np.frombuffer(buf, dtype="u1").reshape(INNER, INNER)
                a[dst] = tile[::STRIDE, ::STRIDE][src]
        result[name] = a
    return result


def native(root, row, origin, shape):
    """Read the same window in Villa from a verified snapshot with full headers."""
    row, dims = _window(row, origin, shape)
    base, sep, _ = _layout(root, row, dims)
    for (r, c), _, _ in _tiles(origin, shape):
        _file(root, base + sep.join(("0", str(r), str(c))))
    for _, key in _annotations(root, row):
        _file(root, key)
        group = key.removesuffix("0/c/0/0")
        for level in range(1, 6):
            _file(root, group + str(level) + "/zarr.json")
    label, image, _ = local_assets(Path(root), row["segment"])
    expected = cases()[row["segment"]]["arrays"][1:]
    with label.open_paired(image=image, level=2) as reader:
        meta = reader.metadata
        require(
            tuple(reader.shape) == dims[1:]
            and meta["image_selection"]["array_path"] == "2"
            and meta["label_selection"]["array_path"] == "0"
            and meta["pairing_evidence"] == "published image reference"
            and meta["image_id"] == image.id
            and meta["label_id"] == label.id,
            "Villa selected another image or label level.",
        )
        targets = reader.read(tuple(origin), tuple(shape)).targets
        img, lab = targets["image"], targets["label"]
        require(
            img.valid.shape == (1, dims[0], *shape)
            and lab.valid.shape == (1, *shape)
            and img.valid.all()
            and lab.valid.all()
            and set(lab.masks) == set(expected),
            "Unexpected Villa validity or masks.",
        )
        raw = {
            "image": img.data,
            "label": lab.data,
            **{k: lab.masks[k] for k in expected},
        }
        for name, values in raw.items():
            want = (1, dims[0], *shape) if name == "image" else (1, *shape)
            require(
                values.shape == want and values.dtype.name == "uint8",
                "Unexpected Villa output layout.",
            )
        return {k: v[0].copy() for k, v in raw.items()}


def compare(root, row, origin, shape):
    """Return direct arrays only after exact agreement with the local Villa read."""
    import numpy as np

    direct = decode(root, row, origin, shape)
    stock = native(root, row, origin, shape)
    require(set(stock) == set(direct), "Different mask sets.")
    for key in direct:
        require(
            np.array_equal(direct[key], stock[key]),
            "Villa and direct values disagree for " + key + ".",
        )
    return direct
