"""Read the PHerc0009B support masks and audit the 20260918 pyramid."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import struct
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import google_crc32c
import numpy as np
import requests
from numcodecs import blosc

ROOT = Path(__file__).resolve().parent / "results" / "nine"
BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
PREFIX = (
    "PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/"
    "ink-labels/2.401um-volume-20250820154339/20260918/"
)
SOURCES = "e4665bb5fdf1a4c0149a1c3e5c6bc2aa54d5c593b68cdc777c664d6aff214b83"
SUPPORT = ("validation", "supervision")
SHAPE = (6340, 5130)
EDGE = 512
FILL = 2**64 - 1
SPEC = {
    "name": "sharding_indexed",
    "configuration": {
        "chunk_shape": [EDGE, EDGE],
        "codecs": [
            {"name": "bytes"},
            {
                "name": "blosc",
                "configuration": {
                    "typesize": 1,
                    "cname": "zstd",
                    "clevel": 3,
                    "shuffle": "bitshuffle",
                    "blocksize": 0,
                },
            },
        ],
        "index_codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "crc32c"},
        ],
        "index_location": "end",
    },
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def dimensions(meta):
    d = json.loads(meta)
    require(
        d["data_type"] == "uint8"
        and d["fill_value"] == 0
        and d["zarr_format"] == 3
        and d["node_type"] == "array"
        and d["codecs"] == [SPEC]
        and not d["storage_transformers"],
        "Unexpected v3 metadata",
    )
    require(
        d["chunk_key_encoding"]
        == {"name": "default", "configuration": {"separator": "/"}},
        "Different address convention",
    )
    h, w = d["shape"]
    require(
        all(type(v) is int and 0 < v <= 32768 for v in (h, w)),
        "Oversized or empty array",
    )
    dims = ((h + 511) // 512, (w + 511) // 512)
    require(
        d["chunk_grid"]
        == {
            "name": "regular",
            "configuration": {"chunk_shape": [v * 512 for v in dims]},
        },
        "Not a single exact enclosing shard",
    )
    return (h, w), dims


def index(meta, raw):
    shape, dims = dimensions(meta)
    length = 16 * dims[0] * dims[1] + 4
    require(len(raw) >= length, "Short index")
    limit = len(raw) - length
    trailer = raw[limit:-4]
    require(
        google_crc32c.value(trailer) == struct.unpack("<I", raw[-4:])[0], "Index CRC32C"
    )
    entries = np.frombuffer(trailer, dtype="<u8").reshape(*dims, 2)
    used = []
    blocks = []
    for row, col in np.ndindex(dims):
        off, size = map(int, entries[row, col])
        if (off, size) == (FILL, FILL):
            continue
        require(
            16 <= size <= EDGE * EDGE + 64 and off + size <= limit, "Bad chunk extent"
        )
        used.append((off, off + size))
        blocks.append((row, col, off, size))
    used.sort()
    require(
        all(a[1] <= b[0] for a, b in itertools.pairwise(used)),
        "Overlapping compressed chunks",
    )
    return shape, blocks


def parts(meta, raw):
    (h, w), blocks = index(meta, raw)
    for row, col, start, size in blocks:
        b = raw[start : start + size]
        nbytes, blocksize, compressed = struct.unpack_from("<III", b, 4)
        require(
            nbytes == EDGE**2
            and compressed == len(b)
            and 0 < blocksize <= nbytes
            and b[3] == 1,
            "Unexpected Blosc frame",
        )
        buf = blosc.decompress(b)
        require(len(buf) == EDGE**2, "Wrong unpacked length")
        a = np.frombuffer(buf, dtype="u1").reshape(EDGE, EDGE)
        y, x = row * EDGE, col * EDGE
        yield (y, x), a[: h - y, : w - x]


def strided(meta, raw, factor=1, phase=(0, 0)):
    """Take a global strided view, including sparse zero-fill and partial border chunks."""
    require(
        factor in (1, 2, 4) and all(0 <= i < factor for i in phase),
        "Unsupported stride",
    )
    shape, _ = dimensions(meta)
    out = np.zeros(
        tuple(len(range(p, n, factor)) for p, n in zip(phase, shape, strict=True)),
        dtype="u1",
    )
    for (y, x), tile in parts(meta, raw):
        r, c = y // factor, x // factor
        view = tile[phase[0] :: factor, phase[1] :: factor]
        out[r : r + view.shape[0], c : c + view.shape[1]] = view
    return out


def pins():
    raw = (ROOT / "label_sources.json").read_bytes()
    require(sha256(raw).hexdigest() == SOURCES, "Support source list changed")
    return json.loads(raw)


def read(directory, key, fetch=False):
    """Only the pinned paths, including class metadata but no class payload."""
    expected = pins().get(key)
    require(expected is not None, "Unknown support object")
    target = Path(directory) / key
    if target.is_file():
        raw = target.read_bytes()
        require(
            sha256(raw).hexdigest() == expected, "Changed support cache object " + key
        )
        return raw
    if not fetch:
        raise FileNotFoundError(key)
    reply = requests.get(BASE + key, timeout=30)
    reply.raise_for_status()
    raw = reply.content
    require(sha256(raw).hexdigest() == expected, "Changed public object " + key)
    target.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        temp.write(raw)
    os.replace(temp.name, target)
    return raw


def source(directory, asset, level, fetch=False):
    require(
        asset in SUPPORT and level in (0, 1, 2),
        "Expected a support mask and level 0, 1 or 2",
    )
    root = PREFIX + f"{asset}.zarr/{level}/"
    meta = read(directory, root + "zarr.json", fetch)
    require(
        dimensions(meta)[0] == tuple(n * (4 >> level) for n in SHAPE),
        "Wrong support size",
    )
    return meta, read(directory, root + "c/0/0", fetch)


def boolean(a):
    require(((a == 0) | (a == 255)).all(), "Unexpected support values")
    return a.astype(bool)


def masks(directory, fetch=False):
    """Return level-2 validation, supervision in original 6340 × 5130 YX order."""
    return tuple(boolean(strided(*source(directory, a, 2, fetch))) for a in SUPPORT)


def headers(directory, fetch=False):
    """Check shared YX axes, shape and provenance without reading class chunks."""
    for a in SUPPORT + ("inklabels",):
        path = PREFIX + a + ".zarr/"
        group = json.loads(read(directory, path + "zarr.json", fetch))
        attrs = group["attributes"]
        pkg = attrs["ink_republish"]
        require(
            group["node_type"] == "group"
            and group["zarr_format"] == 3
            and attrs["canvas_size"] == [4 * n for n in SHAPE]
            and pkg["asset"] == a
            and pkg["atlas_sample"] == "PHerc0009B"
            and pkg["atlas_segment"] == PREFIX.split("/")[2]
            and pkg["resolution_um"] == 2.401
            and pkg["canvas_offset_yx"] == [-38.351, -44.944],
            "Different annotation canvas",
        )
        m = attrs["ome"]["multiscales"][0]
        require(
            m["axes"]
            == [{"name": k, "type": "space", "unit": "micrometer"} for k in "yx"],
            "Different annotation axes",
        )
        for level, step in enumerate((2.401, 4.802, 9.604)):
            require(
                m["datasets"][level]
                == {
                    "path": str(level),
                    "coordinateTransformations": [
                        {"type": "scale", "scale": [step, step]}
                    ],
                },
                "Unexpected scale",
            )
            d = read(directory, path + str(level) + "/zarr.json", fetch)
            require(
                dimensions(d)[0] == tuple(n * (4 >> level) for n in SHAPE),
                "Unexpected shape",
            )


def compare(objects, references, factor):
    """Count disagreements for every phase across the full canvas, including fills."""
    result = {}
    validation = {}
    both = 0
    for asset, obj, ref in zip(SUPPORT, objects, references, strict=True):
        shape = dimensions(obj[0])[0]
        require(
            shape == tuple(factor * n for n in ref.shape) and factor in (1, 2, 4),
            "Incompatible reference",
        )
        # With a wholly missing source, every True reference pixel is a mismatch.
        # Each present block replaces that zero-fill contribution exactly once.
        mismatch = np.full((factor, factor), np.count_nonzero(ref), dtype=np.int64)
        total = 0
        for (r, c), tile in parts(*obj):
            b = boolean(tile)
            total += np.count_nonzero(b)
            if asset == "validation":
                validation[(r, c)] = b
            elif (r, c) in validation:
                both += np.count_nonzero(b & validation.pop((r, c)))
            r0, c0 = r // factor, c // factor
            t = ref[r0 : r0 + b.shape[0] // factor, c0 : c0 + b.shape[1] // factor]
            mismatch -= np.count_nonzero(t)
            for i, j in np.ndindex(factor, factor):
                mismatch[i, j] += np.count_nonzero(b[i::factor, j::factor] != t)
        result[asset] = {
            "positive_mask_pixels": int(total),
            "mismatches_vs_level2_by_phase_rc": mismatch.tolist(),
        }
    result.update(
        overlap=int(both),
        validation_only=int(result["validation"]["positive_mask_pixels"] - both),
        supervision_only=int(result["supervision"]["positive_mask_pixels"] - both),
    )
    return result


def tiling(v, s, side=128):
    """Summarize all complete, origin-aligned tiles, without a coverage threshold."""
    require(v.shape == s.shape and v.ndim == 2 and side > 0, "Mismatched masks or side")
    h, w = v.shape
    sites = []
    for r in range(0, h - side + 1, side):
        for c in range(0, w - side + 1, side):
            nv, ns = (
                int(np.count_nonzero(a[r : r + side, c : c + side])) for a in (v, s)
            )
            if nv or ns:
                sites.append({"origin_rc": [r, c], "validation": nv, "supervision": ns})
    counts = {}
    for a, b in zip(SUPPORT, (v, s), strict=True):
        rows = np.flatnonzero(b.any(axis=1))
        cols = np.flatnonzero(b.any(axis=0))
        counts[a] = {
            "bounds_inclusive_rc": [
                [int(rows[0]), int(cols[0])],
                [int(rows[-1]), int(cols[-1])],
            ]
            if len(rows)
            else None,
            "nonempty_tiles": sum(t[a] > 0 for t in sites),
            "full_tiles": sum(t[a] == side**2 for t in sites),
            "pixels_in_incomplete_border": int(
                np.count_nonzero(b) - sum(t[a] for t in sites)
            ),
        }
    return {
        "side": side,
        "complete_tiles": (h // side) * (w // side),
        "counts": counts,
        "validation_sites": [t for t in sites if t["validation"]],
    }


def support(directory, fetch=False):
    """Rebuild the support-only census. No annotation values are needed."""
    headers(directory, fetch)
    refs = masks(directory, fetch)
    levels = []
    for level in range(3):
        factor = 4 >> level
        stats = compare(
            [source(directory, a, level, fetch) for a in SUPPORT], refs, factor
        )
        levels.append(
            dict(
                level=level,
                shape_rc=[n * factor for n in SHAPE],
                pitch_um=2.401 * (1 << level),
                stride_to_level2=factor,
                **stats,
            )
        )
    return {
        "source_prefix": BASE + PREFIX,
        "source_hashes_sha256": SOURCES,
        "republished_canvas_offset_yx": [-38.351, -44.944],
        "classes_read": False,
        "levels": levels,
        "level2_tiling": tiling(*refs),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache",
        type=Path,
        required=True,
        help="Directory for sha256-checked public objects",
    )
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Download missing support objects and metadata",
    )
    p.add_argument(
        "--output",
        type=Path,
        help="Write a new report instead of comparing to results/nine/support.json",
    )
    a = p.parse_args()
    report = support(a.cache, a.fetch)
    if a.output:
        with a.output.open("x") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    else:
        require(
            report == json.loads((ROOT / "support.json").read_bytes()),
            "Support report mismatch",
        )
    print(json.dumps(report["level2_tiling"]["counts"], indent=2))


if __name__ == "__main__":
    main()
