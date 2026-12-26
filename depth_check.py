# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "tifffile==2026.12.12", "imagecodecs==2026.11.11"]
# ///
# SPDX-License-Identifier: MIT
"""Unwrap a local TIFXYZ patch into signed CT layers, with explicit support masks.

Use trusted local exports in a common voxel coordinate frame. This is an
independent regular parameter-grid sampler, not VC3D pixel registration.
See DEPTH_CHECK.md for supported inputs, tests, limits and credits.
"""

import argparse
import hashlib
import itertools
import json
import math
import struct
import zlib
from pathlib import Path

import numpy as np
import tifffile as tif

MIB = 2**20
MAX_CONTROLS = 16_777_216
MAX_POSITIONS = 2_097_152
MAX_SAMPLES = 16_777_216
MAX_CT = 256 * MIB
COLORS = np.array(
    [[221, 227, 235], [112, 85, 142], [22, 112, 100], [217, 78, 43], [35, 83, 183]],
    dtype=np.uint8,
)


def need(ok, why):
    if not ok:
        raise ValueError(why)


def regular(path, limit):
    need(
        not path.is_symlink() and path.is_file() and 0 < path.stat().st_size <= limit,
        "Expected a local regular file within the documented size limit",
    )
    return path


def metadata(path, limit=MIB):
    def unique(pairs):
        need(len(dict(pairs)) == len(pairs), "Duplicate metadata key")
        return dict(pairs)

    data = json.loads(regular(path, limit).read_bytes(), object_pairs_hook=unique)
    need(type(data) is dict, "Expected a JSON object")
    return data


def plane(path, mask=False):
    with tif.TiffFile(regular(path, 128 * MIB)) as src:
        page = src.pages[0]
        need(
            len(src.pages) == 1
            and len(page.shape) == 2
            and page.samplesperpixel == 1
            and page.photometric == 1
            and page.tags.valueof("Orientation", 1) == 1,
            "Expected one top-left grayscale TIFF plane",
        )
        need(
            math.prod(page.shape) <= (4 * MAX_CONTROLS if mask else MAX_CONTROLS),
            "TIFF plane too large",
        )
        need(
            page.dtype.kind in ("bui" if mask else "f")
            and (page.dtype.itemsize <= 2 if mask else page.dtype.itemsize == 4),
            "Expected float32 XYZ or integer mask",
        )
        return page.asarray(maxworkers=1)


def component_ranges(ranges, width):
    """Validate Villa's half-open ranges of disconnected control columns."""
    need(isinstance(ranges, list), "Expected components as a list of column pairs")
    for pair in ranges:
        need(
            isinstance(pair, list)
            and len(pair) == 2
            and all(type(c) is int for c in pair)
            and 0 <= pair[0] < pair[1] <= width,
            "Each component must be [start, stop] within the grid, with stop excluded",
        )
    ordered = sorted(ranges)
    need(
        all(a[1] <= b[0] for a, b in itertools.pairwise(ordered)),
        "Overlapping component columns",
    )
    return [] if ordered == [[0, width]] else ordered


def read_grid(folder, *, with_components=False):
    """Read XYZ, optionally paired with the column ranges required by sample_grid."""
    folder = Path(folder)
    need(
        folder.is_dir() and not folder.is_symlink(),
        "Expected an exported TIFXYZ folder",
    )
    meta = metadata(folder / "meta.json")
    need(meta.get("format") == "tifxyz", "Expected format tifxyz")
    coord = meta.get("coordinates", {})
    need(
        isinstance(coord, dict)
        and type(coord.get("scale_factor", 1)) in (float, int)
        and coord.get("scale_factor", 1) == 1,
        "Export at native coordinate scale first",
    )
    planes = [plane(folder / (a + ".tif")) for a in "xyz"]
    h, w = planes[0].shape
    need(
        min(h, w) >= 2 and all(v.shape == (h, w) for v in planes),
        "Mismatched or too small XYZ arrays",
    )
    ranges = component_ranges(meta.get("components", []), w)
    need(
        with_components or not ranges,
        "Use read_grid(..., with_components=True), then pass components=ranges to sample_grid",
    )
    xyz = np.stack(planes, axis=-1)
    del planes
    ok = (np.isfinite(xyz) & (xyz >= 0)).all(axis=2)
    path = folder / "mask.tif"
    if path.exists() or path.is_symlink():
        mask = plane(path, True)
        mh, mw = mask.shape
        need(
            mh % h == mw % w == 0 and min(mh, mw) > 0,
            "Mask size must be integer multiples of the XYZ grid",
        )
        ok &= (mask != 0).reshape(h, mh // h, w, mw // w).all(axis=(1, 3))
    need(not np.any(xyz[ok] > 1e8), "Unreasonable voxel coordinate")
    xyz[~ok] = np.nan
    return (xyz, ranges) if with_components else xyz


def unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, length, out=np.full_like(v, np.nan), where=length > 1e-12)


def tangent(g, axis, cuts=None):
    p = np.swapaxes(g, axis, 0)
    before = np.full_like(p, np.nan)
    after = np.full_like(p, np.nan)
    before[1:] = p[:-1]
    after[:-1] = p[1:]
    if cuts is not None:
        # A cut has no right neighbor on its left side, and vice versa.
        before[1:][cuts] = np.nan
        after[:-1][cuts] = np.nan
    # A missing neighbor contributes the center for a one-sided difference.
    v = np.where(np.isfinite(after), after, p) - np.where(
        np.isfinite(before), before, p
    )
    return np.swapaxes(v, axis, 0)


def interpolate(grid, step, cuts=None):
    if step == 1:
        return grid
    # Separate the two axes. At knots, a zero-weight neighbor is irrelevant.
    for axis in (1, 0):
        a = grid.swapaxes(0, axis)
        res = np.empty(((len(a) - 1) * step + 1, *a.shape[1:]), dtype=np.float64)
        res[::step] = a
        for i in range(1, step):
            res[i::step] = ((step - i) * a[:-1] + i * a[1:]) / step
            if axis == 1 and cuts is not None:
                # Preserve both exact knots. Only the open interval is absent.
                res[i::step][cuts] = np.nan
        grid = res.swapaxes(0, axis)
    return grid


def sample_grid(xyz, subdivide=1, window=None, *, components=None):
    """Return position and unit normal at each selected grid location."""
    h, w = xyz.shape[:2]
    y, x, rows, cols = (0, 0, h, w) if window is None else window
    need(
        0 <= y
        and 0 <= x
        and rows >= 2
        and cols >= 2
        and y + rows <= h
        and x + cols <= w,
        "Window must fit the surface and include at least 2 by 2 controls",
    )
    need(1 <= subdivide <= 128, "Subdivide must be 1 to 128")
    size = ((rows - 1) * subdivide + 1) * ((cols - 1) * subdivide + 1)
    need(
        size <= MAX_POSITIONS,
        "Grid too large. Choose a smaller --window or --subdivide",
    )
    # Keep a one-control halo. Cutting out the window first changes edge normals.
    y0, x0 = max(0, y - 1), max(0, x - 1)
    g = xyz[y0 : y + rows + 1, x0 : x + cols + 1].astype(np.float64)
    cuts = None
    if components is not None:
        ranges = component_ranges(components, w)
        if ranges:
            # Use absolute control columns, including those in the tangent halo.
            owner = np.full(g.shape[1], -1, dtype=np.int32)
            for label, (start, stop) in enumerate(ranges):
                if stop > x0 and start < x0 + len(owner):
                    owner[max(0, start - x0) : stop - x0] = label
            g[:, owner < 0] = np.nan
            cuts = owner[1:] != owner[:-1]
    n = unit(np.cross(tangent(g, 1, cuts), tangent(g, 0)))
    n[~np.isfinite(g).all(-1)] = np.nan
    key = np.s_[y - y0 : y - y0 + rows, x - x0 : x - x0 + cols]
    inner = None if cuts is None else cuts[x - x0 : x - x0 + cols - 1]
    return interpolate(g[key], subdivide, inner), unit(
        interpolate(n[key], subdivide, inner)
    )


def triple(v, low):
    need(
        isinstance(v, (list, tuple))
        and len(v) == 3
        and all(type(i) is int and low <= i <= 100_000_000 for i in v),
        "Expected three bounded integer voxel coordinates or dimensions",
    )
    return list(v)


def zarr_info(path):
    spec = metadata(path)
    need(spec.get("zarr_format") == 2, "Expected a Zarr v2 .zarray")
    shape = triple(spec.get("shape"), 2)
    chunk = triple(spec.get("chunks"), 1)
    return spec, shape, chunk


def plan_shape(path):
    spec = metadata(path)
    if spec.get("zarr_format") == 2:
        return zarr_info(path)[1]
    need(
        spec.get("zarr_format") == 3 and spec.get("node_type") == "array",
        "Use an array header, not a group",
    )
    names = spec.get("dimension_names")
    need(names in (None, ["z", "y", "x"], ["Z", "Y", "X"]), "Expected level-zero ZYX")
    return triple(spec.get("shape"), 2)


def v3_spec(meta):
    """Recognize the level-zero PHerc0343 layout. No decoder needed for planning."""
    why = "Expected a PHerc0343-style uint8 Zarr v3 array with 1024³ shards and fast q1 64³ vc-delta3d blocks"
    need(type(meta) is dict, why)
    shape = meta.get("shape")
    need(
        type(shape) is list
        and len(shape) == 3
        and all(type(v) is int and 2 <= v <= 100_000_000 for v in shape),
        why,
    )
    need(
        meta.get("dimension_names") in (None, ["z", "y", "x"], ["Z", "Y", "X"])
        and meta.get("storage_transformers", []) == []
        and isinstance(meta.get("attributes", {}), dict),
        why,
    )
    # Compare JSON types too: booleans, fractions and integers are not interchangeable.
    expected = {
        "zarr_format": 3,
        "node_type": "array",
        "data_type": "uint8",
        "fill_value": 0,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1024] * 3}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
    }
    index_bytes = {"name": "bytes", "configuration": {"endian": "little"}}
    cfg = {
        "chunk_shape": [64] * 3,
        "index_location": "end",
        "index_codecs": [index_bytes, {"name": "crc32c"}],
        "codecs": [
            {"name": "bytes"},
            {"name": "vc-delta3d", "configuration": {"predictor": "fast", "quant": 1}},
        ],
    }
    expected["codecs"] = [{"name": "sharding_indexed", "configuration": cfg}]
    supplied = json.dumps({k: meta.get(k) for k in expected}, sort_keys=True)
    standard = json.dumps(expected, sort_keys=True)
    cfg["codecs"][0] = index_bytes
    need(supplied in (standard, json.dumps(expected, sort_keys=True)), why)
    return tuple(shape), (64, 64, 64), np.dtype("uint8")


def _v3_shard(folder, relative):
    """Missing shard or ancestor means no stored data. Broken links are errors."""
    import stat

    path = folder
    for name in relative.split("/"):
        path = path / name
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            return None
        need(not stat.S_ISLNK(mode), "Use direct shard paths without symlinks")
        need(
            stat.S_ISREG(mode) if path == folder / relative else stat.S_ISDIR(mode),
            "Invalid shard file or parent directory",
        )
    return path


def v3_read(folder, meta, keys):
    """Read only requested inner blocks. None means no stored payload, never a zero array."""
    import os

    shape, block, dtype = v3_spec(meta)
    folder = Path(folder).absolute()
    need(
        folder.is_dir() and not any(p.is_symlink() for p in (folder, *folder.parents)),
        "Use a local level directory without symlinks",
    )
    groups = {}
    for key in keys:
        need(
            isinstance(key, (tuple, list))
            and len(key) == 3
            and all(
                isinstance(i, (int, np.integer))
                and not isinstance(i, bool)
                and 0 <= int(i) * 64 < n
                for i, n in zip(key, shape)
            ),
            "Block outside array",
        )
        k = tuple(map(int, key))
        groups.setdefault(tuple(i // 16 for i in k), set()).add(k)
    need(
        sum(map(len, groups.values())) <= 1024,
        "Select at most 256 MiB of decoded v3 blocks",
    )
    records = []
    chunks = {}
    sentinel = (1 << 64) - 1
    index_size = 16**3 * 16 + 4
    for shard, wanted in sorted(groups.items()):
        name = "c/" + "/".join(map(str, shard))

        def record(kind, key=None, offset=None, data=None, *, path=name):
            item = {
                "kind": kind,
                "path": path,
                "offset": offset,
                "length": len(data) if data is not None else 0,
                "sha256": hashlib.sha256(data).hexdigest()
                if data is not None
                else None,
            }
            if key is not None:
                item["chunk_zyx"] = list(key)
            records.append(item)

        try:
            path = _v3_shard(folder, name)
            if path is None:
                for k in sorted(wanted):
                    chunks[k] = None
                    record("absent_shard", k)
                continue
            try:
                import google_crc32c
            except ImportError as exc:
                raise ValueError(
                    "For v3 shards install google-crc32c and vc-delta3d"
                ) from exc
            with path.open("rb", buffering=0) as f:
                st = os.fstat(f.fileno())
                start = st.st_size - index_size
                need(start >= 0, "Truncated shard index")
                f.seek(start)
                data = f.read(index_size)
                need(
                    len(data) == index_size
                    and google_crc32c.value(data[:-4])
                    == int.from_bytes(data[-4:], "little"),
                    "Bad shard index CRC32C",
                )
                record("index", offset=start, data=data)
                spans = []
                for pos, size in struct.iter_unpack("<QQ", data[:-4]):
                    if pos == size == sentinel:
                        continue
                    need(
                        0 < size <= 1_048_576 and pos + size <= start,
                        "Invalid shard offset or length",
                    )
                    spans.append((pos, pos + size))
                spans.sort()
                need(
                    all(a[1] <= b[0] for a, b in itertools.pairwise(spans)),
                    "Overlapping shard entries",
                )
                for k in sorted(wanted):
                    z, y, x = (i % 16 for i in k)
                    pos, size = struct.unpack_from(
                        "<QQ", data, 16 * (256 * z + 16 * y + x)
                    )
                    if pos == size == sentinel:
                        chunks[k] = None
                        record("absent_chunk", k)
                        continue
                    f.seek(pos)
                    payload = f.read(size)
                    # NCF1 starts with a little-endian header length and unsigned
                    # varints for X, Y, Z. A 64³ block has three single-byte 64s.
                    need(
                        len(payload) == size
                        and size >= 12
                        and payload[:4] == b"NCF1"
                        and payload[8:11] == bytes(block)
                        and 3 <= int.from_bytes(payload[4:8], "little") < size - 8,
                        "Expected a 64³ vc-delta3d NCF1 frame",
                    )
                    try:
                        from vc_delta3d import Delta3D
                    except ImportError as exc:
                        raise ValueError(
                            "For v3 shards install google-crc32c and vc-delta3d"
                        ) from exc
                    arr = np.empty(block, dtype=dtype)
                    try:
                        Delta3D().decode(payload, out=arr)
                    except (ValueError, RuntimeError, OverflowError) as exc:
                        raise ValueError("Failed to decode vc-delta3d block") from exc
                    chunks[k] = arr
                    record("payload", k, pos, payload)
                final = os.fstat(f.fileno())
                need(
                    (st.st_size, st.st_mtime_ns) == (final.st_size, final.st_mtime_ns),
                    "Shard changed during read",
                )
        except OSError as exc:
            raise ValueError("Could not read local shard " + name) from exc
    return chunks, records


def v2_spec(meta):
    """Read only scalar C-order chunks with an explicit, supported compressor."""
    shape = triple(meta.get("shape"), 2)
    chunk = triple(meta.get("chunks"), 1)
    need(
        meta.get("zarr_format") == 2
        and meta.get("order") == "C"
        and meta.get("dtype") in ("|u1", "<u2", ">u2")
        and meta.get("dimension_separator", ".") in (".", "/")
        and meta.get("filters") in (None, [])
        and "compressor" in meta,
        "Use a C-order uint8/uint16 Zarr v2 array without filters",
    )
    codec = meta["compressor"]
    need(
        codec is None
        or (type(codec) is dict and codec.get("id") in ("zlib", "gzip", "blosc")),
        "Unsupported Zarr v2 compression",
    )
    return tuple(shape), tuple(chunk), np.dtype(meta["dtype"])


def v2_decode(raw, codec, size):
    if codec is None:
        need(len(raw) == size, "Wrong raw chunk size, including edge padding")
        return raw
    if codec["id"] in ("zlib", "gzip"):
        try:
            dec = zlib.decompressobj(31 if codec["id"] == "gzip" else 15)
            decoded = dec.decompress(raw, size + 1)
        except zlib.error as error:
            raise ValueError("Damaged compressed chunk") from error
        need(
            len(decoded) == size
            and dec.eof
            and not dec.unused_data
            and not dec.unconsumed_tail,
            "Truncated, oversized or trailing compressed data",
        )
        return decoded
    need(
        len(raw) >= 16
        and struct.unpack_from("<I", raw, 4)[0] == size
        and struct.unpack_from("<I", raw, 12)[0] == len(raw),
        "Invalid Blosc chunk header",
    )
    try:
        from numcodecs import Blosc
    except ImportError as error:
        raise ValueError(
            "Blosc needs numcodecs. Add --with numcodecs==0.18.0 before the script name in uv run"
        ) from error
    # Constrain the output length before invoking the decoder.
    buf = np.empty(size, dtype=np.uint8)
    try:
        decoded = Blosc().decode(raw, out=buf)
    except (RuntimeError, ValueError, TypeError) as error:
        raise ValueError("Damaged Blosc chunk") from error
    need(decoded is buf and decoded.nbytes == size, "Wrong Blosc output")
    return buf


def v2_read(folder, meta, keys):
    _, chunk, dtype = v2_spec(meta)
    sep = meta.get("dimension_separator", ".")
    size = math.prod(chunk) * dtype.itemsize
    blocks = {}
    evidence = []
    for key in keys:
        name = sep.join(map(str, key))
        path = folder / name
        if sep == "/":
            for parent in (path.parent.parent, path.parent):
                need(
                    not parent.is_symlink()
                    and (not parent.exists() or parent.is_dir()),
                    "Invalid chunk directory",
                )
        need(not path.is_symlink(), "A chunk must not be a symlink")
        try:
            path.stat()
        except FileNotFoundError:
            blocks[key] = None
            continue
        try:
            initial = regular(path, size + MIB).stat()
            with path.open("rb") as stream:
                raw = stream.read(size + MIB + 1)
            final = path.stat()
            need(
                (initial.st_size, initial.st_ino, initial.st_mtime_ns)
                == (len(raw), final.st_ino, final.st_mtime_ns)
                and final.st_size == initial.st_size,
                "Chunk changed during the read",
            )
            data = v2_decode(raw, meta["compressor"], size)
            blocks[key] = np.frombuffer(data, dtype=dtype).reshape(chunk)
        except (ValueError, OSError) as error:
            raise ValueError(f"Cannot use Zarr chunk {name}. {error}") from error
        evidence.append(
            {
                "kind": "payload",
                "path": name,
                "chunk_zyx": list(key),
                "offset": 0,
                "length": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    return blocks, evidence


class LocalBlocks:
    """Resolve the union of positive-weight CT neighbors, then load it once."""

    def __init__(self, folder):
        self.folder = Path(folder).absolute()
        need(
            not any(q.is_symlink() for q in (self.folder, *self.folder.parents))
            and self.folder.is_dir(),
            "Give the local level-zero array directory",
        )
        headers = [
            self.folder / name
            for name in (".zarray", "zarr.json")
            if (self.folder / name).exists() or (self.folder / name).is_symlink()
        ]
        need(
            len(headers) == 1,
            "Select a single level-zero .zarray or zarr.json directory",
        )
        self.header = headers[0]
        raw = regular(self.header, MIB).read_bytes()
        self.meta = metadata(self.header)
        self.digest = hashlib.sha256(raw).hexdigest()
        self.check_header()
        self.version = 2 if self.header.name == ".zarray" else 3
        self.shape, self.chunk, self.dtype = (
            v2_spec if self.version == 2 else v3_spec
        )(self.meta)
        self.brick = math.prod(self.chunk) * self.dtype.itemsize
        need(self.brick <= 64 * MIB, "One block exceeds 64 MiB")
        self.count = tuple(
            (i + j - 1) // j for i, j in zip(self.shape, self.chunk, strict=True)
        )
        need(
            math.prod(self.count) < 2**63 - 1,
            "Too many logical blocks for 64-bit indexing",
        )
        self.keys = set()

    def check_header(self):
        need(
            hashlib.sha256(regular(self.header, MIB).read_bytes()).hexdigest()
            == self.digest,
            "Volume header changed during the run",
        )

    def key_id(self, indices):
        return np.ravel_multi_index((indices // self.chunk).T, self.count)

    def include(self, points):
        xyz = points[:, ::-1]
        low = np.floor(xyz).astype(np.int64)
        high = np.ceil(xyz).astype(np.int64)
        # Floor and ceil coincide at an integer, including an exact high face.
        crossed = low // self.chunk != high // self.chunk
        for corner in itertools.product(range(2), repeat=3):
            if any(corner):
                use = np.all(crossed | ~np.asarray(corner, dtype=bool), axis=1)
                if not np.any(use):
                    continue
                ids = self.key_id(np.where(corner, high[use], low[use]))
            else:
                ids = self.key_id(low)
            self.keys.update(np.unique(ids).tolist())
            need(
                len(self.keys) <= 32768,
                "Too many blocks. Use a smaller window or fewer offsets",
            )

    def load(self, keys_only, allow_missing, verify_against):
        self.ids = np.asarray(sorted(self.keys), dtype=np.int64)
        keys = [
            tuple(map(int, t))
            for t in zip(*np.unravel_index(self.ids, self.count), strict=True)
        ]
        record = {
            "zarr_format": self.version,
            "shape_zyx": list(self.shape),
            "chunk_shape_zyx": list(self.chunk),
            "header_sha256": self.digest,
            "required_zyx": [list(v) for v in keys],
            "requested_decoded_bytes": len(keys) * self.brick,
            "header_only": keys_only,
        }
        if keys_only:
            self.check_header()
            return record
        need(
            len(keys) * self.brick <= MAX_CT,
            "Requested blocks exceed 256 MiB decoded. Reduce --window or offsets, or use --keys-only",
        )
        blocks, evidence = (v2_read if self.version == 2 else v3_read)(
            self.folder, self.meta, keys
        )
        self.check_header()
        absent = [list(k) for k in keys if blocks[k] is None]
        if absent and not allow_missing:
            raise ValueError(
                f"Missing {len(absent)} of {len(keys)} required blocks. First ZYX {absent[0]}. Restore the data or explicitly pass --allow-missing for a masked partial result"
            )
        self.good = np.asarray([blocks[k] is not None for k in keys], dtype=bool)
        self.data = np.zeros((len(keys), *self.chunk), dtype=self.dtype)
        digests = {}
        for i, key in enumerate(keys):
            block = blocks.pop(key)
            if block is not None:
                self.data[i] = block
                digests["/".join(map(str, key))] = hashlib.sha256(
                    self.data[i].tobytes()
                ).hexdigest()
        if verify_against is not None:
            previous = metadata(Path(verify_against), 32 * MIB)
            need(
                previous.get("header_sha256") == self.digest
                and previous.get("required_zyx") == record["required_zyx"]
                and previous.get("decoded_sha256") == digests
                and previous.get("missing_zyx") == absent,
                "Block content, required keys, availability or header differ from the supplied reference",
            )
        record.update(
            missing_zyx=absent,
            decoded_sha256=digests,
            reads=evidence,
            bytes_read=sum(i["length"] or 0 for i in evidence),
            reference_checked=verify_against is not None,
        )
        return record

    def sample(self, points):
        # Use the same corner order as the contiguous-volume implementation.
        zyx = points[:, ::-1]
        low = np.floor(zyx).astype(np.int64)
        high = np.ceil(zyx).astype(np.int64)
        frac = zyx - low
        result = np.zeros(len(points))
        complete = np.ones(len(points), dtype=bool)
        for corner in itertools.product(range(2), repeat=3):
            pos = np.where(corner, high, low)
            ids = self.key_id(pos)
            slot = np.searchsorted(self.ids, ids)
            need(
                np.all(slot < len(self.ids)) and np.array_equal(self.ids[slot], ids),
                "Unexpected interpolation address",
            )
            complete &= self.good[slot]
            weight = np.prod(np.where(corner, frac, 1 - frac), axis=1)
            result += weight * self.data[(slot, *(pos % self.chunk).T)]
        result[~complete] = np.nan
        return result.astype(np.float32)


def raw_zarr(folder):
    spec, shape, chunk = zarr_info(folder / ".zarray")
    need(
        spec.get("dtype") in ("|u1", "<u2", ">u2")
        and spec.get("order") == "C"
        and "compressor" in spec
        and spec["compressor"] is None
        and spec.get("filters") in (None, []),
        "For rendering, use raw C-order v2 Zarr or export a local uint8/16 TIFF or NPY crop",
    )
    dtype = np.dtype(spec["dtype"])
    count = [(n + c - 1) // c for n, c in zip(shape, chunk)]
    length = math.prod(chunk) * dtype.itemsize
    need(
        length <= 64 * MIB
        and math.prod(count) <= 32768
        and math.prod(count) * length <= MAX_CT,
        "Export a smaller local Zarr crop",
    )
    sep = spec.get("dimension_separator", ".")
    need(sep in (".", "/"), "Unsupported Zarr separator")
    result = np.empty(shape, dtype=dtype)
    for index in itertools.product(*(range(i) for i in count)):
        path = folder / sep.join(map(str, index))
        if sep == "/":
            need(
                not path.parent.is_symlink() and not path.parent.parent.is_symlink(),
                "Unexpected chunk directory symlink",
            )
        raw = regular(path, length).read_bytes()
        need(
            len(raw) == length, "Expected a complete raw chunk, including edge padding"
        )
        block = np.frombuffer(raw, dtype=dtype).reshape(chunk)
        dst = result[tuple(slice(i * c, (i + 1) * c) for i, c in zip(index, chunk))]
        dst[:] = block[tuple(slice(k) for k in dst.shape)]
    return result


def check_ct(shape, dtype):
    need(
        len(shape) == 3
        and min(shape) >= 2
        and dtype.kind == "u"
        and dtype.itemsize in (1, 2)
        and math.prod(shape) * dtype.itemsize <= MAX_CT,
        "Expected a ZYX uint8 or uint16 crop up to 256 MiB",
    )


def read_ct(path):
    path = Path(path)
    need(not path.is_symlink(), "Use the CT path directly")
    if path.is_dir():
        return raw_zarr(path)
    regular(path, MAX_CT + 16 * MIB)
    if path.suffix.lower() == ".npy":
        ct = np.load(path, mmap_mode="r", allow_pickle=False)
        need(isinstance(ct, np.memmap), "Expected one numeric NPY array")
        check_ct(ct.shape, ct.dtype)
        return ct
    with tif.TiffFile(path) as src:
        page = src.pages[0]
        shape = (len(src.pages), *page.shape)
        check_ct(shape, page.dtype)
        need(
            all(
                p.shape == page.shape
                and p.dtype == page.dtype
                and p.photometric == 1
                and p.samplesperpixel == 1
                and p.tags.valueof("Orientation", 1) == 1
                for p in src.pages
            ),
            "Use a top-left grayscale CT stack in ascending Z order",
        )
        return np.stack([p.asarray(maxworkers=1) for p in src.pages])


def stencil(p, n, depth, origin, shape):
    xyz = p + depth * n
    f = np.floor(xyz)
    inside = ((xyz >= origin) & (xyz <= origin + shape - 1)).all(-1)
    return xyz, f, inside


def sample_ct(ct, points):
    """At an exact last center the outward corner has zero weight. XYZ coordinates meet ZYX storage here."""
    xyz = points[:, ::-1]
    low = np.floor(xyz).astype(np.int64)
    fraction = xyz - low
    values = np.zeros(len(low))
    for corner in itertools.product(range(2), repeat=3):
        weight = np.prod(np.where(corner, fraction, 1 - fraction), axis=1)
        values += (
            weight * ct[tuple(np.minimum(low + corner, np.asarray(ct.shape) - 1).T)]
        )
    return values.astype(np.float32)


def rgb_png(rgb):
    """Encode a plain RGB map. Never embed project metadata."""

    def block(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data))
        )

    h, w = rgb.shape[:2]
    lines = b"".join(b"\x00" + row.tobytes() for row in rgb)
    return (
        b"\x89PNG\r\n\x1a\n"
        + block(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + block(b"IDAT", zlib.compress(lines, 9))
        + block(b"IEND", b"")
    )


def write_stack(path, data):
    tif.imwrite(
        path,
        data,
        photometric="minisblack",
        metadata={"axes": "ZYX"},
        software=False,
        datetime=False,
    )


def run(
    surface,
    output,
    *,
    offsets=(-6, 0, 6),
    subdivide=1,
    window=None,
    ct=None,
    shape_zyx=None,
    origin_xyz=(0, 0, 0),
    zarray=None,
    store=None,
    keys_only=False,
    allow_missing=False,
    verify_against=None,
    _example=False,
):
    """Plan a crop or unwrap local CT. Output must be a new directory."""
    surface = Path(surface)
    output = Path(output)
    need(
        not output.is_symlink() and not output.exists() and output.parent.is_dir(),
        "Use a new output directory with an existing parent",
    )
    need(
        sum(i is not None for i in [ct, shape_zyx, zarray, store]) == 1,
        "Specify one CT source or shape",
    )
    need(
        type(subdivide) is int and 1 <= subdivide <= 128,
        "Subdivide must be an integer from 1 to 128",
    )
    need(
        1 <= len(offsets) <= 129
        and all(math.isfinite(x) and abs(x) <= 10000 for x in offsets),
        "Use 1 to 129 finite offsets within ±10000 voxels",
    )
    offsets = list(map(float, offsets))
    need(len(set(offsets)) == len(offsets), "Duplicate offsets")
    origin = np.array(triple(origin_xyz, -100_000_000))
    need(
        store is not None
        or not (keys_only or allow_missing or verify_against is not None),
        "Block options require --store",
    )
    need(
        not keys_only or (not allow_missing and verify_against is None),
        "A keys-only plan cannot test local availability",
    )
    volume = None
    source = None
    chunks = None
    if store is not None:
        source = LocalBlocks(store)
        shape_zyx = source.shape
    if ct is not None:
        volume = read_ct(ct)
        shape_zyx = volume.shape
    if zarray is not None:
        shape_zyx = plan_shape(Path(zarray))
    shape = np.array(triple(shape_zyx, 2)[::-1])
    xyz, components = read_grid(surface, with_components=True)
    grid_shape = list(xyz.shape[:2])
    if window is None:
        window = [0, 0, *grid_shape]
    need(
        len(window) == 4 and all(type(v) is int for v in window),
        "Window needs four integers",
    )
    p, n = sample_grid(xyz, subdivide, window, components=components)
    del xyz
    h, w = p.shape[:2]
    need(
        h * w * len(offsets) <= MAX_SAMPLES,
        "Too many samples. Reduce the window, subdivisions or number of depths",
    )
    present = np.isfinite(p).all(-1)
    valid = present & np.isfinite(n).all(-1)
    checked = int(valid.sum())
    need(checked > 0, "No usable normals in selected grid")
    state = np.empty((len(offsets), h, w), np.uint8)
    render = volume is not None or (source is not None and not keys_only)
    stack = np.full(state.shape, np.nan, np.float32) if render else None
    layers = []
    low = np.full(3, np.inf)
    high = -low
    for k, depth in enumerate(offsets):
        where, f, inside = stencil(p, n, depth, origin, shape)
        low = np.minimum(low, f[valid].min(0))
        high = np.maximum(high, np.ceil(where[valid].max(0)) + 1)
        outside = valid & ~inside
        state[k] = np.select([~present, ~valid, outside], [0, 1, 3], default=2)
        count = int(outside.sum())
        rc = [int(i) for i in divmod(int(outside.argmax()), w)] if count else None
        layers.append(
            {"offset": depth, "checked": checked, "outside": count, "first_rc": rc}
        )
        if source is not None:
            indices = np.flatnonzero(inside.ravel())
            for start in range(0, len(indices), 65536):
                ids = indices[start : start + 65536]
                source.include(where.reshape(-1, 3)[ids] - origin)
        if volume is not None:
            # Limit temporary allocations on wide grids.
            indices = np.flatnonzero(inside.ravel())
            for start in range(0, len(indices), 65536):
                ids = indices[start : start + 65536]
                stack[k].flat[ids] = sample_ct(
                    volume, where.reshape(-1, 3)[ids] - origin
                )
    if source is not None:
        chunks = source.load(keys_only, allow_missing, verify_against)
        if render:
            for k, depth in enumerate(offsets):
                # Recompute coordinates so only one plane of positions is resident.
                indices = np.flatnonzero((state[k] == 2).ravel())
                for start in range(0, len(indices), 65536):
                    ids = indices[start : start + 65536]
                    points = (
                        p.reshape(-1, 3)[ids] + depth * n.reshape(-1, 3)[ids] - origin
                    )
                    values = source.sample(points)
                    stack[k].flat[ids] = values
                    state[k].flat[ids[~np.isfinite(values)]] = 4
                layers[k]["unavailable"] = int((state[k] == 4).sum())
    low = low.astype(np.int64)
    high = high.astype(np.int64)
    overview = state.max(0)
    vertices = {
        "total": h * w,
        "missing": int((~present).sum()),
        "no_normal": int((present & ~valid).sum()),
        "checked": checked,
        "outside_any": int((state == 3).any(0).sum()),
    }
    report = {
        "grid_yx": [h, w],
        "controls_yx": grid_shape,
        "window_rc_hw": list(window),
        "shape_zyx": shape[::-1].tolist(),
        "origin_xyz": origin.tolist(),
        "vertices": vertices,
        "layers": layers,
        "subdivide": subdivide,
        "required_box_xyz": [low.tolist(), high.tolist()],
        "grow_low_xyz": np.maximum(0, origin - low).tolist(),
        "grow_high_xyz": np.maximum(0, high - (origin + shape)).tolist(),
        "padding": 0,
        "units": "voxels",
        "rendered": render,
        "status_codes": {"missing": 0, "no_normal": 1, "inside": 2, "outside": 3},
    }
    if components:
        report["components"] = components
    if chunks is not None:
        report["status_codes"]["unavailable"] = 4
        report["store"] = {
            "version": source.version,
            "keys_only": keys_only,
            "required": len(chunks["required_zyx"]),
            "unavailable_any": int((overview == 4).sum()) if render else None,
            "unavailable_samples": int((state == 4).sum()) if render else None,
            "outside_only": int((overview == 3).sum()),
            "missing_zyx": chunks.get("missing_zyx"),
            "bytes_read": chunks.get("bytes_read"),
            "decoded_bytes": chunks["requested_decoded_bytes"],
            "reference_checked": chunks.get("reference_checked", False),
        }
    image = rgb_png(COLORS[overview])
    preview = None
    if stack is not None and np.isfinite(stack).any():
        # Prefer the affected layer. Keep the final depth across both demo passes.
        k = max(
            (i for i in range(len(layers)) if np.isfinite(stack[i]).any()),
            key=lambda i: (layers[i].get("unavailable", 0), layers[i]["outside"], i),
        )
        ok = state[k] == 2
        values = stack[k][ok].astype(np.float64)
        a, b = np.percentile(values, [1, 99])
        if b <= a:
            a, b = values.min(), values.max()
        if b <= a:
            a, b = a - 0.5, b + 0.5
        if _example:
            a, b = 67.0, 148.0
            report["example"] = "PHerc0343P"
        palette = COLORS[state[k]]
        palette[ok] = np.rint(np.clip((values - a) / (b - a), 0, 1) * 255).astype(
            np.uint8
        )[:, None]
        preview = rgb_png(palette)
        report["preview"] = {
            "offset": offsets[k],
            "index": k,
            "low": float(a),
            "high": float(b),
        }
    page = html_report(report, image, preview)
    # Never add output to a source directory, even by an alias.
    dest = output.resolve()
    for base in (surface, ct, zarray, store):
        if base is None:
            continue
        src = Path(base).resolve()
        if (
            src.is_file()
            and zarray is not None
            and base == zarray
            and src.name in (".zarray", "zarr.json")
        ):
            src = src.parent
        need(src not in dest.parents, "Write outside the source folders")
    output.mkdir()
    (output / "grid.png").write_bytes(image)
    if preview is not None:
        (output / "preview.png").write_bytes(preview)
    write_stack(output / "status.tif", state)
    if stack is not None:
        write_stack(output / "depth.tif", stack)
        write_stack(output / "valid.tif", (state == 2).astype(np.uint8))
    (output / "report.html").write_text(page, encoding="utf-8")
    names = ["report.html", "grid.png", "status.tif"]
    if chunks is not None:
        (output / "chunks.json").write_text(
            json.dumps(chunks, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        names.append("chunks.json")
    if stack is not None:
        names.extend(["depth.tif", "valid.tif"])
    if preview is not None:
        names.append("preview.png")
    report["sha256"] = {
        k: hashlib.sha256((output / k).read_bytes()).hexdigest() for k in names
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def demo(archive, output):
    """Replay a known edit twice, reading only data from the pinned sample ZIP."""
    import tempfile
    import zipfile

    pin = "731d5d52b2db3f5094cab7386b7f7dafadd578d337ce55834337c83761b47ef9"
    full_pin = "dc77083675b5e7f7ec1da88425366d6d17f060e3ebe391c3365b4facd311bf6b"
    archive = regular(Path(archive), 20 * MIB)
    data = archive.read_bytes()
    need(
        hashlib.sha256(data).hexdigest() == pin,
        "Use the unchanged v2.29.0 PHerc0343P-rescue.zip",
    )
    import io

    output = Path(output)
    need(
        not output.exists() and not output.is_symlink() and output.parent.is_dir(),
        "Choose a new output directory",
    )
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(io.BytesIO(data)) as kit:
        base = Path(tmp)
        surface = base / "directed.tifxyz"
        crop = base / "ct.zarr"
        surface.mkdir()
        crop.mkdir()
        for name in ("meta.json", "x.tif", "y.tif", "z.tif"):
            (surface / name).write_bytes(kit.read("directed.tifxyz/" + name))
        for name in [".zarray"] + [
            ".".join(map(str, key))
            for key in itertools.product(range(6), range(2), range(6))
        ]:
            (crop / name).write_bytes(kit.read("project/ct.zarr/" + name))
        small = read_ct(crop)
        sides = [
            np.frombuffer(kit.read(f"context/{label}.u8"), np.uint8).reshape(
                384, -1, 384
            )
            for label in ("lo", "hi")
        ]
        whole = np.concatenate([sides[0], small, sides[1]], axis=1)
        need(
            hashlib.sha256(whole.tobytes()).hexdigest() == full_pin,
            "Unexpected source CT",
        )
        read_grid(surface)
        output.mkdir()
        # Freeze the grid. The second pass changes only the CT extent and origin.
        args = {"offsets": [-23.4, 0, 23.4], "subdivide": 78, "_example": True}
        first = run(surface, output / "tight", ct=crop, **args)
        need(
            first["grow_low_xyz"] == [0, 3, 0] and first["grow_high_xyz"] == [0, 0, 0],
            "Unexpected geometry",
        )
        wide = base / "wide.npy"
        np.save(wide, whole[:, 15:114, :], allow_pickle=False)
        second = run(surface, output / "wider", ct=wide, origin_xyz=[0, -3, 0], **args)
        before, after = [
            tif.imread(output / key / "depth.tif") for key in ("tight", "wider")
        ]
        valid = np.isfinite(before)
        need(
            int((~valid).sum()) == 574
            and np.isfinite(after).all()
            and np.array_equal(after[valid], before[valid]),
            "Unexpected CT agreement",
        )
        summary = {
            "source_archive_sha256": pin,
            "wider_ct_origin_xyz": [0, -3, 0],
            "wider_ct_shape_zyx": [384, 99, 384],
            "unchanged": int(valid.sum()),
            "recovered": int((~valid).sum()),
            "outside_after": second["vertices"]["outside_any"],
        }
        (output / "comparison.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        return summary


def html_report(report: dict, grid_png: bytes, preview_png: bytes | None = None) -> str:
    """Make a self-contained local report using only the numerical summary and map."""
    from base64 import b64encode

    def xyz(a):
        return ", ".join(str(int(v)) for v in a)

    def count(n):
        return f"{int(n):,}"

    def offset(x):
        v = float(x)
        return "0" if not v else f"{v:+.0f}" if v.is_integer() else f"{v:+}"

    v = report["vertices"]
    layers = report["layers"]
    n, outside = int(v["checked"]), int(v["outside_any"])
    skipped = int(v["missing"]) + int(v["no_normal"])
    rows, cols = map(int, report["grid_yx"])
    steps = int(report.get("subdivide", 1))
    mode = (
        "Stored control positions only."
        if steps == 1
        else f"Each interval between stored controls has {steps} bilinear subdivisions."
    )
    mode += " " + ("Positions include the outer endpoints. " if steps > 1 else "")
    if skipped:
        mode += f"{count(skipped)} {'position' if skipped == 1 else 'positions'} could not be checked."
    if report.get("components"):
        mode += " Component boundaries stop interpolation and normal estimation across pieces. Missing positions include gaps between pieces and unlisted columns."
    kind = "control" if steps == 1 else "grid"
    noun = "position" if n == 1 else "positions"
    if outside:
        title = f"{count(outside)} of {count(n)} checked {kind} {noun} {'needs' if outside == 1 else 'need'} more CT"
        if n == 1:
            title = "The checked position needs more CT"
        worst = max(layers, key=lambda item: item["outside"])
        r, c = map(int, worst["first_rc"])
        detail = (
            f"Most affected offset <b>{offset(worst['offset'])} voxels</b>. "
            f"{count(worst['outside'])} outside, starting at row {r}, column {c}."
        )
    else:
        title = (
            f"All {count(n)} checked {kind} positions fit"
            if n > 1
            else f"The checked {kind} position fits"
        )
        detail = "Every tested offset at those positions has the required interpolation neighbors."
    lo = list(map(int, report["origin_xyz"]))
    size = list(map(int, report["shape_zyx"][::-1]))
    low = list(map(int, report["grow_low_xyz"]))
    high = list(map(int, report["grow_high_xyz"]))
    need_lo, need_hi = report["required_box_xyz"]
    start = [lo[i] - low[i] for i in range(3)]
    shape = [size[i] + low[i] + high[i] for i in range(3)]
    growth = [
        f"{'low' if side == 0 else 'high'} {axis} by {d} {'voxel' if d == 1 else 'voxels'}"
        for i, axis in enumerate("XYZ")
        for side, d in enumerate((low[i], high[i]))
        if d
    ]
    if growth:
        action = "Extend " + ", ".join(growth) + "."
        advice = (
            "If those source voxels exist, enlarge the crop and keep the surface fixed in the scan. "
            "If needed, try fewer offsets and recheck."
        )
    else:
        action = "Keep the current crop."
        advice = "Recheck after changing the surface, sampling grid or offsets."
    box_rows = "".join(
        f"<tr><th scope='row'>{axis}</th><td>[{lo[i]}, {lo[i] + size[i]})</td>"
        f"<td>[{int(need_lo[i])}, {int(need_hi[i])})</td><td>{low[i]}</td><td>{high[i]}</td></tr>"
        for i, axis in enumerate("XYZ")
    )
    table = []
    for layer in layers:
        flagged = int(layer["outside"])
        first = xyz(layer["first_rc"]) if flagged else "—"
        style = ' class="flag"' if flagged else ""
        table.append(
            f"<tr{style}><th scope='row'>{offset(layer['offset'])}</th>"
            f"<td>{count(layer['checked'])}</td><td><b>{count(flagged)}</b></td><td>{first}</td></tr>"
        )
    legend = "".join(
        f'<li><i style="background:{color}"></i>{label}<b>{count(num)}</b></li>'
        for color, label, num in (
            ("#D94E2B", "Outside at any offset", outside),
            ("#167064", "Inside at every offset", n - outside),
            ("#DDE3EB", "Missing", v["missing"]),
            ("#70558E", "No normal", v["no_normal"]),
        )
    )
    w, h = (int.from_bytes(grid_png[k : k + 4], "big") for k in (16, 20))
    image = b64encode(grid_png).decode("ascii")
    zoom = (
        '<input id="zoom" type="checkbox"><label for="zoom">Show saved map size</label>'
        if max(w, h) > 260
        else ""
    )
    note = (
        "The map groups positions. Orange takes priority."
        if w < cols or h < rows
        else "Each map pixel represents one grid position."
    )
    files = (
        "<b>Rendered files</b> &nbsp; <code>depth.tif</code> is a float32 stack with NaN at unsupported samples. "
        "<code>valid.tif</code> is the matching mask."
        if report.get("rendered", False)
        else "<b>Geometry only</b> &nbsp; Supply <code>--ct</code> to render from a matching local volume."
    )
    photo = ""
    if report.get("rendered") and preview_png and report.get("preview"):
        preview = report["preview"]
        idx = int(preview["index"])
        label = offset(preview["offset"])
        a, b = (float(preview[k]) for k in ("low", "high"))
        contrast = f"{a:g} to {b:g}" if f"{a:g}" != f"{b:g}" else f"{a} to {b}"
        pixels = b64encode(preview_png).decode("ascii")
        true_size = (
            '<input id="native" type="checkbox"><label for="native">Show one pixel per position</label>'
            if max(rows, cols) > 260
            else ""
        )
        photo = f"""<figure>
<div class="bar"><h2>CT preview</h2><span>{label} voxels</span></div>
{true_size}<div id="photo" tabindex="0"><img src="data:image/png;base64,{pixels}" alt="Rectified CT at offset {label} voxels."></div>
<figcaption>Layer {idx + 1} of {len(layers)}. Gray shows valid samples. Orange marks positions outside the crop on this layer. Other colors follow the map.</figcaption>
<p class="note">The display stretches gray from {contrast}. The TIFF retains the original CT units.</p></figure>"""
    extra = ""
    if "store" in report:
        st = report["store"]
        want = int(st["required"])
        unavailable = int(st["unavailable_any"] or 0)
        out_only = int(st["outside_only"])
        if st["keys_only"]:
            files = "<b>Header only</b> &nbsp; No block data or local availability checked. Remove <code>--keys-only</code> to read the CT."
            headline = f"{count(want)} required blocks"
            body = f"Together they would decode to {count(st['decoded_bytes'])} bytes. This is not a download estimate."
        else:
            missing = st["missing_zyx"]
            headline = (
                f"{count(want - len(missing))} of {count(want)} required blocks present"
            )
            body = f"Read {count(st['bytes_read'])} bytes of payloads and indexes from local storage."
            if st["reference_checked"]:
                body += " Decoded blocks and header matched the supplied reference."
            if unavailable:
                title = f"{count(st['unavailable_samples'])} samples lack stored CT"
                detail = f"Missing blocks affect {count(unavailable)} of {count(n)} checked positions. Separately, {count(outside)} positions extend outside the array."
                action = "Check the missing blocks before interpreting the strip."
                advice = "Only stored values contribute. Blue marks unavailable data, which may be intentionally sparse. Obtain the missing blocks if they exist and rerun into a new folder."
                if growth:
                    advice += " Also check the crop bounds below."
                legend = "".join(
                    f'<li><i style="background:{color}"></i>{label}<b>{count(num)}</b></li>'
                    for color, label, num in (
                        ("#2353B7", "Unavailable at any offset", unavailable),
                        ("#D94E2B", "Outside only", out_only),
                        ("#167064", "Supported throughout", n - unavailable - out_only),
                        ("#DDE3EB", "Missing geometry", v["missing"]),
                        ("#70558E", "No normal", v["no_normal"]),
                    )
                )
                body += (
                    " First missing block in ZYX order <b>"
                    + xyz(missing[0])
                    + "</b>. Blue takes priority over orange on the combined map."
                )
                body += "<br>Missing samples by offset &nbsp; " + " · ".join(
                    f"{offset(i['offset'])} ({count(i['unavailable'])})" for i in layers
                )
        extra = f'<section class="box"><h2>{headline}</h2><p>{body}</p><p>See <code>chunks.json</code> for the exact ZYX list. The table below counts geometric bounds only.</p></section>'
    css = """
:root{color-scheme:light;--ink:#132f33;--soft:#415c61;--green:#086356;--line:#cbd8d4;--hot:#a13619}
*{box-sizing:border-box}
body{margin:0;background:#f8f8f3;color:var(--ink);font:16px/1.48 system-ui,sans-serif;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main{max-width:1060px;margin:auto;padding:24px}
header,.bar,li{display:flex;align-items:center;justify-content:space-between;gap:8px}
header{padding-bottom:14px;border-bottom:1px solid var(--line);color:var(--green);font-size:14px;font-weight:650}
a{color:var(--green);text-underline-offset:3px}
h1,h2,h3,p,ul,figure{margin:0}
h1{font:500 clamp(32px,4vw,44px)/1.12 Georgia,serif;letter-spacing:-.032em;margin:24px 0 10px}
h2{font-size:20px;line-height:1.24}
h3{font-size:18px;line-height:1.35}
p{margin-top:8px;color:var(--soft)}
.call{padding:15px 19px;background:#e2f0e9;border-left:5px solid var(--green);border-radius:4px 10px 10px 4px;margin:18px 0}
.call p{color:var(--ink);margin-top:4px}
.call.warn{background:#fcebdc;border-color:#d94e2b}
.warn h3,.flag b{color:var(--hot)}
.cols{display:grid;grid-template-columns:minmax(290px,2fr) minmax(0,3fr);gap:18px;align-items:start}
.pair,.pair+.cols{grid-template-columns:repeat(2,minmax(0,1fr))}.pair{margin-bottom:16px}.pair+.cols #offsets{margin:0}
.box,figure{padding:19px;background:#fff;border:1px solid var(--line);border-radius:11px;min-width:0}
.bar span{color:var(--green);font-size:14px;font-weight:600;text-align:right}
#map,#photo{margin:14px 0 9px;max-height:340px;overflow:auto;line-height:0;background:#f1f4f1;border:1px solid #e6ebe7}
img{display:block;margin:auto;width:100%;height:auto;max-height:284px;object-fit:contain;image-rendering:pixelated}
#zoom,#native{margin:12px 7px 0 0;accent-color:var(--green)}
label{font-size:14px;cursor:pointer}
#zoom:checked~#map img,#native:checked~#photo img{width:auto;max-height:none}
ul{padding:0;list-style:none;margin-top:12px}
li{gap:9px;font-size:14px;margin-top:6px}
li b{margin-left:auto}
li i{width:14px;height:14px;flex:none;border-radius:3px}
small,figcaption,footer,.note{display:block;color:var(--soft);font-size:14px}
table{width:100%;border-collapse:collapse;font-size:15px;margin:12px 0;text-align:right}
th,td{padding:8px 4px;border-bottom:1px solid #dae4e1}
th:first-child{text-align:left;padding-left:0}
th:last-child,td:last-child{padding-right:0}
thead th{font-size:13px;vertical-align:bottom;font-weight:600;color:var(--soft)}
tbody tr.flag{background:#fff5ea}
dl{display:grid;grid-template-columns:auto 1fr;gap:5px 12px;margin:13px 0 0}
dt{color:var(--soft)}
dd{text-align:right;margin:0;font-weight:650}
#offsets{margin-top:16px;scroll-margin:15px}
#offsets table{margin-bottom:0}
#offsets thead{background:white;position:sticky;top:0}
.files{border-top:1px solid var(--line);padding-top:14px;margin-top:15px;font-size:15px}
code{color:var(--ink);font-size:.95em}
footer{border-top:1px solid var(--line);margin-top:20px;padding-top:13px}
@media(max-width:780px){
main{padding:16px;max-width:610px}.cols,.pair+.cols{grid-template-columns:minmax(0,1fr);gap:13px}
h1{font-size:34px}.box,figure{padding:15px}header{font-size:13px}#map img,#photo img{max-height:280px}
}
@media(max-width:450px){
body{font-size:15px}main{padding:12px}h1{font-size:30px;margin-top:18px}header{font-size:12px}
.call{padding:12px;margin:15px 0}.box,figure{padding:13px}
table{font-size:13px;table-layout:fixed}thead th{font-size:12px}th,td{padding:7px 2px}
.bounds th:first-child{width:12%}.bounds th:nth-child(2),.bounds th:nth-child(3){width:29%}
.bounds th:nth-child(4),.bounds th:last-child{width:15%}
#offsets th:first-child{width:20%}#offsets th:nth-child(2){width:27%}#offsets th:nth-child(3){width:28%}
dl{font-size:14px}h2{font-size:18px}h3{font-size:17px}
}
@media(max-width:345px){#offsets table{font-size:12px}}
"""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>CT depth check · TIFXYZ</title><style>{css}</style></head><body><main>
<header><span>TIFXYZ &nbsp; / &nbsp; CT depth check</span><a href="#offsets">By offset ↓</a></header>
<h1>{title}</h1><p>{detail}</p><p>{mode}</p>
<section class="call{" warn" if growth or report.get("store", {}).get("unavailable_any") else ""}"><h3>{action}</h3><p>{advice}</p></section>
{extra}<div class="cols{" pair" if photo else ""}">
{photo}<figure><div class="bar"><h2>Sample grid</h2><span>{count(rows)} × {count(cols)}</span></div>
{zoom}<div id="map" tabindex="0"><img src="data:image/png;base64,{image}" alt="Grid by position. {count(outside)} outside at one or more offsets."></div>
<figcaption>Row 0, column 0 is at the top left. {note}</figcaption><ul>{legend}</ul></figure>
{'</div><div class="cols">' if photo else "<div>"}
<section class="box"><h2>Crop bounds in voxels</h2>
<p class="note">Ranges include the first index and exclude the last. Required ranges cover all voxel centers with nonzero interpolation weight.</p>
<table class="bounds"><thead><tr><th>Axis</th><th>Current</th><th>Required</th><th>Add low</th><th>Add high</th></tr></thead><tbody>{box_rows}</tbody></table>
<dl><dt>Proposed origin XYZ</dt><dd>{xyz(start)}</dd><dt>Proposed size ZYX</dt><dd>{xyz(shape[::-1])}</dd></dl>
<p class="files">{files}</p></section>
<section id="offsets" class="box"><div class="bar"><h2>By offset</h2><span>{len(layers)} {"layer" if len(layers) == 1 else "layers"}</span></div>
<p class="note">A position can fall outside at several offsets. Row and column refer to the sample grid.</p>
<table><thead><tr><th>Offset<br>in voxels</th><th>Checked</th><th>Outside</th><th>First outside<br>row, column</th></tr></thead>
<tbody>{"".join(table)}</tbody></table></section>
</div></div>
<footer>{"PHerc0343P 20260304131111, Vesuvius Challenge and contributors. Edited surface and rectified CT samples, CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/). Prepared with OpenAI Codex. " if report.get("example") else ""}This check covers the requested grid and offsets only. It does not certify native renderer pixels, other settings, ink or CT availability. No crop or surface was changed. The HTML can contain CT and geometry. Keep it private unless you have permission to share it.</footer>
</main></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "surface",
        nargs="?",
        type=Path,
        help="exported folder containing meta.json and x/y/z.tif",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new directory outside the surface and volume",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--example-zip",
        type=Path,
        help="replay two crops directly from the pinned PHerc0343P rescue ZIP",
    )
    group.add_argument(
        "--shape-zyx",
        type=int,
        nargs=3,
        metavar=("Z", "Y", "X"),
        help="plan only, CT dimensions in voxels",
    )
    group.add_argument(
        "--zarray",
        type=Path,
        help="plan only, local level-zero v2 .zarray or v3 zarr.json in ZYX",
    )
    group.add_argument(
        "--ct",
        type=Path,
        help="render from local ZYX NPY, grayscale TIFF stack or raw v2 Zarr crop",
    )
    group.add_argument(
        "--store",
        type=Path,
        help="selectively render from a local ZYX Zarr array, no network or implicit fill",
    )
    parser.add_argument(
        "--keys-only",
        action="store_true",
        help="with --store, list required ZYX blocks from the header alone",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="with --store, mask absent blocks with NaN and status 4",
    )
    parser.add_argument(
        "--verify-against",
        type=Path,
        help="with --store, compare requested keys, header and decoded data to trusted chunks.json",
    )
    parser.add_argument(
        "--origin-xyz",
        nargs=3,
        type=int,
        default=[0, 0, 0],
        metavar=("X", "Y", "Z"),
        help="voxel coordinates of CT[0,0,0] in the export frame",
    )
    parser.add_argument(
        "--offsets",
        nargs="+",
        type=float,
        default=[-6, 0, 6],
        help="signed distances in isotropic voxels, in output order (default -6 0 6)",
    )
    parser.add_argument(
        "--subdivide",
        type=int,
        default=1,
        help="equal intervals per control gap, default 1, max 128",
    )
    parser.add_argument(
        "--window",
        type=int,
        nargs=4,
        metavar=("ROW", "COL", "HEIGHT", "WIDTH"),
        help="zero-based control rectangle, includes edge controls",
    )
    args = parser.parse_args()
    example = vars(args).pop("example_zip")
    try:
        if example is not None:
            need(
                args.surface is None
                and args.offsets == [-6, 0, 6]
                and args.subdivide == 1
                and not args.window
                and args.origin_xyz == [0, 0, 0]
                and not args.keys_only
                and not args.allow_missing
                and args.verify_against is None,
                "The example uses a fixed surface, grid and offsets",
            )
            result = demo(example, args.output)
            print(
                f"Recovered {result['recovered']} samples. All {result['unchanged']} other samples stayed identical."
            )
            print(
                "Open tight/report.html and wider/report.html. Compare the same layer at the right edge."
            )
            return
        need(args.surface is not None, "Supply an exported TIFXYZ surface folder")
        report = run(**vars(args))
    except (
        ValueError,
        OSError,
        TypeError,
        KeyError,
        RuntimeError,
        OverflowError,
        IndexError,
    ) as e:
        parser.error(str(e))
    v = report["vertices"]
    if "store" in report:
        st = report["store"]
        print(f"{st['required']} required blocks. See chunks.json for ZYX indices.")
        if st["keys_only"]:
            print("Header only. Local availability was not checked.")
        else:
            print(
                f"{len(st['missing_zyx'])} absent blocks. {st['unavailable_samples']} unavailable samples."
            )
    print(
        f"{v['outside_any']} of {v['checked']} checked positions extend outside the volume at one or more offsets."
    )
    print(
        f"{v['missing']} missing positions and {v['no_normal']} undefined normals skipped."
    )
    print("Required XYZ box [start, stop)", *report["required_box_xyz"])
    print("Open report.html for the map. Read report.json for exact bounds and hashes.")


if __name__ == "__main__":
    main()
