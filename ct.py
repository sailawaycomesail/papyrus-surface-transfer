"""Anonymous, read-only window access to the sponsor's v0.3.2 VCD3D Zarr arrays."""

from __future__ import annotations

import functools
import itertools
import json
import os
import struct
import tempfile
import threading
from pathlib import Path

import google_crc32c
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from vc_delta3d import Delta3D

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
CACHE = Path(
    os.environ.get(
        "SCROLL_CACHE", Path(__file__).resolve().parents[1] / "work" / "scroll-cache"
    )
)
_LOCAL = threading.local()


def fetch(key, byte_range=None, *, sparse=False):
    """Store only the requested byte range. Never accept a whole shard instead."""
    if Path(key).is_absolute() or ".." in Path(key).parts:
        raise ValueError("Expected a relative S3 object path")
    suffix = "" if byte_range is None else "." + byte_range
    path = CACHE / (key + suffix)
    if path.is_file():
        return path.read_bytes()
    if not hasattr(_LOCAL, "session"):
        _LOCAL.session = requests.Session()
        retries = Retry(
            total=4, backoff_factor=0.4, status_forcelist=(429, 500, 502, 503, 504)
        )
        _LOCAL.session.mount("https://", HTTPAdapter(max_retries=retries))
    headers = {} if byte_range is None else {"Range": "bytes=" + byte_range}
    with _LOCAL.session.get(
        BASE + key, headers=headers, timeout=(8, 40), stream=True
    ) as r:
        if r.status_code == 404 and sparse:
            data = b""
        else:
            r.raise_for_status()
            if byte_range is not None:
                if r.status_code != 206:
                    raise OSError("Server ignored a range request for " + key)
                returned, full = (
                    r.headers["Content-Range"].removeprefix("bytes ").split("/")
                )
                expected = byte_range
                if expected.startswith("-"):
                    expected = f"{int(full) + int(expected)}-{int(full) - 1}"
                if returned != expected:
                    raise OSError(f"Wrong resource range: {returned} vs {expected}")
            if int(r.headers.get("Content-Length", 0)) > 10_000_000:
                raise OSError("Unexpectedly large read: " + key)
            data = r.content
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    os.replace(f.name, path)
    return data


@functools.lru_cache
def catalog():
    """Pinned subset of the open catalog for these six scans."""
    return json.loads(Path(__file__).with_name("volumes.json").read_text())


class Volume:
    """Only supports the scalar u8 sharded v3 format used by these scans."""

    def __init__(self, sample, id, level=0):
        self.path = catalog()[sample][str(id)]["path"]
        self.prefix = self.path + str(level) + "/"
        meta = json.loads(fetch(self.prefix + "zarr.json"))
        self.shape = tuple(meta["shape"])
        if meta["data_type"] != "uint8" or meta["fill_value"] != 0:
            raise ValueError("Expected a zero-filled uint8 volume")
        (codec,) = meta["codecs"]
        cfg = codec["configuration"]
        if (
            codec["name"] != "sharding_indexed"
            or cfg["index_location"] != "end"
            or [c["name"] for c in cfg["index_codecs"]] != ["bytes", "crc32c"]
            or cfg["index_codecs"][0]["configuration"]["endian"] != "little"
            or [c["name"] for c in cfg["codecs"]] != ["bytes", "vc-delta3d"]
            or cfg["codecs"][1]["configuration"] != {"predictor": "fast", "quant": 1}
            or cfg["chunk_shape"] != [64, 64, 64]
        ):
            raise ValueError("Unsupported Zarr codec or chunk layout")
        shard_shape = np.array(meta["chunk_grid"]["configuration"]["chunk_shape"])
        if (shard_shape % 64).any():
            raise ValueError("Unsupported shard shape")
        self.grid = shard_shape // 64
        self.index_bytes = int(np.prod(self.grid)) * 16 + 4

    @functools.lru_cache(maxsize=512)  # noqa: B019 - shared bounded cache across six CT scans.
    def index(self, key):
        data = fetch(key, "-" + str(self.index_bytes), sparse=True)
        if not data:
            return None
        if (
            len(data) != self.index_bytes
            or google_crc32c.value(data[:-4]) != struct.unpack("<I", data[-4:])[0]
        ):
            raise OSError("Invalid shard index: " + key)
        return np.frombuffer(data[:-4], dtype="<u8").reshape(*self.grid, 2)

    @functools.lru_cache(maxsize=48)  # noqa: B019 - shared bounded cache across six CT scans.
    def chunk(self, ijk):
        idx = np.asarray(ijk)
        key = self.prefix + "c/" + "/".join(map(str, idx // self.grid))
        if self.index_bytes == 20:
            data = fetch(key, sparse=True)
            if data:
                if (
                    google_crc32c.value(data[-20:-4])
                    != struct.unpack("<I", data[-4:])[0]
                ):
                    raise OSError("Invalid chunk index: " + key)
                off, length = struct.unpack("<QQ", data[-20:-4])
                data = data[off : off + length]
        else:
            index = self.index(key)
            data = b""
            if index is not None:
                off, length = map(int, index[tuple(idx % self.grid)])
                if off != 2**64 - 1:
                    data = fetch(key, f"{off}-{off + length - 1}")
        if not data:
            return np.zeros((64,) * 3, np.uint8)
        raw = Delta3D().decode(data)
        return np.frombuffer(raw, np.uint8).reshape(64, 64, 64)

    def box(self, start_zyx, shape_zyx):
        start = np.asarray(start_zyx, dtype=int)
        end = start + np.asarray(shape_zyx, dtype=int)
        if (start < 0).any() or (end > self.shape).any() or (end <= start).any():
            raise ValueError(f"Box {start} to {end} outside {self.shape}")
        out = np.empty(shape_zyx, dtype=np.uint8)
        for ijk in itertools.product(
            *(range(a // 64, (b + 63) // 64) for a, b in zip(start, end))
        ):
            origin = np.asarray(ijk) * 64
            lo, hi = np.maximum(start, origin), np.minimum(end, origin + 64)

            def window(offset, lo=lo, hi=hi):
                return tuple(slice(a, b) for a, b in zip(lo - offset, hi - offset))

            out[window(start)] = self.chunk(ijk)[window(origin)]
        return out
