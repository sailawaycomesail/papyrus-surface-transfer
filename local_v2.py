"""Strict PHerc0343P reader. Logical 64-cubes, physical 128-cubes, ZYX throughout."""

from __future__ import annotations

import base64
import functools
import hashlib
import itertools
import json
import math
import os
import tempfile
import zlib
from pathlib import Path

import numpy as np
import requests
from local_source import ROOT

SAMPLE = "PHerc0343P"
OLD = "20250521134555"
PATH = f"{SAMPLE}/volumes/{OLD}-8.640um-1.2m-116keV-masked.zarr/"
BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
PIN = "09b53b84d06b6646f730c56fca96bcbfa790644f29089031c94e729598b6a766"
N = 128**3
MAX_BOX = 128 * 1024**2


def _zyx3(x):
    try:
        x = tuple(x)
    except TypeError as e:
        raise ValueError("expected three integer ZYX coordinates") from e
    if len(x) != 3 or any(
        isinstance(t, bool) or not isinstance(t, (int, np.integer)) for t in x
    ):
        raise ValueError("expected three integer ZYX coordinates")
    return tuple(map(int, x))


def _payload(key):
    # A cache miss, timeout, 404, encoded response or incomplete body is never fill.
    with requests.Session() as session:
        session.trust_env = False
        with session.get(
            BASE + key,
            headers={"Accept-Encoding": "identity"},
            allow_redirects=False,
            timeout=(8, 40),
            stream=True,
        ) as response:
            if (
                response.status_code != 200
                or response.headers.get("Content-Length") != str(N)
                or response.headers.get("Content-Encoding", "identity").lower()
                != "identity"
                or "Transfer-Encoding" in response.headers
                or "Content-Range" in response.headers
            ):
                raise OSError(f"Unexpected S3 status, size or encoding on {key}")
            data = response.raw.read(N + 1, decode_content=False)
            if len(data) != N:
                raise OSError(f"Invalid raw chunk length on {key}")
            return data


def sizes(level=0):
    """Native object lengths in bytes on the ZYX block grid. Zero means unlisted."""
    v = Volume(level=level, cache=Path("."))
    out = v.sizes.astype(np.int32) * N
    out.flags.writeable = False
    return out


class Volume:
    """Offline unless fetch=True. Use the pinned census and retain a read ledger."""

    def __init__(
        self, sample=SAMPLE, id=OLD, level=0, *, cache=None, fetch=False, pins=None
    ):
        if sample != SAMPLE or str(id) != OLD or str(level) not in {"0", "5"}:
            raise ValueError("only PHerc0343P 20250521134555 levels 0 and 5")
        if cache is None:
            cache = os.environ.get("SCROLL_CACHE")
        if not cache or type(fetch) is not bool:
            raise ValueError(
                "set SCROLL_CACHE or give a cache directory and use boolean fetch"
            )
        self.cache, self.fetch = Path(cache), fetch
        self.path, self.prefix = PATH, PATH + str(level) + "/"
        raw = (ROOT / "inventory.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != PIN:
            raise ValueError("header or inventory has changed")
        info = json.loads(raw)[str(level)]
        self.shape = tuple(info["zarray"]["shape"])
        shape = tuple((d + 127) // 128 for d in self.shape)
        codes = zlib.decompress(base64.b64decode(info["object_size_in_128_cubes_zyx"]))
        self.sizes = np.frombuffer(codes, np.uint8).reshape(shape)
        self.reads = {}
        self.pins = pins
        self._native = functools.lru_cache(maxsize=8)(self._load)

    def _load(self, idx):
        key = self.prefix + "/".join(map(str, idx))
        code = int(self.sizes[idx])
        if code == 0:
            self.reads[key] = "absent"
            return np.broadcast_to(np.uint8(0), (128,) * 3)
        if code != 1:
            raise OSError(f"Invalid listed size {code * N} on {key}")
        if self.pins is not None and (key not in self.pins or self.pins[key][0] != N):
            raise OSError(f"Unexpected native object {key}")
        path = self.cache / key
        try:
            with path.open("rb") as f:
                if os.fstat(f.fileno()).st_size != N:
                    raise OSError(f"Invalid cached length on {key}")
                data = f.read(N + 1)
        except FileNotFoundError:
            if not self.fetch:
                raise
            data = _payload(key)
            if (
                self.pins is not None
                and hashlib.sha256(data).hexdigest() != self.pins[key][1]
            ):
                raise OSError(f"Unexpected object SHA-256 on {key}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                p = Path(tmp) / "object"
                p.write_bytes(data)
                os.replace(p, path)
        if len(data) != N:
            raise OSError(f"Invalid raw length on {key}")
        digest = hashlib.sha256(data).hexdigest()
        if self.pins is not None and digest != self.pins[key][1]:
            raise OSError(f"Unexpected object SHA-256 on {key}")
        if self.reads.setdefault(key, digest) != digest:
            raise OSError(f"Content changed during read on {key}")
        return np.frombuffer(data, np.uint8).reshape(128, 128, 128)

    def chunk(self, ijk):
        """Read a 64³ logical cube, padding the part beyond the array edges with zeros."""
        idx = _zyx3(ijk)
        start = tuple(i * 64 for i in idx)
        if not all(0 <= i < d for i, d in zip(start, self.shape)):
            raise ValueError("logical chunk outside volume")
        shape = tuple(min(64, d - i) for i, d in zip(start, self.shape))
        native = self._native(tuple(i // 2 for i in idx))
        sub = native[tuple(slice(i % 128, i % 128 + n) for i, n in zip(start, shape))]
        out = np.zeros((64,) * 3, dtype=np.uint8)
        out[tuple(slice(n) for n in shape)] = sub
        return out

    def sources(self, start_zyx, shape_zyx):
        """List native ZYX indices and byte sizes. Zero denotes absence. No I/O."""
        start, shape = _zyx3(start_zyx), _zyx3(shape_zyx)
        end = tuple(i + n for i, n in zip(start, shape))
        if not all(0 <= i < j <= d for i, j, d in zip(start, end, self.shape)):
            raise ValueError("invalid or out-of-bounds box")
        axes = [range(i // 128, (j + 127) // 128) for i, j in zip(start, end)]
        return {idx: int(self.sizes[idx]) * N for idx in itertools.product(*axes)}

    def box(self, start_zyx, shape_zyx):
        """Read a box of up to 128 MiB, rejecting malformed objects before any I/O."""
        start, shape = _zyx3(start_zyx), _zyx3(shape_zyx)
        objects = self.sources(start, shape)
        for idx, length in objects.items():
            if length > N:
                raise OSError(f"Invalid listed size {length} at {idx}")
        if math.prod(shape) > MAX_BOX:
            raise ValueError("box exceeds 128 MiB, split into smaller requests")
        end = tuple(i + n for i, n in zip(start, shape))
        out = np.empty(shape, dtype=np.uint8)
        for idx in objects:
            src, dst = [], []
            for i, j, k in zip(start, end, idx):
                base = k * 128
                a, b = max(i, base), min(j, base + 128)
                src.append(slice(a - base, b - base))
                dst.append(slice(a - i, b - i))
            out[tuple(dst)] = self._native(idx)[tuple(src)]
        return out
