# SPDX-License-Identifier: MIT
"""Bounded PHerc0343P 2.215 µm level-zero Zarr reads. Only Reader.fetch uses the network."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
VOLUME = "20260304131111"
PREFIX = f"PHerc0343P/volumes/{VOLUME}-2.215um-0.4m-111keV-masked.zarr/0/"
HEADER = PREFIX + ".zarray"
HEADER_PIN = "5788e44fa88e974ce6b3145bafac31c0feb7bd538b85c2e6fe94d1bccb02495f"
HEADER_BYTES = 241
SHAPE = (20714, 13155, 13155)
SIDE = 128
CHUNK_BYTES = SIDE**3
DEFAULT_BUDGET = 500_000_000
MAX_BOX = 128 * 1024**2
MAX_CHUNKS = 20_000


def _integer(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def _coord(p):
    try:
        p = tuple(p)
    except TypeError as exc:
        raise ValueError("Expected three integer ZYX coordinates") from exc
    if len(p) != 3 or not all(_integer(x) for x in p):
        raise ValueError("Expected three integer ZYX coordinates")
    return tuple(map(int, p))


def _box(lo, hi):
    lo, hi = _coord(lo), _coord(hi)
    shape = tuple(b - a for a, b in zip(lo, hi, strict=True))
    if min(shape) < 1 or math.prod(shape) > MAX_BOX:
        raise ValueError("Expected nonempty box of at most 128 MiB")
    start = tuple(max(0, a) for a in lo)
    stop = tuple(min(b, size) for b, size in zip(hi, SHAPE, strict=True))
    if any(a >= b for a, b in zip(start, stop, strict=True)):
        raise ValueError("Box does not intersect the scan")
    return lo, hi, shape, start, stop


def _indices(start, stop):
    return itertools.product(
        *(
            range(a // SIDE, (b - 1) // SIDE + 1)
            for a, b in zip(start, stop, strict=True)
        )
    )


def _key(idx):
    return PREFIX + "/".join(map(str, idx))


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _size(key):
    return HEADER_BYTES if key == HEADER else CHUNK_BYTES


def _json(obj):
    return (
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def prepare(boxes):
    """Offline, independent of the cache. Deduplicate native chunks, retaining box order."""
    requested = []
    indices = set()
    for pair in boxes:
        lo, hi, _, start, stop = _box(*pair)
        requested.append([list(lo), list(hi)])
        indices.update(_indices(start, stop))
        if len(indices) > MAX_CHUNKS:
            raise ValueError("Plan exceeds 20,000 native chunks")
    if not requested:
        raise ValueError("Supply at least one box")
    keys = sorted(indices)
    return {
        "format": "pherc0343p-fine-v1",
        "level": 0,
        "shape_zyx": list(SHAPE),
        "chunks": [SIDE] * 3,
        "pitch_um": 2.215,
        "dtype": "|u1",
        "header_sha256": HEADER_PIN,
        "boxes": requested,
        "chunks_zyx": [list(idx) for idx in keys],
        "chunk_count": len(keys),
        "bytes_upper": HEADER_BYTES + len(keys) * CHUNK_BYTES,
        "objects": [HEADER, *map(_key, keys)],
    }


def _read_file(path, size):
    if path.is_symlink():
        raise OSError(f"Unexpected cache link for {path.name}")
    if not path.exists():
        raise FileNotFoundError(f"Missing cache entry {path.name}")
    if not path.is_file() or path.stat().st_size != size:
        raise OSError(f"Bad cached size or type for {path.name}")
    with path.open("rb") as stream:
        data = stream.read(size + 1)
    if len(data) != size:
        raise OSError(f"Truncated cache entry {path.name}")
    return data


def _insert(path, data):
    """Create a whole file without replacing an existing entry, even across writers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        stage = Path(temp) / "body"
        stage.write_bytes(data)
        try:
            os.link(stage, path)
        except FileExistsError:
            if _read_file(path, len(data)) != data:
                raise OSError(f"Refusing to overwrite {path.name}") from None


class Reader:
    """A dedicated cache, optionally checked against external relative-key SHA-256 pins."""

    prepare = staticmethod(prepare)

    def __init__(self, cache, level=0, *, budget=DEFAULT_BUDGET, workers=2, pins=None):
        if not _integer(level) or level != 0:
            raise ValueError("Only fine level 0 is supported")
        if (
            not _integer(budget)
            or budget < 0
            or not _integer(workers)
            or not 1 <= workers <= 4
        ):
            raise ValueError("Use a nonnegative byte budget and one to four workers")
        self.cache = Path(cache)
        self.shape = SHAPE
        self.workers = int(workers)
        self.remaining = int(budget)
        self.lock = threading.Lock()
        self.pins = None if pins is None else dict(pins)
        self.reads = {}

    def _path(self, key):
        folder = self.cache
        for part in key.split("/"):
            if folder.is_symlink():
                raise OSError("Symlinks are forbidden in the reader cache")
            folder = folder / part
        return folder

    def _pin(self, key):
        if self.pins is None:
            return HEADER_PIN if key == HEADER else None
        value = self.pins.get(key)
        if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
            raise ValueError(f"Missing or invalid SHA-256 pin for {key}")
        if key == HEADER and value != HEADER_PIN:
            raise ValueError("Conflicting header hash")
        return value

    def _cached(self, key):
        expected = self._pin(key)
        path = self._path(key)
        pin = path.with_name(path.name + ".sha256")
        if os.path.lexists(pin):
            saved = _read_file(pin, 65)
            if not re.fullmatch(b"[0-9a-f]{64}\n", saved):
                raise OSError(f"Invalid checksum file for {key}")
            recorded = saved[:-1].decode("ascii")
            if expected is not None and recorded != expected:
                raise OSError(f"Conflicting checksum for {key}")
            expected = recorded
        if not os.path.lexists(path):
            return None, expected
        if expected is None:
            raise OSError(f"Unverified cache entry for {key}")
        data = _read_file(path, _size(key))
        if _digest(data) != expected:
            raise OSError(f"SHA-256 mismatch for {key}")
        with self.lock:
            if self.reads.setdefault(key, expected) != expected:
                raise OSError(f"Cached content changed for {key}")
        return data, expected

    def _load(self, key):
        data, digest = self._cached(key)
        if data is None:
            raise FileNotFoundError(f"Missing verified local object {key}")
        return data, digest

    def _debit(self, size):
        with self.lock:
            if size > self.remaining:
                raise OSError("Fresh read budget exhausted")
            self.remaining -= size

    def _download(self, session, key):
        size = _size(key)
        for attempt in range(3):
            try:
                with session.get(
                    BASE + key,
                    headers={"Accept-Encoding": "identity"},
                    allow_redirects=False,
                    stream=True,
                    timeout=(8, 45),
                ) as response:
                    status = response.status_code
                    if status in (429, 500, 502, 503, 504) and attempt < 2:
                        response.close()
                        time.sleep(2**attempt)
                        continue
                    headers = response.headers
                    if (
                        status != 200
                        or headers.get("Content-Length") != str(size)
                        or headers.get("Content-Encoding", "identity").lower()
                        != "identity"
                        or "Transfer-Encoding" in headers
                        or "Content-Range" in headers
                    ):
                        raise OSError(f"Unusable S3 response for {key}, HTTP {status}")
                    # Include partial reads against the lifetime payload budget.
                    self._debit(size)
                    data = response.raw.read(size + 1, decode_content=False)
                    if len(data) != size:
                        raise OSError(f"Incomplete body for {key}")
                    return data
            except (requests.Timeout, requests.ConnectionError):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        raise OSError("S3 retry limit exceeded")

    def _fetch_one(self, session, key):
        data, expected = self._cached(key)
        if data is not None:
            return
        raw = self._download(session, key)
        actual = _digest(raw)
        if expected is not None and actual != expected:
            raise OSError(f"Unexpected SHA-256 for {key}")
        path = self._path(key)
        # A crash between these writes leaves a hash pin to check on resume.
        _insert(path.with_name(path.name + ".sha256"), (actual + "\n").encode())
        _insert(path, raw)

    def verify(self, boxes):
        """Read and hash all native objects, offline. No writes."""
        plan = prepare(boxes)
        digests = {key: self._load(key)[1] for key in plan["objects"]}
        return {"plan": plan, "sha256": digests}

    def fetch(self, boxes):
        """Fetch missing objects and check all requested ones, returning a replayable receipt."""
        plan = prepare(boxes)
        missing = [k for k in plan["objects"] if self._cached(k)[0] is None]
        if sum(map(_size, missing)) > self.remaining:
            raise ValueError("Fresh objects exceed remaining budget, no requests sent")
        stopped = threading.Event()

        def group(keys):
            with requests.Session() as session:
                session.trust_env = False
                for key in keys:
                    if stopped.is_set():
                        return
                    try:
                        self._fetch_one(session, key)
                    except Exception:
                        stopped.set()
                        raise

        if HEADER in missing:
            group([HEADER])
            missing.remove(HEADER)
        if missing:
            n = min(self.workers, len(missing))
            with ThreadPoolExecutor(max_workers=n) as pool:
                list(pool.map(group, (missing[i::n] for i in range(n))))
        receipt = self.verify(plan["boxes"])
        target = self._path("receipts/" + _digest(_json(plan)) + ".json")
        _insert(target, _json(receipt))
        return receipt

    def read(self, lo, hi):
        """Read a fresh uint8 ZYX array offline. Only beyond-volume coordinates are zero padded."""
        lo, _, shape, start, stop = _box(lo, hi)
        self._load(HEADER)
        out = np.zeros(shape, np.uint8)
        for idx in _indices(start, stop):
            buf, _ = self._load(_key(idx))
            chunk = np.frombuffer(buf, np.uint8).reshape((SIDE,) * 3)
            src, dst = [], []
            for p, a, b, origin in zip(idx, start, stop, lo, strict=True):
                x = p * SIDE
                begin, end = max(x, a), min(x + SIDE, b)
                src.append(slice(begin - x, end - x))
                dst.append(slice(begin - origin, end - origin))
            out[tuple(dst)] = chunk[tuple(src)]
        return out
