"""Read exact CT pairs from two disjoint byte ledgers or a user-specified local box."""

from __future__ import annotations

import functools
import os
import struct
import tempfile
from pathlib import Path

import ct
import google_crc32c
import local_v2
import numpy as np
import requests
from local_source import BASE, digest, load, scan
from vc_delta3d import Delta3D

INDEX_BYTES = 65540
EMPTY = (1 << 64) - 1


def _download(key, span, n):
    """Accept only an exact identity-encoded S3 range, including suffix ranges."""
    with requests.Session() as s:
        s.trust_env = False
        with s.get(
            BASE + key,
            headers={"Range": "bytes=" + span, "Accept-Encoding": "identity"},
            timeout=(8, 40),
            stream=True,
            allow_redirects=False,
        ) as r:
            if (
                r.status_code != 206
                or r.headers.get("Content-Length") != str(n)
                or r.headers.get("Content-Encoding", "identity").lower() != "identity"
                or "Transfer-Encoding" in r.headers
            ):
                raise OSError(f"Expected {n} bytes in a partial response for {key}")
            reported, sep, total = r.headers.get("Content-Range", "").partition("/")
            if not sep or not total.isdecimal() or int(total) < n:
                raise OSError("Invalid Content-Range")
            expected = (
                f"{int(total) - n}-{int(total) - 1}" if span.startswith("-") else span
            )
            if reported != "bytes " + expected or int(expected.split("-")[1]) >= int(
                total
            ):
                raise OSError("Unexpected Content-Range")
            data = r.raw.read(n + 1, decode_content=False)
            if len(data) != n:
                raise OSError("Wrong number of bytes from S3")
            return data


class _Sharded:
    """Zarr v3, fixed 1024³ shards and 64³ logical blocks. No global cache changes."""

    def __init__(self, info, cache, fetch, pins):
        meta = info["header"]
        (codec,) = meta["codecs"]
        cfg = codec["configuration"]
        if (
            meta["data_type"] != "uint8"
            or meta["fill_value"] != 0
            or meta["chunk_grid"]["configuration"]["chunk_shape"] != [1024] * 3
            or codec["name"] != "sharding_indexed"
            or cfg["chunk_shape"] != [64] * 3
            or cfg["index_location"] != "end"
            or [x["name"] for x in cfg["index_codecs"]] != ["bytes", "crc32c"]
            or cfg["index_codecs"][0]["configuration"]["endian"] != "little"
            or [x["name"] for x in cfg["codecs"]] != ["bytes", "vc-delta3d"]
            or cfg["codecs"][1]["configuration"] != {"predictor": "fast", "quant": 1}
        ):
            raise ValueError("Unsupported v3 layout")
        self.shape = tuple(meta["shape"])
        self.prefix = info["path"] + "0/c/"
        self.cache, self.fetch, self.pins = Path(cache), fetch, pins
        self.reads = {}
        self._index = functools.lru_cache(maxsize=24)(self._read_index)

    def _range(self, key, span, n):
        name = key + "." + span
        if self.pins is not None and (name not in self.pins or self.pins[name][0] != n):
            raise OSError(f"Unlisted range {name}")
        path = self.cache / name
        try:
            with path.open("rb") as f:
                if os.fstat(f.fileno()).st_size != n:
                    raise OSError(f"Wrong cache length {name}")
                raw = f.read(n + 1)
            downloaded = False
        except FileNotFoundError:
            if not self.fetch:
                raise
            raw = _download(key, span, n)
            downloaded = True
        sha = digest(raw)
        if len(raw) != n or (self.pins is not None and sha != self.pins[name][1]):
            raise OSError(f"Unexpected payload {name}")
        if self.reads.setdefault(name, sha) != sha:
            raise OSError("Cache changed during use")
        if downloaded:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                p = Path(tmp) / "item"
                p.write_bytes(raw)
                os.replace(p, path)
        return raw

    def _read_index(self, key):
        data = self._range(key, "-" + str(INDEX_BYTES), INDEX_BYTES)
        if (
            google_crc32c.value(data[:-4])
            != struct.unpack_from("<I", data, len(data) - 4)[0]
        ):
            raise OSError("Bad shard index CRC32C")
        return data

    def chunk(self, ijk):
        z, y, x = local_v2._zyx3(ijk)
        if not all(0 <= i * 64 < n for i, n in zip((z, y, x), self.shape)):
            raise ValueError("Cube outside scan")
        key = self.prefix + f"{z // 16}/{y // 16}/{x // 16}"
        idx = (z % 16) * 256 + (y % 16) * 16 + x % 16
        begin, n = struct.unpack_from("<QQ", self._index(key), idx * 16)
        if (begin, n) == (EMPTY, EMPTY):
            return np.zeros((64,) * 3, np.uint8)
        if not 0 < n <= 1_000_000 or begin + n > 2**34:
            raise OSError("Invalid shard entry")
        payload = self._range(key, f"{begin}-{begin + n - 1}", n)
        arr = np.empty((64,) * 3, np.uint8)
        Delta3D().decode(payload, out=arr)
        return arr

    def box(self, start_zyx, shape_zyx):
        start = local_v2._zyx3(start_zyx)
        shape = local_v2._zyx3(shape_zyx)
        if not all(
            0 <= a < a + n <= limit for a, n, limit in zip(start, shape, self.shape)
        ):
            raise ValueError("Invalid or out-of-bounds box")
        if int(np.prod(shape)) > local_v2.MAX_BOX:
            raise ValueError("Split boxes above 128 MiB")
        return ct.Volume.box(self, start, shape)


def volume(sample, side, cache, *, fetch=False, pins=None):
    """Open a pinned old/new scan with .chunk(ijk) and .box(start_zyx,shape_zyx)."""
    if not cache or type(fetch) is not bool:
        raise ValueError("Expected a cache path and boolean fetch")
    info = scan(sample, side)
    if info["header"]["zarr_format"] == 2:
        obj = local_v2.Volume(sample, info["id"], cache=cache, fetch=fetch, pins=pins)
        if obj.path != info["path"] or obj.shape != tuple(info["header"]["shape"]):
            raise ValueError("Wrong v2 scan")
        return obj
    return _Sharded(info, cache, fetch, pins)


class _Inputs:
    def __init__(self, sample, split, cache, fetch):
        if split not in ("train", "test"):
            raise ValueError("Expected train or test")
        self.rows = [
            r for r in load("roster")["samples"][sample]["rows"] if r["split"] == split
        ]
        self.records = load("training" if split == "train" else "testing")[sample][
            "rows"
        ]
        self.pins = load(split + "_bytes")
        self.old, self.new = (
            volume(sample, s, cache, fetch=fetch, pins=self.pins)
            for s in ["old", "new"]
        )
        self.split = split

    def pair(self, i):
        """Read both windows at zero-based split index i and check their decoded hashes."""
        if type(i) is not int or not 0 <= i < len(self.rows):
            raise IndexError("Expected a zero-based index in this split")
        row = self.rows[i]
        ref = self.records[i] if self.split == "train" else self.records[i]["match"]
        if row != ref["row"]:
            raise ValueError("Mismatched reference address")
        k, j, l = row["ijk"]
        if ((2 * (k // 16) + j // 16 + l // 16) % 3 == 0) != (
            self.split == "test"
        ) or k % 16 in (0, 15):
            raise ValueError("Invalid shard partition")
        src = self.old.chunk((k, j, l))
        dst = self.new.box(((k - 1) * 64, j * 64, l * 64), (192, 64, 64))
        if (
            digest(src.tobytes()) != ref["src_sha256"]
            or digest(dst.tobytes()) != ref["dest_sha256"]
        ):
            raise ValueError("Decoded CT hash mismatch")
        return src, dst

    def verify_reads(self):
        """Check after replaying every site in this sample and split."""
        expect = {
            k for k in self.pins if k.startswith((self.old.prefix, self.new.prefix))
        }
        got = {
            k
            for vol in (self.old, self.new)
            for k, h in vol.reads.items()
            if h != "absent"
        }
        if got != expect:
            raise ValueError("Incomplete read ledger")
        return len(got)


def inputs(sample, split, cache, *, fetch=False):
    """Only read this fold's predeclared input ranges. Pair order follows roster.json."""
    return _Inputs(sample, split, cache, fetch)
