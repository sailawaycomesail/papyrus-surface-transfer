# SPDX-License-Identifier: MIT
"""Verify the full-project CT witnesses over exact public Zarr ranges, without VC3D."""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import google_crc32c
import numpy as np
from remote_project import PIN, RESULTS, SAMPLES, check_file, digest, require
from vc_delta3d import Delta3D


def get(cache, url, sha, size, selector, fetch):
    """Read only a pinned object or range, cached by the digest of its bytes."""
    path = cache / sha
    if path.is_file():
        data = path.read_bytes()
    else:
        if not fetch:
            raise FileNotFoundError(
                f"Missing {sha}. Enable --fetch to populate the cache."
            )
        import requests

        headers = {"Accept-Encoding": "identity"}
        if selector:
            headers["Range"] = "bytes=" + selector
        with requests.Session() as session:
            session.trust_env = False
            with session.get(
                url,
                headers=headers,
                stream=True,
                allow_redirects=False,
                timeout=(10, 35),
            ) as reply:
                require(
                    reply.status_code == (206 if selector else 200),
                    "Unexpected HTTP response",
                )
                if selector:
                    interval, total = reply.headers.get("Content-Range", "").split("/")
                    expected = (
                        f"{int(total) - size}-{int(total) - 1}"
                        if selector.startswith("-")
                        else selector
                    )
                    require(interval == "bytes " + expected, "Wrong range")
                require(
                    int(reply.headers["Content-Length"]) <= size, "Unexpected length"
                )
                data = reply.raw.read(size + 1, decode_content=False)
    require(
        (len(data) == size if selector else len(data) <= size) and digest(data) == sha,
        "Unexpected response or cache digest",
    )
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)
    return data


def index_record(index, chunk, dims):
    """Return this inner chunk's offset and length after authenticating the index checksum."""
    expected = math.prod(dims) * 16 + 4
    require(
        len(index) == expected
        and google_crc32c.value(index[:-4])
        == struct.unpack_from("<I", index, expected - 4)[0],
        "Invalid shard index CRC32C",
    )
    z, y, x = (k % n for k, n in zip(chunk, dims, strict=True))
    return struct.unpack_from("<QQ", index, 16 * ((z * dims[1] + y) * dims[2] + x))


def verify(row, cache, fetch=False):
    base = row["url"] + "/0/"
    require(
        base.startswith(
            "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
        ),
        "Unexpected object host",
    )
    h = json.loads(
        get(cache, base + "zarr.json", row["header_sha256"], 65536, None, fetch)
    )
    require(
        h["shape"] == row["shape_zyx"]
        and h["data_type"] == "uint8"
        and h["fill_value"] == 0
        and h["zarr_format"] == 3,
        "Unexpected array",
    )
    shard = h["chunk_grid"]["configuration"]["chunk_shape"]
    (codec,) = h["codecs"]
    cfg = codec["configuration"]
    require(
        codec["name"] == "sharding_indexed"
        and cfg["index_location"] == "end"
        and cfg["chunk_shape"] == [64] * 3
        and all(n > 0 and n % 64 == 0 for n in shard)
        and [c["name"] for c in cfg["index_codecs"]] == ["bytes", "crc32c"]
        and cfg["index_codecs"][0]["configuration"]["endian"] == "little"
        and [c["name"] for c in cfg["codecs"]] == ["bytes", "vc-delta3d"],
        "Unexpected sharding",
    )
    dims = [n // 64 for n in shard]
    n = math.prod(dims) * 16 + 4
    for trial in [*row["prior_fill"], row]:
        chunk = trial["chunk_zyx"]
        key = "c/" + "/".join(str(k // d) for k, d in zip(chunk, dims, strict=True))
        require(
            [int(v // 64) for v in trial["control_xyz"][::-1]] == chunk,
            "Grid control outside witness",
        )
        index = get(cache, base + key, trial["index_sha256"], n, "-" + str(n), fetch)
        off, size = index_record(index, chunk, dims)
        if trial is not row:
            require((off, size) == (2**64 - 1, 2**64 - 1), "Expected an omitted chunk")
            continue
        span = f"{off}-{off + size - 1}"
        require(
            key == row["shard_key"]
            and span == row["chunk_body_range"]
            and 0 < size <= 1048576,
            "Wrong witness range",
        )
        data = get(cache, base + key, row["encoded_sha256"], size, span, fetch)
        a = np.frombuffer(Delta3D().decode(data), dtype="u1").reshape(64, 64, 64)
        local = np.asarray(row["witness_zyx"]) - 64 * np.array(chunk)
        require(
            np.all((0 <= local) & (local < 64))
            and int(a[tuple(local)]) == row["witness_u8"]
            and np.count_nonzero(a) == row["nonzero"] > 0
            and digest(a) == row["sha256"],
            "CT witness mismatch",
        )
    return row["sha256"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache",
        type=Path,
        required=True,
        help="Dedicated local directory for pinned blocks and indices",
    )
    p.add_argument("--sample", choices=SAMPLES, help="Default is all five")
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Download missing data anonymously by HTTPS",
    )
    args = p.parse_args(argv)
    path = RESULTS / "projects/remote.json"
    check_file(path, PIN)
    rows = json.loads(path.read_bytes())["samples"]
    for key in [args.sample] if args.sample else SAMPLES:
        print(key, verify(rows[key], args.cache, args.fetch))


if __name__ == "__main__":
    main()
