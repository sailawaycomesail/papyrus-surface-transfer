# SPDX-License-Identifier: MIT
"""Verify or rebuild the native PHerc0343P 8.64 µm surface stack.

Verification and cache assembly are offline. Only --fetch contacts the
public Vesuvius Challenge bucket. No credentials or model are needed.
"""

import argparse
import json
import os
import sys
import time
from contextlib import closing, nullcontext
from hashlib import sha256
from http.client import HTTPException, HTTPSConnection, IncompleteRead
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from xml.etree.ElementTree import ParseError, fromstring

import numpy as np

SOURCE = Path(__file__).resolve().parent / "results/camerapair/source.json"
SOURCE_SHA256 = "33565beb198f9c4aeec17729365c123086b23007e40c61c2e1290d38512851fc"
NPY_SHA256 = "9efa190c31352fff7fa0280608847aae0c7eeafdc3897b331dd7538f0edf09cf"
ARRAY_SHA256 = "628fd6d9fcd00adf67071984e822b4d694af6b475e24fefeac33b82a5bc86057"
SHAPE = (31, 3440, 2060)
TILE = 128
BUCKET = "vesuvius-challenge-open-data"


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _addresses():
    for row in range((SHAPE[1] + TILE - 1) // TILE):
        for col in range((SHAPE[2] + TILE - 1) // TILE):
            yield row, col, f"0/{row}/{col}"


def _pins():
    raw = SOURCE.read_bytes().replace(b"\r\n", b"\n")
    _require(sha256(raw).hexdigest() == SOURCE_SHA256, "Changed source inventory")
    data = json.loads(raw)
    keys = {k for _, _, k in _addresses()}
    _require(
        data["bucket"] == BUCKET
        and data["shape_zyx"] == list(SHAPE)
        and data["chunk_zyx"] == [SHAPE[0], TILE, TILE]
        and data["fill_value"] == 0
        and data["array_sha256"] == ARRAY_SHA256
        and data["npy_sha256"] == NPY_SHA256
        and len(data["tiles"]) == data["stored_chunks"]
        and data["tiles"].keys() <= keys
        and len(keys) == data["stored_chunks"] + data["fill_cells"],
        "Inconsistent source inventory",
    )
    return data


def sparse_tiles():
    """Return the implicit zero-fill addresses as (row, column) chunk indices."""
    tiles = _pins()["tiles"]
    return tuple((y, x) for y, x, k in _addresses() if k not in tiles)


def _block(a, y, x):
    return a[:, y * TILE : (y + 1) * TILE, x * TILE : (x + 1) * TILE]


def verify_stack(path):
    """Verify the exact release input offline and return a read-only NumPy memmap."""
    path = Path(path)
    pins = _pins()
    _require(
        path.is_file() and path.stat().st_size == pins["npy_bytes"],
        "Expected the pinned stack.npy size. Check the file and source version.",
    )
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    _require(
        digest.hexdigest() == NPY_SHA256,
        "Wrong NPY SHA-256. Verify the source and exact file format.",
    )
    a = np.load(path, allow_pickle=False, mmap_mode="r")
    _require(
        a.shape == SHAPE and a.dtype == np.uint8 and a.flags.c_contiguous,
        "Expected a C-order uint8 ZYX stack",
    )
    area = 0
    for y, x in sparse_tiles():
        cell = _block(a, y, x)
        _require(not cell.any(), f"Nonzero implicit fill at 0/{y}/{x}")
        area += cell.shape[1] * cell.shape[2]
    _require(area == pins["fill_pixels_per_plane"], "Wrong zero-fill area")
    _require(sha256(a).hexdigest() == ARRAY_SHA256, "Wrong raw array SHA-256")
    return a


def _get(conn, path, *, size=None, etag=None):
    """One bounded anonymous request. Retry only transient failures, twice."""
    headers = {"Accept-Encoding": "identity"}
    if etag:
        headers["If-Match"] = f'"{etag}"'
    limit = size if size is not None else 1024 * 1024
    for attempt in range(3):
        try:
            conn.request("GET", path, headers=headers)
            with conn.getresponse() as reply:
                code = reply.status
                if code in (408, 429, 500, 502, 503, 504):
                    raise ConnectionError(f"HTTP {code} for {path}")
                _require(code == 200, f"HTTP {code} for {path}")
                _require(
                    reply.getheader("Content-Encoding", "identity") == "identity",
                    "Encoded response",
                )
                if etag:
                    _require(
                        reply.getheader("ETag") == headers["If-Match"],
                        "Changed object ETag",
                    )
                if size is not None:
                    _require(
                        reply.getheader("Content-Length") == str(size),
                        "Wrong object length",
                    )
                raw = reply.read(limit + 1)
                _require(
                    len(raw) <= limit and (size is None or len(raw) == size),
                    "Incomplete or oversized object",
                )
                return raw
        except (ConnectionError, TimeoutError, IncompleteRead):
            conn.close()
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("Request attempts exhausted")


def _listing(conn, pins):
    """Compare the complete key, size and ETag set so no new data becomes fill."""
    prefix = pins["level_prefix"]
    query = urlencode({"list-type": "2", "prefix": prefix, "max-keys": 1000})
    root = fromstring(_get(conn, "/?" + query))
    expected = {
        prefix + k: (str(SHAPE[0] * TILE * TILE), f'"{tag}"')
        for k, (tag, _) in pins["tiles"].items()
    }
    header = pins["metadata"][".zarray"]
    expected[prefix + ".zarray"] = (str(header["bytes"]), '"' + header["etag"] + '"')
    _require(
        root.findtext("{*}IsTruncated") == "false"
        and root.findtext("{*}Prefix") == prefix
        and root.findtext("{*}Name") == BUCKET
        and root.findtext("{*}KeyCount") == str(len(expected)),
        "Incomplete or unexpected level listing",
    )
    for item in root.findall("{*}Contents"):
        name = item.findtext("{*}Key")
        actual = item.findtext("{*}Size"), item.findtext("{*}ETag")
        _require(expected.pop(name, None) == actual, "Changed or duplicate level key")
    _require(not expected, "Missing level keys")


def _checked(data, digest, key):
    _require(
        sha256(data).hexdigest() == digest,
        f"Wrong SHA-256 for {key}. Check the source version or use a fresh cache.",
    )
    return data


def _metadata(conn, pins):
    prefix = pins["level_prefix"]
    for name, key in (
        (".zarray", prefix + ".zarray"),
        (".zattrs", prefix.removesuffix("0/") + ".zattrs"),
    ):
        row = pins["metadata"][name]
        raw = _get(conn, "/" + key, size=row["bytes"], etag=row["etag"])
        _checked(raw, row["sha256"], name)
    _listing(conn, pins)


def _chunk(path, key, pins, conn):
    """Use only complete, verified cache entries. Never replace existing bytes."""
    tag, digest = pins["tiles"][key]
    size = SHAPE[0] * TILE * TILE
    if path.exists():
        _require(
            path.is_file() and path.stat().st_size == size,
            f"Wrong cached length at {key}",
        )
        with path.open("rb") as f:
            return _checked(f.read(size + 1), digest, key)
    _require(
        conn is not None,
        f"Missing cached {key}. Use --fetch to retrieve missing chunks.",
    )
    raw = _get(conn, "/" + pins["level_prefix"] + key, size=size, etag=tag)
    _checked(raw, digest, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as td:
        temp = Path(td) / "chunk"
        temp.write_bytes(raw)
        os.link(temp, path)
    return raw


def _assemble(out, cache, pins, conn, progress):
    if conn is not None:
        _metadata(conn, pins)
    a = np.lib.format.open_memmap(
        out, mode="w+", dtype=np.uint8, shape=SHAPE, version=(1, 0)
    )
    verified = 0
    total = pins["stored_chunks"]
    view = None
    try:
        for y, x, key in _addresses():
            path = cache / key
            _require(
                not any(
                    p.is_symlink() for p in (path, path.parent, path.parent.parent)
                ),
                f"Unexpected symlink at {key}",
            )
            view = _block(a, y, x)
            if key not in pins["tiles"]:
                _require(
                    not path.exists(), f"Unexpected cache entry at implicit fill {key}"
                )
                view.fill(0)
                continue
            raw = _chunk(path, key, pins, conn)
            tile = np.frombuffer(raw, np.uint8).reshape(SHAPE[0], TILE, TILE)
            view[...] = tile[:, : view.shape[1], : view.shape[2]]
            verified += 1
            if progress and (verified % 32 == 0 or verified == total):
                progress(verified, total)
        a.flush()
    finally:
        del view, a
    if conn is not None:
        _listing(conn, pins)


def create_stack(path, cache, *, fetch=False, progress=None):
    """Write a new, verified NPY. The cache corresponds to the Zarr level-0 directory."""
    dest = Path(path)
    cache = Path(cache)
    _require(dest.parent.is_dir(), "Create the output directory first")
    _require(not dest.exists() and not dest.is_symlink(), "Output already exists")
    _require(
        not cache.is_symlink() and (not cache.exists() or cache.is_dir()),
        "Invalid cache directory",
    )
    _require(
        dest.resolve() != cache.resolve()
        and not dest.resolve().is_relative_to(cache.resolve() / "0"),
        "Keep output outside cached chunks",
    )
    pins = _pins()
    transport = (
        closing(HTTPSConnection(BUCKET + ".s3.us-east-1.amazonaws.com", timeout=30))
        if fetch
        else nullcontext()
    )
    with TemporaryDirectory(dir=dest.parent) as td:
        work = Path(td) / "stack.npy"
        with transport as conn:
            _assemble(work, cache, pins, conn, progress)
        verify_stack(work)
        os.link(work, dest)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        epilog="A fresh cache and stack use about 370 MiB in total. Existing output is always checked offline.",
    )
    parser.add_argument(
        "stack", type=Path, help="Existing NPY to verify, or a new file to assemble"
    )
    parser.add_argument(
        "--cache",
        type=Path,
        help="Directory for the raw level-0 chunks at 0/row/column",
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Check the public inventory and download missing chunks (about 167 MB of CT for a fresh cache)",
    )
    args = parser.parse_args(argv)
    try:
        if args.stack.exists():
            verify_stack(args.stack)
            action = "Verified offline"
        else:
            if args.cache is None:
                parser.error("For a new stack, supply --cache DIRECTORY")

            def progress(done, total):
                print(
                    f"Verified {done}/{total} stored chunks",
                    file=sys.stderr,
                    flush=True,
                )

            create_stack(
                args.stack,
                args.cache,
                fetch=args.fetch,
                progress=progress if args.fetch else None,
            )
            action = "Built and verified"
    except (OSError, ValueError, ParseError, HTTPException) as exc:
        parser.exit(1, f"Source check failed: {exc}\n")
    print(f"{action}    {args.stack}")
    print(f"NPY SHA-256    {NPY_SHA256}")
    print(f"Array SHA-256  {ARRAY_SHA256}")


if __name__ == "__main__":
    main()
