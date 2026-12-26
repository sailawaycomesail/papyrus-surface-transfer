# SPDX-License-Identifier: MIT
"""Two native 8.64 µm PHerc0343P XY slabs at a supported control. Offline by default."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import fieldmap_geometry as geometry
import fine_projection as fine
import google_crc32c
import local_ct
import local_source
import local_v2
import numpy as np
import requests
import tifffile
from field_return import require
from local_source import checked, digest

LEDGER = Path(__file__).resolve().parent / "results/paired/coarse.json"
PIN = "79dd533ebb6890768231097b010e2cd59c8b539b50d0ccc2311ae0d253d42402"
SAMPLE = "PHerc0343P"
ROLES = {"historical": "old", "december": "new"}
SHAPE = [3, 55, 55]
MIB = 1024**2
MAX_MIB = 32
MAX_BLOCK = 1_000_000
BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"


def ledger():
    """The twelve reference pairs and all published direct or byte-range hashes."""
    return json.loads(checked(LEDGER, PIN))


def _layout(info):
    pins = {}
    prefix = {}
    require(
        local_source.BASE == local_ct.BASE == local_v2.BASE == BASE,
        "Unexpected upstream host",
    )
    for role, side in ROLES.items():
        scan = local_source.scan(SAMPLE, side)
        prefix[role] = scan["path"] + ("0/" if side == "old" else "0/c/")
        section = info["scans"][role]
        require(section["prefix"] == prefix[role], "Unexpected scan path")
        pins.update((prefix[role] + k, v) for k, v in section["hashes"].items())
    return prefix, pins


def known_pins():
    """S3-relative object or range name -> [payload bytes, SHA-256]."""
    return _layout(ledger())[1]


def _box(point, limits):
    center = np.rint(np.asarray(point, dtype=float)[::-1]).astype(int)
    origin = center - (1, 27, 27)
    require(
        np.all(origin >= 0) and np.all(origin + SHAPE <= limits),
        "The unpadded XY slab leaves the scan",
    )
    return origin.tolist()


def _blocks(origin, side):
    return itertools.product(
        *(
            range(start // side, (start + n - 1) // side + 1)
            for start, n in zip(origin, SHAPE, strict=True)
        )
    )


def _name(zyx):
    return "/".join(map(str, zyx))


def _crc(raw):
    require(
        len(raw) == local_ct.INDEX_BYTES
        and google_crc32c.value(raw[:-4]) == int.from_bytes(raw[-4:], "little"),
        "Bad December shard index CRC32C",
    )


def _span(index, zyx):
    z, y, x = (n % 16 for n in zyx)
    start, n = struct.unpack_from("<QQ", index, 16 * (256 * z + 16 * y + x))
    require(
        (start, n) != (local_ct.EMPTY, local_ct.EMPTY),
        "Missing December block, cannot confirm complete CT",
    )
    require(0 < n <= MAX_BLOCK and start + n <= 2**34, "Invalid December range")
    return f"{start}-{start + n - 1}"


def _folder(cache):
    require(cache is not None and str(cache), "Supply a CT cache directory")
    p = fine.check_path(cache)
    require(".." not in p.parts and (not p.exists() or p.is_dir()), "Invalid CT cache")
    for reserved in (LEDGER.parent, geometry.ROOT):
        require(not p.is_relative_to(reserved), "Keep the cache outside study results")
    return p


def _small(path, n):
    fine.check_path(path)
    if not path.exists():
        return None
    require(path.is_file() and path.stat().st_size == n, "Bad cached file or length")
    with path.open("rb") as stream:
        body = stream.read(n + 1)
    require(len(body) == n, "Unexpected cached size")
    return body


def _put(path, body):
    """Publish a whole new file with no replacement, even on a competing write."""
    fine.check_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        stage = Path(folder) / "payload"
        stage.write_bytes(body)
        os.link(stage, path)


class _Cache:
    """Handle only the exact key list generated from authenticated grids and layouts."""

    def __init__(self, root, pins, budget=None):
        self.root = root
        self.pins = pins
        self.budget = budget
        self.sizes = {}
        self.verified = {}
        self.missing = []
        self.indices = {}

    def need(self, key, n, *, index=False, historical=False):
        if key in self.sizes:
            require(self.sizes[key] == n, "Inconsistent payload size")
            return self.indices.get(key)
        self.sizes[key] = n
        expected = None
        if key in self.pins:
            length, expected = self.pins[key]
            require(n == length, "Size differs from published pin")
        path = self.root / key if self.root is not None else None
        if path is not None and expected is None:
            sidecar = path.with_name(path.name + ".paired.sha256")
            local = _small(sidecar, 65)
            if local is not None:
                require(re.fullmatch(rb"[0-9a-f]{64}\n", local), "Bad local digest")
                expected = local[:-1].decode("ascii")
        body = _small(path, n) if path is not None else None
        if body is None:
            self.missing.append(key)
            if self.budget is None:
                return None
            require(path is not None and n <= self.budget, "CT budget exceeded")
            self.budget -= n
            if historical:
                body = local_v2._payload(key)
            else:
                target, span = key.rsplit(".", 1)
                body = local_ct._download(target, span, n)
            require(len(body) == n, "Incomplete payload")
            if index:
                _crc(body)
            if expected is None:
                expected = digest(body)
                _put(sidecar, (expected + "\n").encode("ascii"))
            require(digest(body) == expected, "Download failed SHA-256 check")
            _put(path, body)
        require(expected is not None, "Unpinned local data, use a clean private cache")
        require(
            digest(body) == expected, "Cache digest mismatch, do not reuse this file"
        )
        self.verified[key] = [n, expected]
        if index:
            _crc(body)
            self.indices[key] = body
            return body
        return None


def _requirements(role, origin, info, prefix, store):
    keys = set()
    unknown = []
    if role == "historical":
        sizes = local_v2.sizes()
        for idx in _blocks(origin, 128):
            require(sizes[idx] == local_v2.N, "Unlisted historical block")
            key = prefix + _name(idx)
            store.need(key, local_v2.N, historical=True)
            keys.add(key)
    else:
        for idx in _blocks(origin, 64):
            shard = prefix + _name(i // 16 for i in idx)
            key = shard + ".-65540"
            index = store.need(key, local_ct.INDEX_BYTES, index=True)
            keys.add(key)
            known = info["december_spans_zyx"].get(_name(idx))
            if index is None and known is None:
                unknown.append(list(idx))
                continue
            span = known if index is None else _span(index, idx)
            require(known is None or span == known, "Published December range changed")
            start, end = map(int, span.split("-"))
            key = shard + "." + span
            store.need(key, end - start + 1)
            keys.add(key)
    return sorted(keys), unknown


def _collect(segment, center_rc, cache, budget=None):
    g = geometry.geometry(geometry.ROOT, segment)
    g.envelope(center_rc)
    info = ledger()
    prefixes, pins = _layout(info)
    store = _Cache(cache, pins, budget)
    trial = info["fields"].get(f"{segment}-{center_rc[0]}-{center_rc[1]}")
    planes = {}
    unresolved = []
    for role, side in ROLES.items():
        method = "profile" if role == "december" else role
        xyz = g.original[method][tuple(center_rc)].tolist()
        scan = local_source.scan(SAMPLE, side)
        origin = _box(xyz, scan["header"]["shape"])
        keys, unknown = _requirements(role, origin, info, prefixes[role], store)
        unresolved.extend(unknown)
        if trial:
            ref = trial["planes"][role]
            require(
                ref["origin_zyx"] == origin and ref["keys"] == keys,
                "Source plan differs from published field",
            )
        planes[role] = {
            "volume": scan["id"],
            "header_sha256": scan["sha256"],
            "anchor": method,
            "center_xyz": xyz,
            "origin_zyx": origin,
            "shape_zyx": list(SHAPE),
            "z": [origin[0] + i for i in range(3)],
            "keys": keys,
        }
    extra = len(unresolved) * MAX_BLOCK
    result = {
        "sample": SAMPLE,
        "segment": segment,
        "center_rc": list(center_rc),
        "published_field": trial is not None,
        "pitch_um": 8.64,
        "level": 0,
        "planes": planes,
        "credit": info["credit"],
        "source_root": BASE,
        "unpublished_keys": sorted(set(store.sizes) - pins.keys()),
        "source_bytes_upper": sum(store.sizes.values()) + extra,
    }
    status = {
        "missing_keys": sorted(store.missing),
        "unresolved_december_zyx": unresolved,
        "missing_bytes_upper": sum(store.sizes[k] for k in store.missing) + extra,
    }
    return result, status, store.verified, trial


def plan(segment, center_rc, cache=None):
    """Offline, read-only. Missing index ranges cost up to one MB per unknown block."""
    root = None if cache is None else _folder(cache)
    result, status, _, _ = _collect(segment, center_rc, root)
    return {**result, **status}


def read(segment, center_rc, cache, *, fetch=False, max_mib=MAX_MIB):
    """Return native ZYX arrays by role and a machine-independent source receipt."""
    require(
        type(fetch) is bool and type(max_mib) is int and 1 <= max_mib <= MAX_MIB,
        "Expected explicit fetch flag and budget of 1 to 32 MiB",
    )
    root = _folder(cache)
    result, status, inputs, trial = _collect(segment, center_rc, root)
    missing = status["missing_bytes_upper"]
    if missing:
        require(
            fetch,
            f"Incomplete cache. Run --plan and review --fetch ({missing} bytes maximum)",
        )
        require(
            missing <= max_mib * MIB, f"Need up to {missing} bytes, above --max-mib"
        )
        result, status, inputs, trial = _collect(
            segment, center_rc, root, budget=max_mib * MIB
        )
    require(not status["unresolved_december_zyx"], "Unresolved December ranges")
    arrays = {}
    for role, side in ROLES.items():
        plane = result["planes"][role]
        volume = local_ct.volume(SAMPLE, side, root, fetch=False, pins=inputs)
        values = volume.box(plane["origin_zyx"], SHAPE)
        require(
            volume.reads == {k: inputs[k][1] for k in plane["keys"]},
            "Unexpected CT read set",
        )
        require(
            values.dtype == np.uint8
            and list(values.shape) == SHAPE
            and values.any(axis=(1, 2)).all(),
            "Missing or entirely blank CT plane",
        )
        h = digest(values.tobytes())
        if trial:
            require(h == trial["planes"][role]["sha256"], "Decoded slab mismatch")
        plane.update(sha256=h, nonzero=[int(np.count_nonzero(v)) for v in values])
        arrays[role] = values
    result["source_objects"] = dict(sorted(inputs.items()))
    return arrays, result


def verify(cache):
    """Replay all twelve pairs offline, merging overlapping reads by exact key."""
    info = ledger()
    union = {}
    decoded = 0
    for item in info["fields"].values():
        arrays, receipt = read(item["segment"], item["center_rc"], cache)
        decoded += sum(values.size for values in arrays.values())
        require(not receipt["unpublished_keys"], "Reference object without a pin")
        for key, pair in receipt["source_objects"].items():
            require(union.setdefault(key, pair) == pair, "Conflicting receipts")
    total = sum(v[0] for v in union.values())
    require(
        total == info["trial_bytes"] and len(union) == info["trial_keys"],
        "Incomplete union of reference sources",
    )
    return {
        "fields": len(info["fields"]),
        "sections": 6 * len(info["fields"]),
        "voxels": decoded,
        "unique_payloads": len(union),
        "payload_bytes": total,
    }


def export(segment, center_rc, cache, output, *, fetch=False, max_mib=MAX_MIB):
    """Publish two new grayscale TIFFs and a receipt after a decoded byte check."""
    root = _folder(cache)
    destination = fine.new_path(output)
    require(
        ".." not in destination.parts
        and not (destination.is_relative_to(root) or root.is_relative_to(destination)),
        "Keep cache and output separate",
    )
    arrays, receipt = read(segment, center_rc, root, fetch=fetch, max_mib=max_mib)
    with TemporaryDirectory(dir=destination.parent) as folder:
        stage = Path(folder) / "new"
        stage.mkdir()
        for name, data in arrays.items():
            path = stage / f"{name}.tif"
            tifffile.imwrite(
                path, data, photometric="minisblack", metadata=None, software=False
            )
            require(
                np.array_equal(data, tifffile.imread(path)), "TIFF round trip failed"
            )
        (stage / "receipt.json").write_text(
            json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        fine.publish(stage, destination)
    return receipt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("segment", nargs="?", help="14-digit PHerc0343P segment ID")
    ap.add_argument("row", nargs="?", type=int, help="zero-based parent control row")
    ap.add_argument(
        "column", nargs="?", type=int, help="zero-based parent control column"
    )
    ap.add_argument("--cache", type=Path, help="private persistent CT cache")
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument(
        "--plan", action="store_true", help="offline request estimate only"
    )
    modes.add_argument(
        "--verify", action="store_true", help="offline replay of all twelve pairs"
    )
    modes.add_argument(
        "--fetch",
        action="store_true",
        help="allow missing bytes from public S3 for this pair",
    )
    ap.add_argument(
        "--max-mib", type=int, help="payload limit with --fetch, 1–32 (default 32)"
    )
    ap.add_argument(
        "--output", type=Path, help="new directory for two TIFFs and receipt.json"
    )
    args = ap.parse_args()
    if not args.fetch and args.max_mib is not None:
        ap.error("--max-mib is only used with --fetch")
    if not args.plan and args.cache is None:
        ap.error("supply --cache or request an offline --plan")
    if (args.plan or args.verify) and args.output is not None:
        ap.error("no --output directory for --plan or --verify")
    center = [args.row, args.column]
    if args.verify:
        if args.segment is not None:
            ap.error("--verify takes no segment coordinates")
    elif args.segment is None or None in center:
        ap.error("supply SEGMENT ROW COLUMN")
    try:
        if args.verify:
            result = verify(args.cache)
        elif args.plan:
            result = plan(args.segment, center, args.cache)
        else:
            limit = MAX_MIB if args.max_mib is None else args.max_mib
            if args.output is not None:
                result = export(
                    args.segment,
                    center,
                    args.cache,
                    args.output,
                    fetch=args.fetch,
                    max_mib=limit,
                )
            else:
                _, result = read(
                    args.segment, center, args.cache, fetch=args.fetch, max_mib=limit
                )
    except (ValueError, OSError, RuntimeError, requests.RequestException) as error:
        ap.error(str(error))
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
