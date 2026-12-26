# SPDX-License-Identifier: MIT
"""Check PHerc0343P control neighborhoods before building a fine CT field."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
from dataclasses import dataclass
from itertools import product
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

import fieldmap_build as build
import fieldmap_geometry as geom
import fine_projection as fine
import fine_reader as raw
import numpy as np
import requests
from field_return import require
from local_source import checked, digest
from urllib3.exceptions import HTTPError

ROOT = Path(__file__).resolve().parent / "results" / "contrast"
OBJECTS = "9ca7db6a3c9341d8c7113ff913ad572d36dacf28cc3600ec858c3606a625667a"
PAIRED = "9fea7938cc1560e529adb82c9e017dbccce5d0ea32432af5bae9d1afe0670d02"
PIN = "3bdafa0c741ef05123b305550bf89e41964b8ec1663ca77dec197343553d8431"
MIB = 1024**2
SIDE = 13
SIZE = SIDE**3
SAMPLE = "PHerc0343P"
BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
CREDIT = "Vesuvius Challenge and contributors, CC BY-NC 4.0. Control selection and checks by OpenAI Codex agents."


def _merge(pins, extra):
    require(
        isinstance(extra, dict), "Expected relative fine object keys and SHA-256 hashes"
    )
    for key, expected in extra.items():
        require(
            isinstance(key, str)
            and key.startswith(raw.PREFIX)
            and isinstance(expected, str)
            and re.fullmatch("[0-9a-f]{64}", expected),
            "Invalid fine object pin",
        )
        if key != raw.HEADER:
            parts = key.removeprefix(raw.PREFIX).split("/")
            require(
                len(parts) == 3 and all(re.fullmatch("[0-9]{1,3}", s) for s in parts),
                "Invalid native chunk address",
            )
            idx = tuple(map(int, parts))
            require(
                raw._key(idx) == key
                and all(i * raw.SIDE < n for i, n in zip(idx, raw.SHAPE, strict=True)),
                "Noncanonical or out-of-bounds chunk address",
            )
        require(
            pins.setdefault(key, expected) == expected, "Conflicting fine object pins"
        )


def known_pins(extra_pins=None):
    """Combine public pins and, optionally, an additional trusted key-to-SHA mapping."""
    pins = build.known_pins()
    paired = json.loads(checked(build.PRIOR / "paired/fine-sources.json", PAIRED))
    recent = json.loads(checked(ROOT / "objects.json", OBJECTS))
    for entries in (paired["sha256"], recent["earlier_brush"], recent["sha256"]):
        _merge(pins, entries)
    require(
        len(pins) == 886
        and pins.get(raw.HEADER) == raw.HEADER_PIN
        and digest(json.dumps(pins, sort_keys=True, separators=(",", ":")).encode())
        == PIN,
        "Changed published exposure union",
    )
    if extra_pins is not None:
        _merge(pins, extra_pins)
    return pins


@dataclass(frozen=True)
class _Site:
    pieces: list
    addresses: list
    meta: dict
    full: dict
    cubes: dict


def _size(box):
    return prod(s.stop - s.start for s in box)


def _site(segment, center):
    grid = geom.geometry(geom.ROOT, segment)
    origin, shape = grid.envelope(center)
    start = np.asarray(origin[::-1])
    end = start + shape
    require(
        (start >= 0).all() and (end <= raw.SHAPE).all(),
        "Field extends outside the fine scan",
    )
    patch = grid.original["fine"][geom.square(grid.shape, center, 2)].astype(float)
    local = (patch - origin).astype("<f4")
    require(
        np.array_equal(local.astype(float) + origin, patch),
        "Lossy translation to crop coordinates",
    )
    # Match the desktop project, including .5 ties when the crop origin is odd.
    rounded = np.rint(local.reshape(-1, 3)).astype(int)[:, ::-1] + start
    boxes = []
    pieces = []
    for point in rounded:
        lo = point - 6
        hi = point + 7
        require((lo >= start).all() and (hi <= end).all(), "Incomplete 13-cube margin")
        boxes.append((lo, hi))
        parts = {}
        for idx in product(
            *(
                range(int(a // raw.SIDE), int(b // raw.SIDE) + 1)
                for a, b in zip(lo, hi - 1, strict=True)
            )
        ):
            base = np.multiply(idx, raw.SIDE)
            parts[idx] = tuple(
                slice(int(a), int(b))
                for a, b in zip(
                    np.maximum(0, lo - base),
                    np.minimum(raw.SIDE, hi - base),
                    strict=True,
                )
            )
        require(sum(map(_size, parts.values())) == SIZE, "Incorrect cube partition")
        pieces.append(parts)
    cubes = raw.prepare(boxes)
    full = raw.prepare([(start, end)])
    require(
        set(cubes["objects"]) <= set(full["objects"])
        and {tuple(v) for v in cubes["chunks_zyx"]} == set().union(*pieces),
        "Unexpected source footprint",
    )
    meta = {
        "sample": SAMPLE,
        "segment": segment,
        "center_rc": list(center),
        "volume": raw.VOLUME,
        "level": 0,
        "pitch_um": cubes["pitch_um"],
        "origin_xyz": origin,
        "shape_zyx": shape,
        "grid_origin_rc": [i - 2 for i in center],
        "parent_xyz_sha256": digest(grid.original["fine"].tobytes()),
        "local_xyz_sha256": digest(local.tobytes()),
        "rounded_zyx": rounded.tolist(),
        "possible_chunks": cubes["chunk_count"],
        "header_sha256": raw.HEADER_PIN,
        "published_pins_sha256": PIN,
        "credit": CREDIT,
    }
    return _Site(pieces, rounded.tolist(), meta, full, cubes)


def layout(segment, center):
    """Return the 25 block-to-local-slice mappings and absolute rounded ZYX addresses."""
    site = _site(segment, center)
    return site.pieces, site.addresses


def _observe(state, patch, offset):
    state["observed_voxels"] += int(patch.size)
    for role, choose, op in (("min", np.argmin, min), ("max", np.argmax, max)):
        idx = np.unravel_index(choose(patch), patch.shape)
        value = int(patch[idx])
        point = (offset + idx).tolist()
        current = state[role]
        if (
            current is None
            or op(current, value) != current
            or (current == value and point < state[role + "_zyx"])
        ):
            state[role] = value
            state[role + "_zyx"] = point


def _scan(site, get, *, complete, cap, warm=()):
    """A received native block contributes to every box it touches, once."""
    hashes = {}

    def observe(coord, records):
        key = raw._key(coord)
        obj = get(key)
        if obj is None:
            return False
        data, expected = obj
        require(
            len(data) == raw.CHUNK_BYTES and digest(data) == expected,
            "Bad source bytes",
        )
        hashes[key] = expected
        block = np.frombuffer(data, np.uint8).reshape((raw.SIDE,) * 3)
        for record, support in zip(records, site.pieces, strict=True):
            if coord in support:
                slices = support[coord]
                origin = np.multiply(coord, raw.SIDE) + [s.start for s in slices]
                _observe(record, block[slices], origin)
        return True

    result = _schedule(site, observe, complete=complete, cap=cap, warm=warm)
    result["sha256"] = hashes
    return result


def _schedule(site, observe, *, complete, cap, warm=()):
    """Use the same acquisition decisions for native blocks and replayed cube slices."""
    require(type(complete) is bool, "Expected a Boolean complete flag")
    require(type(cap) is int and cap >= 0, "Invalid block cap")
    row, col = site.meta["grid_origin_rc"]
    records = [
        {
            "slot": i,
            "control_rc": [row + i // 5, col + i % 5],
            "rounded_zyx": address,
            "observed_voxels": 0,
            "min": None,
            "max": None,
            "min_zyx": None,
            "max_zyx": None,
        }
        for i, address in enumerate(site.addresses)
    ]
    seen = set()
    attempted = []
    used = []
    # Probe useful local data before any new object, preserving the greedy
    # tie-break among local options. A cached decisive witness can stop early.
    warm = set(warm)
    while True:
        ranks = {}
        for record, support in zip(records, site.pieces, strict=True):
            todo = support.keys() - seen
            if record["min"] != record["max"]:
                status = "varying"
            elif not todo:
                require(record["observed_voxels"] == SIZE, "Incomplete flat witness")
                status = "flat"
            else:
                status = "unknown"
                for k in todo:
                    if k in attempted:
                        continue
                    rank = ranks.setdefault(k, [0, 0, 0])
                    rank[0] += int(len(todo) == 1)
                    rank[1] += 1
                    rank[2] += _size(support[k])
            record["decision"] = status

        decisions = [a["decision"] for a in records]
        if not complete and "flat" in decisions:
            why = "constant witness"
            break
        if "unknown" not in decisions:
            why = "all"
            break
        if not ranks:
            why = "unavailable"
            break
        cached = warm.intersection(ranks)
        if not cached and len(attempted) >= cap:
            why = "budget"
            break
        winner = min(cached or ranks, key=lambda k: (tuple(-v for v in ranks[k]), k))
        if not cached:
            attempted.append(winner)
        if observe(winner, records):
            used.append(winner)
            seen.add(winner)
        require(not cached or winner in seen, "Cache changed during the probe")

    for record in records:
        n = record["observed_voxels"]
        record["coverage"] = "complete" if n == SIZE else "partial" if n else "none"
    return {
        **site.meta,
        "status": "flat present"
        if "flat" in decisions
        else ("unresolved" if "unknown" in decisions else "variation throughout"),
        "stop": why,
        "decision": decisions,
        "complete_requested": complete,
        "all_classified": "unknown" not in decisions,
        "controls": records,
        "observed_range": [
            None if a["min"] is None else [a["min"], a["max"]] for a in records
        ],
        "inspected_zyx": list(map(list, used)),
        "absent_zyx": [list(k) for k in attempted if k not in seen],
    }


def probe(segment, center, get, *, complete=False, cap=100):
    """Low-level deterministic replay. get(key) returns (bytes, trusted digest) or None.

    The cap limits calls including misses. The caller owns header and pin verification.
    Use run() for the authenticated, cache-aware and byte-budgeted interface.
    """
    return _scan(_site(segment, center), get, complete=complete, cap=cap)


class _Reader(build._Reader):
    """Use fine_reader's integrity and atomic cache protocol. One request per miss."""

    def __init__(self, root, budget, pins, scope):
        super().__init__(root, budget, pins)
        self.scope = set(scope)
        self.charged = []

    def _download(self, session, key):
        require(
            key in self.scope
            and key not in self.charged
            and raw.BASE == BASE
            and raw.VOLUME == "20260304131111",
            "Unexpected or repeated request",
        )
        n = raw._size(key)
        # Charge the full object before even an unsuccessful or interrupted attempt.
        self._debit(n)
        self.charged.append(key)
        with session.get(
            BASE + key,
            headers={"Accept-Encoding": "identity"},
            allow_redirects=False,
            stream=True,
            timeout=(8, 45),
        ) as response:
            h = response.headers
            if (
                response.status_code != 200
                or h.get("Content-Length") != str(n)
                or h.get("Content-Encoding", "identity").lower() != "identity"
                or "Transfer-Encoding" in h
                or "Content-Range" in h
            ):
                raise OSError(
                    f"Expected a full {n}-byte object, HTTP {response.status_code}. No retry."
                )
            try:
                data = response.raw.read(n, decode_content=False)
            except HTTPError as error:
                raise OSError(
                    "Interrupted fine object. Retry with the same cache."
                ) from error
            if len(data) != n:
                raise OSError("Interrupted fine object. Retry with the same cache.")
            return data

    def acquire(self, key):
        require(key in self.scope, "Unexpected source address")
        with requests.Session() as session:
            session.trust_env = False
            self._fetch_one(session, key)
        return self._load(key)


def _folder(cache):
    require(
        isinstance(cache, (str, Path)) and str(cache),
        "Supply a private cache directory",
    )
    root = fine.check_path(cache)
    require(
        ".." not in root.parts and (not root.exists() or root.is_dir()),
        "Invalid cache path",
    )
    for folder in (geom.ROOT, ROOT):
        build._separate(root, folder)
    return root


def _presence(reader, key):
    """Inspect cache metadata, never the CT payload, for a transfer estimate."""
    path = reader._path(key)
    require(
        not path.is_symlink()
        and all(not p.exists() or p.is_dir() for p in path.parents),
        "Invalid cache path, link or directory",
    )
    expected = reader._pin(key)
    sidecar = path.with_name(path.name + ".sha256")
    if os.path.lexists(sidecar):
        data = raw._read_file(sidecar, 65)
        require(re.fullmatch(b"[0-9a-f]{64}\n", data), "Malformed SHA-256 sidecar")
        saved = data[:-1].decode("ascii")
        require(expected in (None, saved), "Conflicting cache sidecar")
        expected = saved
    if not os.path.lexists(path):
        return False
    require(
        path.is_file() and path.stat().st_size == raw._size(key),
        "Wrong cached size or type",
    )
    require(
        expected is not None, "Unverified local object, use a trusted fine_reader cache"
    )
    return True


def _cost(source, available):
    missing = [key for key in source["objects"] if key not in available]
    n = sum(raw._size(key) for key in missing)
    return {
        "chunks": source["chunk_count"],
        "bytes_cold": source["bytes_upper"],
        "missing_chunks": len(missing) - int(raw.HEADER in missing),
        "header_missing": raw.HEADER in missing,
        "missing_bytes": n,
        "required_mib": build._mib(n),
    }


def _handoff(site, cache, available):
    spec = site.meta
    result = _cost(site.full, available)
    r, c = spec["center_rc"]
    segment = spec["segment"]
    maximum = result["required_mib"]
    command = [
        "python",
        "fieldmap_build.py",
        segment,
        str(r),
        str(c),
        f"--cache={cache or 'fine-cache'}",
    ]
    if maximum:
        command.extend(["--fetch", "--max-mib", str(maximum)])
    command.extend(["--output", f"field-{segment}-r{r}-c{c}"])
    result["command"] = shlex.join(command)
    return result


def _prepare(segment, center, cache, extra_pins, budget):
    site = _site(segment, center)
    pins = known_pins(extra_pins)
    root = None if cache is None else _folder(cache)
    reader = (
        None if root is None else _Reader(root, budget, pins, site.cubes["objects"])
    )
    existing = set()
    if reader:
        existing = {key for key in site.full["objects"] if _presence(reader, key)}
    return (
        site,
        reader,
        existing,
        {
            **site.meta,
            "format": "contrast-probe-1",
            "cube_side": SIDE,
            "probe": _cost(site.cubes, existing),
            "possible_zyx": site.cubes["chunks_zyx"],
            "cache_checked": reader is not None,
            "outside_pins": [key for key in site.cubes["objects"] if key not in pins],
            "header_bytes": raw.HEADER_BYTES,
            "chunk_bytes": raw.CHUNK_BYTES,
        },
    )


def plan(segment, center, cache=None, *, extra_pins=None):
    """Offline upper bound. File size and sidecars are inspected, CT is not read."""
    site, _, existing, result = _prepare(segment, center, cache, extra_pins, 0)
    result["full_build"] = _handoff(site, cache, existing)
    return result


def run(
    segment,
    center,
    cache,
    *,
    complete=False,
    fetch=False,
    max_mib=None,
    extra_pins=None,
):
    """Probe one field. A fresh-data limit can stop the run with unknown controls."""
    require(
        type(fetch) is bool and type(complete) is bool,
        "Use Boolean fetch and complete flags",
    )
    require(
        cache is not None, "Supply --cache, or choose --plan for an offline estimate"
    )
    require(
        (fetch and type(max_mib) is int and max_mib > 0)
        or (not fetch and max_mib is None),
        "Use --fetch and a positive integer --max-mib together",
    )
    budget = max_mib * MIB if fetch else 0
    site, reader, available, result = _prepare(
        segment, center, cache, extra_pins, budget
    )
    warm = {tuple(k) for k in site.cubes["chunks_zyx"] if raw._key(k) in available}
    ready = raw.HEADER in available
    if ready:
        reader._load(raw.HEADER)
    elif fetch and (warm or budget >= raw.CHUNK_BYTES + raw.HEADER_BYTES):
        reader.acquire(raw.HEADER)
        ready = True

    def get(key):
        if key in available:
            return reader._load(key)
        return reader.acquire(key) if fetch else None

    if ready:
        limit = (
            reader.remaining // raw.CHUNK_BYTES if fetch else site.cubes["chunk_count"]
        )
        outcome = _scan(site, get, complete=complete, cap=limit, warm=warm)
    else:
        outcome = _scan(site, get, complete=complete, cap=0)
        outcome["stop"] = "budget" if fetch else "missing header"
    require(
        set(reader.reads)
        == set(outcome["sha256"]) | ({raw.HEADER} if ready else set()),
        "Inconsistent probe read set",
    )
    result.update(outcome)
    result.update(
        sha256=dict(sorted(reader.reads.items())),
        budget_bytes=budget,
        charged_bytes=budget - reader.remaining,
        charged_keys=list(reader.charged),
        full_build=_handoff(site, cache, available.union(reader.reads)),
    )
    return result


def _output(path, cache):
    dest = fine.new_path(path)
    require(dest.suffix == ".json", "Choose a new .json receipt")
    for folder in (ROOT, geom.ROOT):
        build._separate(dest, folder)
    if cache is not None:
        build._separate(dest, _folder(cache))
    return dest


def _save(dest, payload):
    """Publish a complete receipt exclusively inside an existing private directory."""
    with TemporaryDirectory(dir=dest.parent) as t:
        temp = Path(t) / "report"
        temp.write_bytes(payload)
        dest.hardlink_to(temp)


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("segment", help="PHerc0343P segment ID")
    cli.add_argument("row", type=int, help="zero-based parent control row")
    cli.add_argument("column", type=int, help="zero-based parent control column")
    cli.add_argument("--cache", type=Path, help="trusted private fine_reader directory")
    cli.add_argument(
        "--plan",
        action="store_true",
        help="estimate missing payloads without reading CT",
    )
    cli.add_argument(
        "--complete",
        action="store_true",
        help="continue classifying after a flat control",
    )
    cli.add_argument(
        "--fetch",
        action="store_true",
        help="allow missing probe objects from the public scan",
    )
    cli.add_argument(
        "--max-mib", type=int, help="maximum fresh payload MiB, required with --fetch"
    )
    cli.add_argument(
        "--output", type=Path, help="also save the report to a new .json file"
    )
    a = cli.parse_args()
    if a.plan and (a.complete or a.fetch or a.max_mib is not None):
        cli.error("Use --plan without --fetch, --max-mib or --complete")
    try:
        dest = None if a.output is None else _output(a.output, a.cache)
        center = [a.row, a.column]
        result = (
            plan(a.segment, center, a.cache)
            if a.plan
            else run(
                a.segment,
                center,
                a.cache,
                complete=a.complete,
                fetch=a.fetch,
                max_mib=a.max_mib,
            )
        )
        body = json.dumps(result, sort_keys=True, indent=2, allow_nan=False)
        if dest is not None:
            _save(dest, (body + "\n").encode("utf-8"))
        print(body)
    except (ValueError, OSError, RuntimeError, requests.RequestException) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
