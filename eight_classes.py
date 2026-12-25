"""Audit PHerc0841 class shards only after the separate support and prediction stages."""

from __future__ import annotations

import argparse
import json
import os
from hashlib import sha256
from heapq import merge
from itertools import groupby
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import requests

import eight_labels as support
from nine_labels import BASE, boolean, dimensions, parts, require, strided

REPORT = support.ROOT / "classes.json"


def keys(segment):
    base = support.prefix(segment) + "inklabels.zarr/"
    return tuple(base + f"{level}/c/0/0" for level in range(3))


def _load(directory, segment, key, fetch, pin):
    require(key in keys(segment), "Unknown class object")
    target = Path(directory) / key
    require(not target.is_symlink(), "Unexpected annotation symlink")
    cached = target.is_file()
    if cached:
        raw = target.read_bytes()
    elif fetch:
        reply = requests.get(BASE + key, timeout=30, allow_redirects=False)
        reply.raise_for_status()
        require(reply.status_code == 200, "Expected a complete object")
        raw = reply.content
    else:
        raise FileNotFoundError(key)
    stamp = {"bytes": len(raw), "sha256": sha256(raw).hexdigest()}
    if pin is not None:
        require(pin == stamp, "Changed class shard " + key)
    if not cached:
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            tmp.write(raw)
        os.replace(tmp.name, target)
    return raw, stamp


def _tiles(obj, idx):
    for key, a in parts(*obj):
        yield key, idx, a


def _audit_level(obj, masks, references):
    """Stream the union of all non-fill tiles in coordinate order."""
    shape = dimensions(obj[0])[0]
    require(
        len(masks) == 2 and all(dimensions(m[0])[0] == shape for m in masks),
        "Different support shapes",
    )
    # Missing fine blocks have raw and binary errors at each nonzero coarse
    # sample, always in the coarse-only direction. Replace their contribution
    # only for present blocks. The shard edge is divisible by every stride.
    errors = {}
    for step, ref in references.items():
        require(
            step in (2, 4) and tuple(step * n for n in ref.shape) == shape,
            "Different pyramid shapes",
        )
        e = np.zeros((3, step, step), np.int64)
        e[0] = e[2] = np.count_nonzero(ref)
        errors[step] = e
    hist = np.zeros(256, np.int64)
    hist[0] = shape[0] * shape[1]
    counts = {
        name: {"pixels": 0, "positive": 0}
        for name in ("validation", "supervision", "intersection")
    }
    streams = [_tiles(o, i) for i, o in enumerate((obj, *masks))]
    for key, group in groupby(merge(*streams), key=lambda t: t[0]):
        blocks = {i: a for _, i, a in group}
        a = blocks.get(0)
        v = boolean(blocks[1]) if 1 in blocks else None
        s = boolean(blocks[2]) if 2 in blocks else None
        both = v & s if v is not None and s is not None else None
        for b, row in zip((v, s, both), counts.values(), strict=True):
            if b is not None:
                row["pixels"] += int(np.count_nonzero(b))
                if a is not None:
                    row["positive"] += int(np.count_nonzero((a > 0) & b))
        if a is None:
            continue
        hist[0] -= a.size
        hist += np.bincount(a.ravel(), minlength=256)
        for step, ref in references.items():
            y, x = (n // step for n in key)
            coarse = ref[y : y + a.shape[0] // step, x : x + a.shape[1] // step]
            marked = coarse > 0
            e = errors[step]
            e[0] -= np.count_nonzero(marked)
            e[2] -= np.count_nonzero(marked)
            for i, j in np.ndindex(step, step):
                fine = a[i::step, j::step]
                e[0, i, j] += np.count_nonzero(fine != coarse)
                e[1, i, j] += np.count_nonzero((fine > 0) & ~marked)
                e[2, i, j] += np.count_nonzero((fine == 0) & marked)
    for row in counts.values():
        row["negative"] = row["pixels"] - row["positive"]
    n = int(hist[1:].sum())
    return {
        "shape_rc": list(shape),
        "value_counts": {str(i): int(hist[i]) for i in np.flatnonzero(hist)},
        "positive": n,
        "positive_outside_supervision": n - counts["supervision"]["positive"],
        "support": counts,
        "mismatches_by_stride_and_phase_rc": {
            str(k): {
                "raw": e[0].tolist(),
                "binary": (e[1] + e[2]).tolist(),
                "fine_only": e[1].tolist(),
                "coarse_only": e[2].tolist(),
            }
            for k, e in errors.items()
        },
    }


def _support_report():
    raw = (support.ROOT / "support.json").read_bytes()
    data = json.loads(raw)
    require(
        data["source_hashes_sha256"] == support.SOURCES
        and set(data["segments"]) == set(support.SEGMENTS),
        "Wrong support release",
    )
    return data["segments"], sha256(raw).hexdigest()


def _segment(directory, segment, fetch, expected):
    paths = keys(segment)
    released, support_sha = _support_report()
    census = released[segment]
    if expected is not None:
        require(expected["support_sha256"] == support_sha, "Changed support report")
        require(
            set(expected["sources"]) == set(paths)
            and all(isinstance(p, dict) for p in expected["sources"].values()),
            "Changed class pins",
        )
    require(
        support.support(directory, segment, fetch) == census, "Support census mismatch"
    )
    stamps = {}
    objects = []
    for path in paths:
        meta = support.read(directory, path.removesuffix("c/0/0") + "zarr.json", fetch)
        pin = None if expected is None else expected["sources"][path]
        raw, stamps[path] = _load(directory, segment, path, fetch, pin)
        objects.append((meta, raw))
    level2 = strided(*objects[2])
    levels = []
    for l, obj in enumerate(objects):
        refs = {}
        if l < 2:
            refs[4 >> l] = level2
        if l == 0:
            refs[2] = strided(*objects[1])
        masks = [
            support.source(directory, segment, a, l, fetch) for a in support.SUPPORT
        ]
        record = _audit_level(obj, masks, refs)
        record["level"] = l
        row = census["levels"][l]
        for name in record["support"]:
            n = row[name] if name == "intersection" else row[name]["pixels"]
            require(record["support"][name]["pixels"] == n, "Support count changed")
        levels.append(record)
    marked = level2 > 0
    result = {
        "support_sha256": support_sha,
        "sources": stamps,
        "levels": levels,
        "level2_raw_sha256": sha256(level2.tobytes()).hexdigest(),
        "level2_bool_sha256": sha256(marked.tobytes()).hexdigest(),
    }
    if expected is not None:
        require(result == expected, "Class report mismatch")
    return marked, result


def _expected():
    report = json.loads(REPORT.read_bytes())
    require(
        report["source_base"] == BASE
        and report["positive_rule"] == "uint8 > 0"
        and set(report["segments"]) == set(support.SEGMENTS)
        and all(isinstance(v, dict) for v in report["segments"].values()),
        "Unexpected class release",
    )
    return report["segments"]


def classes(directory, segment, fetch=False):
    """Return raw level-2 marks. Use validation AND supervision to score them."""
    keys(segment)
    return _segment(directory, segment, fetch, _expected()[segment])[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--fetch", action="store_true", help="Download missing pinned data")
    p.add_argument(
        "--record",
        type=Path,
        help="Write a new audit. Existing release pins remain mandatory.",
    )
    a = p.parse_args()
    if a.record and a.record.exists():
        p.error("Report already exists")
    pins = None if a.record and not REPORT.exists() else _expected()
    segments = {}
    for k in support.SEGMENTS:
        _, segments[k] = _segment(
            a.cache, k, a.fetch, None if pins is None else pins[k]
        )
        print(k, segments[k]["levels"][2]["support"]["intersection"])
    if a.record:
        with a.record.open("x") as f:
            json.dump(
                {
                    "source_base": BASE,
                    "positive_rule": "uint8 > 0",
                    "segments": segments,
                },
                f,
                indent=2,
                sort_keys=True,
            )
            f.write("\n")


if __name__ == "__main__":
    main()
