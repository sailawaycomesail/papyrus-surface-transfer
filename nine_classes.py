"""Rebuild the PHerc0009B annotation audit separately from support selection."""

from __future__ import annotations

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import requests

import nine_labels as masks
from nine_labels import require

REPORT = masks.ROOT / "classes.json"
KEYS = tuple(masks.PREFIX + f"inklabels.zarr/{level}/c/0/0" for level in range(3))


def _payload(directory, key, fetch, pin):
    """Accept only a fixed class key. An existing cache entry must match its pin."""
    require(key in KEYS, "Unknown annotation object")
    path = Path(directory) / key
    require(not path.is_symlink(), "Unexpected annotation symlink")
    cached = path.is_file()
    if cached:
        raw = path.read_bytes()
    elif fetch:
        reply = requests.get(masks.BASE + key, timeout=30, allow_redirects=False)
        reply.raise_for_status()
        require(reply.status_code == 200, "Expected a complete S3 object")
        raw = reply.content
    else:
        raise FileNotFoundError(key)
    stamp = {"bytes": len(raw), "sha256": sha256(raw).hexdigest()}
    if pin is not None:
        require(stamp == pin, "Annotation pin mismatch " + key)
    if not cached:
        path.parent.mkdir(exist_ok=True, parents=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(raw)
        os.replace(tmp.name, path)
    return raw, stamp


def _level(obj, support, references):
    """Full-canvas class counts and every finer-to-coarser sampling phase."""
    shape = masks.dimensions(obj[0])[0]
    tables = []
    for src in support:
        require(masks.dimensions(src[0])[0] == shape, "Different support canvas")
        tables.append({k: masks.boolean(x) for k, x in masks.parts(*src)})
    val, sup = tables
    require(
        all(
            not v.any() or (k in sup and not (v & ~sup[k]).any())
            for k, v in val.items()
        ),
        "Validation outside supervision",
    )
    counts = [sum(int(np.count_nonzero(b)) for b in table.values()) for table in tables]
    positives = [0, 0]
    hist = np.zeros(256, dtype=np.int64)
    hist[0] = shape[0] * shape[1]
    phases = {}
    for stride, ref in references.items():
        require(
            stride in (2, 4) and tuple(stride * i for i in ref.shape) == shape,
            "Different pyramid shapes",
        )
        # Initially the fine raster is all zero. Replace each present tile's
        # contribution once. Origins and clipped dimensions divide by stride.
        phases[stride] = np.full(
            (2, stride, stride), np.count_nonzero(ref), dtype=np.int64
        )
    for key, a in masks.parts(*obj):
        hist[0] -= a.size
        hist += np.bincount(a.ravel(), minlength=256)
        for i, table in enumerate(tables):
            if key in table:
                positives[i] += int(np.count_nonzero((a > 0) & table[key]))
        for stride, ref in references.items():
            r, c = (n // stride for n in key)
            b = ref[r : r + a.shape[0] // stride, c : c + a.shape[1] // stride]
            marked = b > 0
            mismatch = phases[stride]
            mismatch -= np.count_nonzero(b)
            for i, j in np.ndindex(stride, stride):
                fine = a[i::stride, j::stride]
                mismatch[0, i, j] += np.count_nonzero(fine != b)
                mismatch[1, i, j] += np.count_nonzero((fine > 0) != marked)
    n_positive = int(hist[1:].sum())
    return {
        "shape_rc": list(shape),
        "value_counts": {str(i): int(hist[i]) for i in np.flatnonzero(hist)},
        "n_positive": n_positive,
        "n_positive_outside_supervision": n_positive - positives[1],
        "support": {
            name: {"n_pixels": count, "n_positive": n, "n_negative": count - n}
            for name, count, n in zip(masks.SUPPORT, counts, positives, strict=True)
        },
        "mismatches_by_stride_and_phase_rc": {
            str(k): {"raw": m[0].tolist(), "binary": m[1].tolist()}
            for k, m in phases.items()
        },
    }


def _audit(directory, fetch, expected):
    """Verify mask compatibility before opening any annotation values."""
    support_path = masks.ROOT / "support.json"
    support_raw = support_path.read_bytes()
    support = json.loads(support_raw)
    require(support["source_hashes_sha256"] == masks.SOURCES, "Support pins changed")
    pins = None
    if expected is not None:
        pins = expected["sources"]
        require(
            set(pins) == set(KEYS) and all(isinstance(p, dict) for p in pins.values()),
            "Missing or extra class pins",
        )
        require(
            expected["support_sha256"] == sha256(support_raw).hexdigest(),
            "Support report changed",
        )
    require(masks.support(directory, fetch) == support, "Support census mismatch")
    stamps = {}
    objects = []
    for level, key in enumerate(KEYS):
        meta = masks.read(directory, key.removesuffix("c/0/0") + "zarr.json", fetch)
        raw, stamps[key] = _payload(
            directory, key, fetch, None if pins is None else pins[key]
        )
        objects.append((meta, raw))
    level2 = masks.strided(*objects[2])
    results = []
    for level, obj in enumerate(objects):
        refs = {}
        if level < 2:
            refs[4 >> level] = level2
        if level == 0:
            refs[2] = masks.strided(*objects[1])
        pairs = [masks.source(directory, a, level, fetch) for a in masks.SUPPORT]
        stats = _level(obj, pairs, refs)
        stats["level"] = level
        for name in masks.SUPPORT:
            require(
                stats["support"][name]["n_pixels"]
                == support["levels"][level][name]["positive_mask_pixels"],
                "Support census mismatch",
            )
        results.append(stats)
    marked = level2 > 0
    report = {
        "sources": stamps,
        "support_sha256": sha256(support_raw).hexdigest(),
        "source_base": masks.BASE,
        "levels": results,
        "level2_positive_rule": "uint8 > 0",
        "level2_raw_sha256": sha256(level2.tobytes()).hexdigest(),
        "level2_bool_sha256": sha256(marked.tobytes()).hexdigest(),
    }
    if expected is not None:
        require(
            report == expected, "Annotation audit differs from the published result"
        )
    return marked, report


def classes(directory, fetch=False):
    """Return raw level-2 marks in YX order. Apply the evaluation mask separately."""
    return _audit(directory, fetch, json.loads(REPORT.read_bytes()))[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache", type=Path, required=True, help="Local annotation and support cache"
    )
    p.add_argument(
        "--fetch", action="store_true", help="Retrieve missing public objects"
    )
    p.add_argument(
        "--record",
        type=Path,
        help="Write a new report. Existing release pins are always enforced.",
    )
    a = p.parse_args()
    if a.record and a.record.exists():
        p.error("Report already exists")
    expected = (
        None if a.record and not REPORT.exists() else json.loads(REPORT.read_bytes())
    )
    _, result = _audit(a.cache, a.fetch, expected)
    if a.record:
        with a.record.open("x") as f:
            json.dump(result, f, indent=2, sort_keys=True)
            f.write("\n")
    print(json.dumps(result["levels"][2], indent=2))


if __name__ == "__main__":
    main()
