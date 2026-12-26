# SPDX-License-Identifier: MIT
"""Look up known flat or varying control cubes on eight PHerc0343P meshes offline."""

import argparse
import io
import json

import numpy as np

import contrast_edit as edit
import contrast_probe as probe
import fieldmap_index as index
import fine_reader as raw
from field_return import require
from local_source import checked

ROOT = probe.ROOT
CATALOG = "c34de70206f639de76574a268c97993693ce31d06081dbb2e4cc7e6c9bd9c7b9"
SOURCES = "c845d63bb92484c25934d12dedd753094cc92cc9f639eda4a5ad1bf523ac84dc"
OFFSETS = np.array([(r, c) for r in range(-2, 3) for c in range(-2, 3)])


def pins():
    """Retrospective union after both fresh studies, with the header counted once."""
    known = probe.known_pins()
    for site in edit.info()["sites"].values():
        probe._merge(known, site["fine"]["sha256"])
    require(len(known) == 906, "Neighboring source union changed")
    extra = json.loads(checked(ROOT / "holdout/objects.json", SOURCES))
    probe._merge(known, extra["sha256"])
    require(
        len(known) == 1031 and known[raw.HEADER] == raw.HEADER_PIN,
        "Incorrect catalog sources",
    )
    enriched = json.loads(
        checked(
            ROOT / "enriched/objects.json",
            "8fc0fbc9122639c936ed4880c41993f8d311d9ef5c7055e65ffc1c35399ab42b",
        )
    )
    probe._merge(known, enriched["sha256"])
    require(len(known) == 1147, "Incorrect targeted follow-up")
    return known


def read():
    with np.load(
        io.BytesIO(checked(ROOT / "catalog.npz", CATALOG)), allow_pickle=False
    ) as z:
        require(z.files == ["zyx", "cubes"], "Unexpected arrays")
        pos, cubes = z["zyx"], z["cubes"]
    require(
        pos.shape == (3830, 3)
        and pos.dtype == "<i8"
        and cubes.shape == (3830, 13, 13, 13)
        and cubes.dtype == np.uint8,
        "Invalid catalog",
    )
    ordered = np.ravel_multi_index(pos.T, raw.SHAPE)
    require((np.diff(ordered) > 0).all(), "Unsorted or duplicate centers")
    return pos, cubes


def candidates(table, seg):
    """One row per eligible field. Preserve desktop rounding after crop translation."""
    r, c = np.where(table["flags_" + seg] == 0)
    xyz = index.grids(seg)["fine"]
    pts = xyz[r[:, None] + OFFSETS[:, 0], c[:, None] + OFFSETS[:, 1], ::-1].astype(
        float
    )
    origin = table["lower_zyx_" + seg][r, c, None, :].astype(np.int64)
    local = (pts - origin).astype("<f4")
    require(np.array_equal(local + origin, pts), "Lossy crop translation")
    return np.column_stack((r, c)), np.rint(local).astype(np.int64) + origin


def coverage(pts, keys):
    """A 13-cube can touch at most two 128-chunks per axis. Test all eight corners."""
    shape = np.ceil(np.array(raw.SHAPE) / raw.SIDE).astype(int)
    occupied = np.zeros(shape, bool)
    occupied[
        tuple(
            np.array(
                [
                    list(map(int, key.split("/")[-3:]))
                    for key in keys
                    if key != raw.HEADER
                ]
            ).T
        )
    ] = True
    require(((pts >= 6) & (pts + 6 < raw.SHAPE)).all(), "Off-volume cube")
    low, high = (pts - 6) // raw.SIDE, (pts + 6) // raw.SIDE
    present = np.ones(pts.shape[:-1], bool)
    for z in (low, high):
        for y in (low, high):
            for x in (low, high):
                present &= occupied[z[..., 0], y[..., 1], x[..., 2]]
    return present


def slots(points, pos):
    ids = np.ravel_multi_index(pos.T, raw.SHAPE)
    query = np.ravel_multi_index(np.moveaxis(np.asarray(points), -1, 0), raw.SHAPE)
    a = np.minimum(np.searchsorted(ids, query), len(ids) - 1)
    return np.where(ids[a] == query, a, -1)


def measure(which, flat):
    known = which >= 0
    fixed = known & flat[np.maximum(which, 0)]
    counts = fixed.sum(axis=-1)
    status = np.where(
        counts > 0,
        "flat present",
        np.where(known.all(axis=-1), "variation throughout", "unresolved"),
    )
    return status, known.sum(axis=-1), counts


def lookup(seg, rc):
    pos, cubes = read()
    _, points = probe.layout(seg, rc)
    which = slots(points, pos)
    flat = np.ptp(cubes, axis=(1, 2, 3)) == 0
    status, n, k = measure(which, flat)
    rows = []
    for (dr, dc), point, j in zip(OFFSETS, points, which, strict=True):
        rows.append(
            {
                "control_rc": (np.array(rc) + [dr, dc]).tolist(),
                "zyx": list(map(int, point)),
                "cube_index": int(j) if j >= 0 else None,
                "range": [int(cubes[j].min()), int(cubes[j].max())] if j >= 0 else None,
                "status": "unknown" if j < 0 else "flat" if flat[j] else "varying",
            }
        )
    return {
        "segment": seg,
        "center_rc": rc,
        "status": str(status),
        "flat": int(k),
        "known": int(n),
        "unknown": 25 - int(n),
        "controls": rows,
        "credit": probe.CREDIT,
    }


def verify_source(cache, keys, pos, cubes):
    """Group the eight potential cuboid pieces by source to read each block just once."""
    reader = raw.Reader(cache, pins=keys)
    reader._load(raw.HEADER)
    found = np.zeros_like(cubes)
    filled = np.zeros_like(cubes, bool)
    by_key = {}
    for i, p in enumerate(pos):
        for idx in np.ndindex(*((p + 6) // 128 - (p - 6) // 128 + 1)):
            offset = ((p - 6) // 128 + idx) * 128
            lo, hi = np.maximum(p - 6, offset), np.minimum(p + 7, offset + 128)
            dst = (i, *map(slice, lo - p + 6, hi - p + 6))
            src = tuple(map(slice, lo - offset, hi - offset))
            by_key.setdefault(raw._key(tuple(map(int, offset // 128))), []).append(
                (dst, src)
            )
    require(set(by_key) <= keys.keys(), "Unobserved source object")
    for key in sorted(keys):
        if key == raw.HEADER:
            continue
        block = np.frombuffer(reader._load(key)[0], np.uint8).reshape(128, 128, 128)
        for dst, src in by_key.get(key, []):
            require(not filled[dst].any(), "Repeated assignment")
            found[dst] = block[src]
            filled[dst] = True
    require(filled.all() and np.array_equal(found, cubes), "Source cache differs")
    return len(by_key)


def inventory(cache=None):
    table = index.load()
    keys = pins()
    pos, cubes = read()
    flat = np.ptp(cubes, axis=(1, 2, 3)) == 0
    seen = np.zeros(len(pos), bool)
    records = []
    meshes = {}
    for seg in sorted(index.SEGMENTS):
        rc, pts = candidates(table, seg)
        indices = slots(pts, pos)
        have = indices >= 0
        require(
            np.array_equal(have, coverage(pts, keys)), "Missing or unsupported cube"
        )
        seen[indices[have]] = True
        status, known, constant = measure(indices, flat)
        decided = status != "unresolved"
        center = indices[:, 12]
        varying = (center >= 0) & ~flat[np.maximum(center, 0)]
        meshes[seg] = {
            "fields": len(rc),
            "some_known": int((known > 0).sum()),
            "all_known": int((known == 25).sum()),
            "flat_present": int((constant > 0).sum()),
            "variation_throughout": int((status == "variation throughout").sum()),
            "flat_with_center_varying": int(((constant > 0) & varying).sum()),
            "flat_with_center_unknown": int(((constant > 0) & (center < 0)).sum()),
        }
        for i in np.nonzero(decided)[0]:
            records.append(
                {
                    "segment": seg,
                    "center_rc": rc[i].tolist(),
                    "status": str(status[i]),
                    "known": int(known[i]),
                    "flat": int(constant[i]),
                }
            )
    counts = {
        k: sum(v[k] for v in meshes.values()) for k in next(iter(meshes.values()))
    }
    require(
        seen.all()
        and counts["fields"] == 59682
        and len(records) == 397
        and counts["flat_present"] == 257
        and flat.sum() == 38,
        "Unexpected coverage",
    )
    result = {
        "all": counts,
        "by_segment": meshes,
        "addresses": len(pos),
        "constant_addresses": int(flat.sum()),
        "credit": probe.CREDIT,
    }
    if cache is not None:
        result["chunks_contributing"] = verify_source(cache, keys, pos, cubes)
    return result, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--field", nargs=3, metavar=("SEGMENT", "ROW", "COL"))
    action.add_argument(
        "--list",
        choices=("flat", "varying"),
        help="List only fields with a conclusive verdict",
    )
    action.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--cache", help="Check every original object offline with --verify"
    )
    a = parser.parse_args()
    try:
        require(a.verify or a.cache is None, "Use --cache with --verify")
        if a.field:
            seg, r, c = a.field
            out = lookup(seg, [int(r), int(c)])
        else:
            out, rows = inventory(a.cache)
            if a.list:
                target = "flat present" if a.list == "flat" else "variation throughout"
                out = [row for row in rows if row["status"] == target]
        print(json.dumps(out, indent=2))
    except (KeyError, ValueError, TypeError, IndexError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
