# SPDX-License-Identifier: MIT
"""Count PHerc0343P fine CT objects before and after even crop translations, offline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import fieldmap_index as index
import fine_projection
import fine_reader as raw
import numpy as np
from field_return import require
from local_source import checked, digest

ROOT = Path(__file__).resolve().parent / "results/compact"
HISTORY = "4db6d41d8abcc4eec00137b3a2752437aa0d9aa2cb07d0fc819e63d674117d41"
FAILED = (103, 46, 57)
SIDES = ("canonical", "compact")
ORDER = (
    "rc",
    "canonical_zyx",
    "shape_zyx",
    "shift_zyx",
    "canonical_chunks",
    "compact_chunks",
)


def choose(start, length, lower, upper, limit):
    """Choose each signed shift independently using distances to the two chunk edges.

    All coordinates are integer voxel indices. [lower, upper) includes the guard.
    The centered crop [start, start + length) has at most 15 voxels of total slack.
    """
    values = np.broadcast_arrays(start, length, lower, upper, limit)
    require(
        all(a.dtype.kind in "iu" and np.all((0 <= a) & (a <= 2**31)) for a in values),
        "Use bounded integer addresses",
    )
    start, length, lower, upper, limit = [a.astype("i8", copy=False) for a in values]
    end = start + length
    slack = length - (upper - lower)
    require(
        np.all(
            (length % 16 == 0)
            & (lower < upper)
            & (0 <= slack)
            & (slack < 16)
            & (start == lower - slack // 2)
            & (end <= limit)
        ),
        "Expected a centered, aligned, in-bounds crop",
    )

    # A move can drop at most one chunk. Removing the first or last requires
    # reaching a known boundary. Round the required displacement UP to even.
    side = raw.SIDE
    first = (start // side) * side
    past = ((end - 1) // side + 1) * side
    positive = (first + side - start + 1) // 2 * 2
    negative = (end - past + side + 1) // 2 * 2
    # Clip the legal interval by guard, scan and original chunk extent.
    right = np.minimum(lower - start, np.minimum(limit, past) - end)
    left = np.minimum(end - upper, start - first)
    best = np.where(positive <= right, positive, 0)
    return np.where(
        (negative <= left) & ((best == 0) | (negative <= best)), -negative, best
    )


def _bounds(start, length):
    return start // raw.SIDE, (start + length - 1) // raw.SIDE + 1


def _restore(points, start):
    local = (points - start[:, None]).astype("<f4")
    require(
        np.array_equal(local.astype("f8") + start[:, None], points),
        "Inexact translation of a stored control",
    )
    return np.rint(local).astype("i8") + start[:, None]


def plans(segment, arrays=None):
    """Return the eligible fields of one segment in ascending (row, column) order."""
    require(segment in index.SEGMENTS, "Unknown PHerc0343P segment")
    data = index.load() if arrays is None else arrays
    r, c = np.nonzero(data["flags_" + segment] == 0)
    start = data["lower_zyx_" + segment][r, c].astype("i8")
    length = data["shape_zyx_" + segment][r, c].astype("i8")
    grid = index.grids(segment)["fine"]
    dr, dc = np.indices((5, 5)).reshape(2, -1) - 2
    points = grid[r[:, None] + dr, c[:, None] + dc, ::-1].astype("f8")
    require(np.isfinite(points).all() and (points >= 0).all(), "Missing source control")
    lower = np.floor(points.min(1)).astype("i8") - 24
    upper = np.ceil(points.max(1)).astype("i8") + 25
    shift = choose(start, length, lower, upper, raw.SHAPE)
    moved = start + shift
    require(
        np.all(
            (shift % 2 == 0)
            & (0 <= moved)
            & (moved <= lower)
            & (upper <= moved + length)
            & (moved + length <= raw.SHAPE)
        ),
        "Unsupported crop",
    )
    rounded = _restore(points, start)
    require(
        np.array_equal(_restore(points, moved), rounded), "A local rounding tie moved"
    )
    a, b = _bounds(start, length)
    x, y = _bounds(moved, length)
    require(np.all((a <= x) & (x < y) & (y <= b)), "Source set expanded")
    before, after = (b - a).prod(1), (y - x).prod(1)
    require(
        np.array_equal(before, data["chunks_" + segment][r, c])
        and np.array_equal(after < before, (shift != 0).any(1)),
        "Unexpected field cost",
    )
    return {
        "rc": np.column_stack((r, c)),
        "canonical_zyx": start,
        "compact_zyx": moved,
        "shape_zyx": length,
        "shift_zyx": shift,
        "canonical_chunks": before,
        "compact_chunks": after,
        "tie_visits": (points % 1 == 0.5).any(2).sum(1),
        "different_if_globally_rounded": (np.rint(points) != rounded).any(2).sum(1),
    }


def _history():
    receipt = json.loads(checked(ROOT / "history.json", HISTORY))
    known = receipt["sha256"]
    failed = receipt["failed"]
    require(
        len(known) == 1158
        and failed["key"] == raw._key(FAILED)
        and failed["status"] == 404
        and failed["key"] not in known,
        "Unexpected object history",
    )
    grid = np.zeros((np.asarray(raw.SHAPE) + raw.SIDE - 1) // raw.SIDE, dtype=bool)
    for key in known:
        coord = tuple(map(int, key.split("/")[-3:]))
        require(
            raw._key(coord) == key
            and all(0 <= k < n for k, n in zip(coord, grid.shape, strict=True)),
            "Unexpected chunk address",
        )
        grid[coord] = True
    return grid, failed


def _usage(start, length, known):
    """Count exact visits on the chunk lattice and missing keys per isolated field."""
    a, b = _bounds(start, length)
    uses = np.zeros_like(known, dtype="i4")
    missing = np.empty(len(start), dtype="i4")
    for i, (lo, hi) in enumerate(zip(a, b, strict=True)):
        box = tuple(map(slice, lo, hi))
        uses[box] += 1
        missing[i] = known[box].size - np.count_nonzero(known[box])
    return uses, missing


def _hist(a):
    u, n = np.unique(a, return_counts=True)
    return {str(k): int(v) for k, v in zip(u, n, strict=True)}


def _summary(data, usage, known, meta):
    delta = data["shift_zyx"]
    saving = data["canonical_chunks"] - data["compact_chunks"]
    rows = np.column_stack([data[k] for k in ORDER]).astype("<i4")
    reduced = int(np.count_nonzero(saving))
    require(
        np.all(usage["compact"] <= usage["canonical"])
        and len(rows) == meta["eligible"],
        "Field population or union differs",
    )
    result = {
        "fields": len(rows),
        "excluded": meta["refused"],
        "first_exclusion": meta["first_reason"],
        "reduced": reduced,
        "unchanged": len(rows) - reduced,
        "changed_axes": _hist(np.count_nonzero(delta, axis=1)),
        "shift_histogram": {k: _hist(v) for k, v in zip("zyx", delta.T, strict=True)},
        "saved_histogram": _hist(saving),
        "saved_separate_chunks": int(saving.sum()),
        "plan_sha256": digest(rows.tobytes()),
        "control_visits": 25 * len(rows),
        "half_voxel_visits": int(data["tie_visits"].sum()),
        "different_if_globally_rounded": int(
            data["different_if_globally_rounded"].sum()
        ),
        "additional_ready": int(
            np.count_nonzero(
                (data["canonical_missing"] > 0) & (data["compact_missing"] == 0)
            )
        ),
    }
    for kind in SIDES:
        counts = data[kind + "_chunks"]
        missing = data[kind + "_missing"]
        used = usage[kind] > 0
        require(
            int(usage[kind].sum()) == int(counts.sum())
            and int(usage[kind][~known].sum()) == int(missing.sum()),
            "Inconsistent visit accounting",
        )
        result[kind] = {
            "separate_chunks": int(counts.sum()),
            "chunk_histogram": _hist(counts),
            "separate_less_known": int(missing.sum()),
            "unique_chunks": int(used.sum()),
            "unique_less_known": int(np.count_nonzero(used & ~known)),
            "unique_unattempted": int(np.count_nonzero(used & ~known))
            - int(used[FAILED]),
            "union_zyx_sha256": digest(np.argwhere(used).astype("<i4").tobytes()),
            "ready_fields": int(np.count_nonzero(missing == 0)),
            "using_observed_404_key": int(usage[kind][FAILED]),
        }
    return result


def build():
    """Recompute the census without opening CT, requesting objects or building fields."""
    known, failed = _history()
    arrays = index.load()
    info = index.metadata()
    total = {k: np.zeros_like(known, dtype="i4") for k in SIDES}
    segments = {}
    all_data = []
    affected = []
    ready = []
    for segment in sorted(index.SEGMENTS):
        data = plans(segment, arrays)
        usage = {}
        for kind in SIDES:
            usage[kind], data[kind + "_missing"] = _usage(
                data[kind + "_zyx"], data["shape_zyx"], known
            )
            total[kind] += usage[kind]
        meta = info["segments"][segment]
        segments[segment] = _summary(data, usage, known, meta)
        segments[segment]["fine_xyz_sha256"] = meta["fine_xyz_sha256"]
        all_data.append(data)
        visits = {}
        for kind in SIDES:
            lo, hi = _bounds(data[kind + "_zyx"], data["shape_zyx"])
            visits[kind] = ((lo <= FAILED) & (FAILED < hi)).all(1)
        benefit = (data["compact_missing"] == 0) & (data["canonical_missing"] > 0)
        for i in np.flatnonzero(visits["canonical"] | benefit):
            row = {
                "segment": segment,
                "center_rc": data["rc"][i].tolist(),
                "shift_zyx": data["shift_zyx"][i].tolist(),
                "canonical_chunks": int(data["canonical_chunks"][i]),
                "compact_chunks": int(data["compact_chunks"][i]),
                "canonical_missing": int(data["canonical_missing"][i]),
                "compact_missing": int(data["compact_missing"][i]),
            }
            if visits["canonical"][i]:
                affected.append({**row, "still_requested": bool(visits["compact"][i])})
            if benefit[i]:
                ready.append(row)
    joined = {k: np.concatenate([a[k] for a in all_data]) for k in all_data[0]}
    result = _summary(joined, total, known, info["totals"])
    require(
        len(ready) == result["additional_ready"]
        and len(affected) == result["canonical"]["using_observed_404_key"]
        and sum(r["still_requested"] for r in affected)
        == result["compact"]["using_observed_404_key"],
        "Disagreement on object history",
    )
    return {
        "format": "pherc0343p-compact-census-1",
        "sample": index.SAMPLE,
        "volume": raw.VOLUME,
        "pitch_um": info["pitch_um"],
        "index_sha256": index.INDEX_PIN,
        "history_sha256": HISTORY,
        "chunk_bytes": raw.CHUNK_BYTES,
        "header_bytes": raw.HEADER_BYTES,
        "known_chunk_count": int(known.sum()),
        "failed_attempt": failed,
        "plan_columns": list(ORDER),
        "totals": result,
        "segments": segments,
        "using_failed_key": affected,
        "newly_covered_by_history": ready,
        "scope": "Retrospective geometry and key accounting. No current availability or timing measurements.",
        "credit": "Vesuvius Challenge and contributors, CC BY-NC 4.0. Planning and checks by OpenAI Codex agents.",
    }


def encoded(result):
    return (
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def verify():
    """Authenticate the original geometry gates and replay the published results."""
    index.verify()
    result = build()
    require(
        encoded(result) == (ROOT / "census.json").read_bytes(), "Compact census differs"
    )
    return result["totals"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    options = cli.add_mutually_exclusive_group(required=True)
    options.add_argument(
        "--verify",
        action="store_true",
        help="check the original index and saved counts",
    )
    options.add_argument("--output", type=Path, help="write a new JSON receipt")
    args = cli.parse_args()
    try:
        if args.verify:
            summary = verify()
        else:
            dest = fine_projection.new_path(args.output)
            require(dest.suffix == ".json", "Use a new .json file")
            result = build()
            with TemporaryDirectory(dir=dest.parent) as tmp:
                p = Path(tmp) / "report"
                p.write_bytes(encoded(result))
                dest.hardlink_to(p)
            summary = result["totals"]
        print(json.dumps(summary, indent=2, sort_keys=True))
    except (OSError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
