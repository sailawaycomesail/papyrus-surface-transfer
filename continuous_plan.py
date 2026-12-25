"""Offline location selection for the continuous 9 µm engineering check.

Uses released surface geometry, registered dimensions, previous rosters and
a frozen index of cache observations. Does not fetch data or read voxel values.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

import pooled_grid as pg
from ink_patch import released

ROOT = Path(__file__).resolve().parent / "results" / "continuous"
RES = Path(pg.__file__).resolve().parent / "results"
FLAGS = {
    "old_payload": 1,
    "december_payload": 2,
    "old_possible_fill": 4,
    "december_possible_fill": 8,
    "prior_and_prospective": 16,
    "validation_and_survey": 32,
    "earlier_detector_and_examples": 64,
    "historical_ink": 128,
}
HARD = 32 | 64 | 128
STEP = 64
PAD = 1e-6


def read(path):
    return json.loads(path.read_bytes())


def sha(a):
    return sha256(a.tobytes()).hexdigest()


def box_chunks(lo, hi):
    """ZYX indices covering an inclusive box, including its trilinear neighbors."""
    return product(*(range(a // 64, b // 64 + 1) for a, b in zip(lo, hi, strict=True)))


def history(case, raw):
    """Union both scans by chunk coordinate and add published reservations."""
    folder, sample, _ = pg.CASES[case]
    reg = read(RES / f"{sample}.json")
    shape = np.maximum(reg["source_shape_zyx"], reg["target_shape_zyx"])
    if (
        raw.shape != tuple((shape + 63) // 64)
        or raw.dtype != np.uint8
        or raw.max() >= 16
    ):
        raise ValueError("Wrong cache index")
    a = raw.copy()

    def put(bit, pts):
        points = np.asarray(list(pts), dtype=np.int64)
        if points.size:
            if (
                points.ndim != 2
                or points.shape[1] != 3
                or (points < 0).any()
                or (points >= a.shape).any()
            ):
                raise ValueError("Invalid chunk coordinates")
            a[tuple(points.T)] |= bit

    put(16, read(RES / "prospective/prior-chunks.json")[sample])
    earlier = read(RES / f"prospective/{sample}-plan.json")
    put(
        16,
        (
            (z + d, y, x)
            for r in earlier["sites"]
            for z, y, x in [r["block_zyx"]]
            for d in (-1, 0, 1)
        ),
    )
    old = read(RES / folder / "plan.json")
    validation = old if case == "w016" else old["validation"]
    survey = read(RES / folder / "survey.json")
    put(32, (z for row in validation + survey["sites"] for z in row["footprint_zyx"]))
    gp = read(RES / f"earlier/{case}-plan.json")["eligible"]
    put(64, (z for row in gp for z in row["chunks"]))
    extra = read(RES / f"earlier/{case}-example.json")["xy"]
    put(64, (z for row in extra.values() for z in row["xy_chunks_zyx"]))
    if case == "w016":
        tests = read(RES / "ink_transfer/test.json")
        put(128, (z for r in tests for z in r["all_ct_chunks_zyx"]))
        for r in (
            read(RES / "ink_transfer/train.json")
            + read(RES / "ink/inputs.json")["tiles"]
        ):
            put(128, box_chunks(r["lo"][::-1], r["hi"][::-1]))
    # Half-open UV footprints, in nm. Include the GP detector's tangent halo.
    bounds = []
    for rows, side in [(validation, 128), (survey["sites"], survey.get("side", 128))]:
        for row in rows:
            p = np.array(row["origin_rc"])
            bounds.append([p * 9596, (p + side) * 9596])
    for row in gp:
        p = np.array(row["block"]) * 64
        bounds.append([(p - 1) * 7910, (p + 65) * 7910])
    return a, np.array(bounds), np.array(reg["target_shape_zyx"])


def tile_bounds(g, shape, r, c):
    """One 64-square read with one extra geometry pixel on each side."""
    q, off = pg.patch(g, (r - 1, c - 1), (66, 66))
    xyz, normal, ok = pg.lattice(q, off, (66, 66))
    if not ok.all():
        return None
    inner = np.s_[1:-1, 1:-1]
    # Every intermediate depth is an affine combination of the two endpoints.
    p = pg.points(xyz[inner], normal[inner], ok[inner], pg.DEPTH[[0, -1]])
    p = p.reshape(-1, 3)[:, ::-1]
    lo = np.floor(p.min(axis=0) - PAD).astype(int)
    hi = np.ceil(p.max(axis=0) + PAD).astype(int)
    if (lo < 0).any() or (hi >= shape).any():
        return None
    return frozenset(box_chunks(lo, hi))


def overlap(bounds, low, high):
    if not len(bounds):
        return False
    return bool(np.any(np.all((bounds[:, 0] < high) & (bounds[:, 1] > low), axis=1)))


def candidates(case, group, g, ok, occupied, prior_uv, tile, selected):
    fresh = group == "fresh"
    side = 128 if fresh else (512 if case == "w016" else 256)
    margin = 96 if fresh else 128
    width = side + 2 * margin
    phase = 64 if fresh else 0
    count = Counter()
    candidates = []
    dims = np.array(g.shape[:2]) * 5
    axes = [range(phase, n - side + 1, 128) for n in dims]
    for r, c in product(*axes):
        count["total"] += 1
        p = np.array((r, c)) - margin
        # The outermost row and column are geometry-only tangent support.
        low = p - 1
        high = p + width + 1
        if (low < 0).any() or (high > dims).any():
            count["border"] += 1
            continue
        a, b = low // 5, (high - 1) // 5
        if (b >= ok.shape).any() or not ok[a[0] : b[0] + 1, a[1] : b[1] + 1].all():
            count["surface_gap"] += 1
            continue
        chunks = set()
        for i, j in product(range(0, width, STEP), repeat=2):
            part = tile(int(p[0]) + i, int(p[1]) + j)
            if part is None:
                count["bad_frame_or_bounds"] += 1
                break
            chunks.update(part)
        else:
            count["complete"] += 1
            flags = occupied[tuple(np.array(sorted(chunks)).T)]
            any_ct = int(np.count_nonzero(flags & 3))
            hits = int(np.count_nonzero(flags))
            if not any_ct:
                count["no_payload_overlap"] += 1
            if not hits:
                count["no_history_overlap"] += 1
            if np.any(flags & 32):
                count["validation_or_survey"] += 1
            elif np.any(flags & 64):
                count["earlier_detector_or_example"] += 1
            elif np.any(flags & 128):
                count["historical_ink"] += 1
            elif overlap(prior_uv, low * 9596, high * 9596):
                count["prior_uv"] += 1
            elif fresh and hits:
                count["other_history"] += 1
            else:
                candidates.append((Fraction(hits, len(chunks)), r, c, chunks))
    count["eligible"] = len(candidates)
    chosen = []
    for _, r, c, chunks in sorted(candidates):
        p = np.array((r, c)) - margin
        previous = [x for x in selected + chosen if x["case"] == case]
        windows = np.array(
            [
                [
                    np.array(x["context_rc"][:2]) - 1,
                    np.array(x["context_rc"][:2]) + x["context_rc"][2:] + 1,
                ]
                for x in previous
            ]
        )
        if overlap(windows, p - 1, p + width + 1) or any(
            not chunks.isdisjoint(map(tuple, x["chunks_zyx"])) for x in previous
        ):
            count["other_selection"] += 1
            continue
        if len(chosen) >= 2:
            count["beyond_limit"] += 1
            continue
        indices = np.array(sorted(chunks))
        flags = occupied[tuple(indices.T)]
        chosen.append(
            {
                "case": case,
                "id": f"{case}-{group}-{1 + len(chosen)}",
                "group": group,
                "origin_rc": [r, c],
                "shape_rc": [side, side],
                "context_rc": [*p.tolist(), width, width],
                "chunks_zyx": indices.tolist(),
                "total_chunks": len(chunks),
                "overlap": {
                    k: int(np.count_nonzero(flags & bit))
                    for k, bit in {
                        **FLAGS,
                        "either_payload": 3,
                        "any_history": 255,
                    }.items()
                },
            }
        )
    count["selected"] = len(chosen)
    return chosen, dict(count)


def plan():
    receipt = read(ROOT / "history.json")
    if receipt["flags"] != FLAGS:
        raise ValueError("Unexpected history convention")
    result = {
        "history": sha256((ROOT / "history.npz").read_bytes()).hexdigest(),
        "counts": {},
        "rows": [],
    }
    with np.load(ROOT / "history.npz", allow_pickle=False) as src:
        for case in ("w016", "46527"):
            mask = src[case]
            if sha(mask) != receipt["cases"][case]["sha256"]:
                raise ValueError("History hash mismatch")
            occupied, prior_uv, shape = history(case, mask & 15)
            if not np.array_equal(mask, occupied):
                raise ValueError("Published reservations changed")
            g = released(case)
            ok = pg.cells(g.astype(float))

            def one(r, c, g=g, shape=shape):
                return tile_bounds(g, shape, r, c)

            cached = lru_cache(maxsize=None)(one)
            for group in ("reserved", "fresh") if case == "w016" else ("reserved",):
                rows, stats = candidates(
                    case, group, g, ok, occupied, prior_uv, cached, result["rows"]
                )
                result["rows"].extend(rows)
                result["counts"][case + "-" + group] = stats
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--verify",
        action="store_true",
        help="Check the distributed plan without writing",
    )
    args = p.parse_args()
    result = plan()
    out = ROOT / "plan.json"
    if args.verify:
        if result != read(out):
            raise ValueError("Recomputed roster differs")
    else:
        with out.open("x") as f:
            json.dump(result, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
            f.write("\n")
    print(json.dumps(result["counts"], indent=2))
    for row in result["rows"]:
        print(
            row["id"],
            row["origin_rc"],
            row["context_rc"],
            row["total_chunks"],
            row["overlap"],
        )
