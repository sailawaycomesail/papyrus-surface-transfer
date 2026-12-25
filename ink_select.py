"""Replay the 16-pixel-lattice PHerc0139 evaluation selection, without CT or ink.

The default uses the bundled geometry-only candidates. --rebuild also checks
their completeness against local copies of the published grids and supervision.
"""

import argparse
import gzip
import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from ink import PLANES
from ink_split import (
    CACHE,
    MANIFEST,
    OUT,
    SEGMENTS,
    SIZE,
    actual_chunks,
    bounds,
    boxes,
    geometry,
    load_grid,
    prior,
    read,
    read_labels,
    separate,
    sha,
    xyz_chunks,
)
from scipy.ndimage import map_coordinates
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

BASE = Path(__file__).resolve().parent / "results" / "ink_transfer"
CANDIDATES = BASE / "candidates.json.gz"
BLANKS = BASE / "blank-intersection.json"
STEP = 16


def cached(segment):
    """Require hash-matched local files. There is no download fallback."""
    meta = MANIFEST["segments"][segment]
    grid_dir = CACHE / meta["grid_path"]
    sup_dir = CACHE / meta["label_path"] / "supervision.zarr"
    for folder, files in (
        (grid_dir, ("meta.json", "x.tif", "y.tif", "z.tif")),
        (sup_dir, ("zarr.json", "0/zarr.json", "0/c/0/0")),
    ):
        for name in files:
            path = folder / name
            if sha(path) != meta["sha256"][str(path.relative_to(CACHE))]:
                raise ValueError(f"Changed input {name}")
    grid, info = load_grid(grid_dir)
    mask = read_labels(sup_dir)
    if (
        not np.allclose(info["scale"], [0.05, 0.05])
        or mask.shape != tuple(20 * np.asarray(grid.shape[:2]))
        or mask.sum() != meta["supervised_px"]
    ):
        raise ValueError("Different supervision canvas")
    return grid, mask


def qualified(mask):
    """Integral image on 16-pixel cells. Ignore incomplete windows."""
    h, w = np.asarray(mask.shape) // STEP
    blocks = (
        mask[: h * STEP, : w * STEP]
        .reshape(h, STEP, w, STEP)
        .sum((1, 3), dtype=np.int64)
    )
    ii = np.pad(blocks.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    d = SIZE // STEP
    area = ii[d:, d:] + ii[:-d, :-d] - ii[d:, :-d] - ii[:-d, d:]
    for ij in np.argwhere(area >= SIZE * SIZE // 2):
        yield (ij * STEP).tolist(), int(area[tuple(ij)])


def footprint(grid, offset):
    """Linear depth makes the two endpoint planes sufficient for each CT box."""
    coords = (np.mgrid[:SIZE, :SIZE] + np.asarray(offset)[:, None, None] + 0.5) / 20
    center = np.stack(
        [
            map_coordinates(g, coords, order=1, prefilter=False)
            for g in grid.transpose(2, 0, 1)
        ],
        axis=-1,
    )
    normal = np.cross(*np.gradient(center, axis=(0, 1)))
    length = np.linalg.norm(normal, axis=-1, keepdims=True)
    if np.any(length < 1e-5):
        raise ValueError("Collapsed surface")
    z = PLANES[[0, -1]] - 13.5
    return actual_chunks(
        center[None] + z[:, None, None, None] * (normal / length)[None]
    )


def native(segment, origin):
    return {(segment, *ij) for ij in boxes(origin, np.asarray(origin) + SIZE - 1, SIZE)}


def rebuild():
    """Enumerate before the optional implicit-blank veto in manifest, row, column order."""
    old = prior()
    previous = {(t["segment"], *t["tile"]) for t in MANIFEST["tiles"]}
    rows = []
    for s, segment in enumerate(SEGMENTS):
        grid, mask = cached(segment)
        for origin, count in qualified(mask):
            if native(segment, origin) & previous:
                continue
            try:
                mapped, offset = geometry(grid, origin)
            except ValueError:
                continue
            lo, hi = bounds(mapped)
            if not all(separate({"lo": lo, "hi": hi}, r) for r in MANIFEST["tiles"]):
                continue
            used = set()
            for q in mapped.values():
                used.update(footprint(q, offset))
                if old & used:
                    break
            else:
                rows.append(
                    [
                        s,
                        *origin,
                        count,
                        lo.tolist(),
                        hi.tolist(),
                        sorted(map(list, used)),
                    ]
                )
    return rows


def apply_blank_veto(rows, ledger):
    union = {tuple(c) for row in rows for c in row[-1]}
    possible = set(map(tuple, ledger["possible_blank_chunks_zyx"]))
    if (
        len(rows) != ledger["candidate_count"]
        or len(union) != ledger["union_chunk_count"]
        or not possible <= union
    ):
        raise ValueError("Possible-blank ledger does not cover the candidate set")
    return [row for row in rows if possible.isdisjoint(map(tuple, row[-1]))]


def constraints(rows):
    """At most one crop per CT coordinate, archived tile or conflicting pair."""
    groups = defaultdict(list)
    lo = np.array([row[4] for row in rows])
    hi = np.array([row[5] for row in rows])
    for j, (s, r, c, _, _, _, ct) in enumerate(rows):
        for xyz in ct:
            groups[tuple(xyz)].append(j)
        for key in native(SEGMENTS[s], (r, c)):
            groups[key].append(j)
    cliques = {tuple(g) for g in groups.values() if len(g) > 1}
    for j in range(len(rows)):
        clash = ~np.any((lo[:j] > hi[j] + 12) | (lo[j] > hi[:j] + 12), axis=1)
        cliques.update((int(i), j) for i in np.flatnonzero(clash))
    # Stable ordering and pruning replicate the original binary program.
    active = []
    memberships = defaultdict(set)
    pairs = []
    for g in sorted(cliques, key=lambda x: (-len(x), x)):
        members = set(g)
        if any(members <= active[k] for k in memberships[g[0]]):
            continue
        for j in g:
            memberships[j].add(len(active))
            pairs.append((len(active), j))
        active.append(members)
    idx = np.asarray(pairs, dtype=int).reshape(-1, 2).T
    return coo_matrix(
        (np.ones(len(pairs)), idx), shape=(len(active), len(rows))
    ).tocsc()


def solve(matrix, weights):
    n = len(weights)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads"
        )
        result = milp(
            -np.asarray(weights),
            integrality=np.ones(n),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(matrix, -np.inf, 1),
            options={"threads": 1, "mip_rel_gap": 0.0},
        )
    if not result.success:
        raise ValueError(result.message)
    return np.flatnonzero(result.x > 0.5).tolist()


def replay(rows, frozen):
    """Re-run the original objective and independently check maximum site count."""
    matrix = constraints(rows)
    # The small supervision preference is subject to solver tolerances.
    # Only cardinality is certified by the unweighted solve below.
    selected = solve(matrix, [1 + row[3] / 1e8 for row in rows])
    maximum = len(solve(matrix, np.ones(len(rows))))
    by_id = {tuple(r[:3]): i for i, r in enumerate(rows)}
    ids = []
    for site in frozen:
        key = (SEGMENTS.index(site["segment"]), *site["origin_rc"])
        j = by_id.get(key)
        if j is None or rows[j][3:] != [
            site[k] for k in ("n_supervised", "lo", "hi", "all_ct_chunks_zyx")
        ]:
            raise ValueError("Frozen tile differs from a candidate")
        ids.append(j)
    if (
        len(set(ids)) != len(ids)
        or len(ids) != maximum
        or np.any(matrix[:, ids].sum(axis=1) > 1)
    ):
        raise ValueError("Frozen allocation is infeasible or below maximum cardinality")
    return maximum, ids == selected


def check_public_exclusions(rows):
    old = prior()
    previous = {(r["segment"], *r["tile"]) for r in MANIFEST["tiles"]}
    last = (-1, -1, -1)
    for s, r, c, count, lo, hi, chunks in rows:
        used = set(map(tuple, chunks))
        if not (
            (s, r, c) > last
            and 0 <= s < len(SEGMENTS)
            and min(r, c) >= 0
            and not (r % STEP or c % STEP)
            and SIZE * SIZE // 2 <= count <= SIZE * SIZE
            and used
            and used <= xyz_chunks(lo, hi)
            and used.isdisjoint(old)
            and native(SEGMENTS[s], (r, c)).isdisjoint(previous)
            and all(separate({"lo": lo, "hi": hi}, site) for site in MANIFEST["tiles"])
        ):
            raise ValueError("Invalid, repeated or previously used candidate")
        last = (s, r, c)


def candidates(recompute=False):
    ledger = read(BLANKS)
    if ledger["segment_order"] != list(SEGMENTS):
        raise ValueError("Changed segment order")
    if sha(CANDIDATES) != ledger["candidate_sha256"]:
        raise ValueError("Changed candidate archive")
    with gzip.open(CANDIDATES, "rt", encoding="utf-8") as f:
        rows = json.load(f)
    check_public_exclusions(rows)
    if recompute and rows != rebuild():
        raise ValueError("Candidate enumeration mismatch")
    return apply_blank_veto(rows, ledger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Require local grids and supervision, and regenerate all candidates",
    )
    args = parser.parse_args()
    options = candidates(args.rebuild)
    test = read(OUT / "test.json")
    maximum, same = replay(options, test)
    print(
        len(options),
        "candidates,",
        maximum,
        "maximum sites,",
        sum(x["n_supervised"] for x in test),
        "frozen supervised pixels",
    )
    print(
        "Original objective reproduced the exact frozen IDs"
        if same
        else "Solver returned a different packing. Verified frozen feasibility and maximum count."
    )
