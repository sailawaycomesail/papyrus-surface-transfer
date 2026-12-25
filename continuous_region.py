"""Bounded reads from the released pooled surfaces at globally defined coordinates."""

from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from continuous_blend import SIDE, merge, pair, rectangle, region, windows
from earlier_predict import digest
from ink_patch import released
from ink_split import actual_chunks, read
from pooled_grid import CASES, DEPTH, lattice, patch, points, sample_xyz, volume

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results" / "continuous"
TILE = 64


def canvas(case):
    return tuple(read(ROOT.parent / CASES[case][0] / "grid.json")["canvas_rc"])


def schedules(case, origin, shape, shift=False):
    dims = canvas(case)
    plans = {}
    for phase in (0, 32) if shift else (0,):
        for name, stride in (("isolated", 128), ("blended", 64)):
            plans[name + ("_offset" if phase else "")] = windows(
                dims, origin, shape, stride, phase
            )
    return plans


def union(plans):
    return sorted({rc for visit in plans.values() for rc in visit})


def geometry(g, origin, shape):
    """Compute tangents using the same 64-pixel grid everywhere, including crop edges."""
    origin, shape = pair(origin), pair(shape, 1)
    limit = np.asarray(g.shape[:2]) * 5
    start = np.array(origin)
    end = start + shape
    if np.any(end > limit):
        raise ValueError("Requested geometry crosses the canvas boundary")
    center = np.zeros((*shape, 3), dtype=float)
    normal = np.zeros_like(center)
    support = np.zeros(shape, dtype=bool)
    for i in range(origin[0] // TILE * TILE, int(end[0]), TILE):
        for j in range(origin[1] // TILE * TILE, int(end[1]), TILE):
            top = np.array([i, j])
            lo = np.maximum(top - 1, 0)
            high = np.minimum(top + TILE + 1, limit)
            padded = tuple(high - lo)
            q, off = patch(g, lo, padded)
            c, n, ok = lattice(q, off, padded)
            a = np.maximum(top, start)
            dims = np.minimum(top + TILE, end) - a
            src = region(lo, a, dims)
            dst = region(start, a, dims)
            center[dst], normal[dst], support[dst] = c[src], n[src], ok[src]
    return center, normal, support


def sections(support):
    for r in range(0, len(support), TILE):
        for c in range(0, support.shape[1], TILE):
            sl = np.s_[r : r + TILE, c : c + TILE]
            if support[sl].any():
                yield sl


def footprint(center, normal, support, dimensions):
    chunks = set()
    for s in sections(support):
        xyz = points(center[s], normal[s], support[s], DEPTH[[0, -1]])
        if (xyz < 0).any() or (np.ceil(xyz) >= np.array(dimensions)[::-1]).any():
            raise ValueError("A supported ray leaves the CT volume")
        chunks.update(actual_chunks(xyz))
    return sorted(tuple(map(int, k)) for k in chunks)


def sample(case, top, extent, workers=2, allowed=None):
    if workers not in (1, 2, 3, 4):
        raise ValueError("Use between one and four CT readers")
    center, normal, ok = geometry(released(case), top, extent)
    if not ok.any():
        raise ValueError("No valid surface in this region")
    _, sample, ident = CASES[case]
    vol = volume(sample, ident)
    chunks = footprint(center, normal, ok, vol.shape)
    if allowed is not None and not set(chunks) <= set(map(tuple, allowed)):
        raise ValueError("The CT read would exceed the frozen area")

    # Read each required range once into the on-disk cache. Keep memory bounded.
    def prime(ijk):
        vol.chunk(ijk)

    if workers > 1:
        with ThreadPoolExecutor(workers) as pool:
            for _ in pool.map(prime, chunks):
                pass
    stack = np.zeros((21, *extent), dtype="u1")
    for s in sections(ok):
        xyz = points(center[s], normal[s], ok[s])
        stack[(slice(None), *s)] = sample_xyz(vol, xyz, ok[s])
    xyz = center.transpose(2, 0, 1).astype("<f4")
    xyz[:, ~ok] = np.nan
    return stack, ok, xyz, chunks


def prepare(
    case, origin, shape, folder, workers=2, *, shift=False, context=None, allowed=None
):
    origin, shape = pair(origin), pair(shape, 1)
    plans = schedules(case, origin, shape, shift)
    coords = union(plans)
    first, size = rectangle(coords)
    if context is None:
        top, extent = first, size
    else:
        top, extent = pair(context[:2]), pair(context[2:], 1)
        if np.any(np.array(top) > first) or np.any(
            np.add(top, extent) < np.add(first, size)
        ):
            raise ValueError("Requested windows do not fit in context")
    data, ok, xyz, chunks = sample(case, top, extent, workers, allowed)
    sl = region(top, origin, shape)
    if not ok[sl].any():
        raise ValueError("No supported surface points in the requested output")
    arrays = {
        "stack": data,
        "support": ok,
        "xyz": xyz,
        "origins": np.array(coords, "<i4"),
        "top": np.array(top, "<i4"),
    }
    folder.mkdir(parents=True, exist_ok=False)
    for key, a in arrays.items():
        with (folder / (key + ".npy")).open("xb") as f:
            np.save(f, a, allow_pickle=False)
    return {
        "arrays": {k: digest(a) for k, a in arrays.items()},
        "chunks_zyx": chunks,
        "context_rc": [*top, *extent],
        "valid_context": int(ok.sum()),
        "valid_output": int(ok[sl].sum()),
        "windows": len(coords),
    }


def run_cpu(folder, checkpoint, interpreter=None):
    subprocess.run(
        [
            str(interpreter or sys.executable),
            "-B",
            str(HERE / "continuous_cpu.py"),
            str(folder),
            str(checkpoint),
        ],
        check=True,
    )


def load(folder, name):
    return np.load(folder / (name + ".npy"), allow_pickle=False, mmap_mode="r")


def maps(case, origin, shape, folder, *, shift=False):
    plans = schedules(case, origin, shape, shift)
    indices = {rc: j for j, rc in enumerate(union(plans))}
    if not np.array_equal(list(indices), load(folder, "origins")):
        raise ValueError("Window roster or order changed")
    top = load(folder, "top")
    sl = region(top, origin, shape)
    mask = load(folder, "support")[sl]
    if tuple(mask.shape) != tuple(shape):
        raise ValueError("Missing CT support rows")
    with np.load(folder / "predictions.npz", allow_pickle=False) as f:
        p, weights = f["probabilities"], f["taper"]
    if len(p) != len(indices):
        raise ValueError("Incomplete CPU results")
    a = {
        "ct": load(folder, "stack")[(10, *sl)],
        "xyz": load(folder, "xyz")[(slice(None), *sl)],
        "geometry": mask,
    }
    flat = np.ones((SIDE, SIDE), "f4")
    for name, schedule in plans.items():
        values = p[[indices[rc] for rc in schedule]]
        current = merge(
            origin,
            mask,
            schedule,
            values,
            flat if name.startswith("isolated") else weights,
            isolated_phase=(32 if name.endswith("_offset") else 0)
            if name.startswith("isolated")
            else None,
        )
        a[name] = current["score"]
        if name == "blended":
            a.update({k: current[k] for k in ("spread", "uint8", "count")})
        if name.startswith("blended") and shift:
            a[name.replace("blended", "uniform")] = merge(
                origin, mask, schedule, values, flat
            )["score"]
    a["support"] = np.isfinite(a["blended"])
    return a
