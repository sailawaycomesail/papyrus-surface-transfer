"""Seven registered March CT crops. Recompute archived measurements or replay raw reads."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from ink import digest
from pitch_plan import read, require
from pitch_study import corr
from ray_fields import compare, summarize
from ray_fine import METHODS, SIDE, geometry, render
from ray_plan import ROOT, write

DEPTH = np.arange(-10, 11, dtype=float)


def restore(reference):
    """Bilinear magnification of the original layers with edge replication."""
    if reference.shape == (21, 256, 256):
        return reference
    require(reference.shape == (21, 64, 64), "Unexpected layer dimensions")
    c = (np.arange(256) + 0.5) / 4 - 0.5
    idx = np.array(np.meshgrid(c, c, indexing="ij"))
    return np.stack(
        [
            map_coordinates(plane, idx, mode="nearest", order=1, prefilter=False)
            for plane in reference
        ]
    )


def measurements(a, b, mask):
    """Compare all depths on common supported rays. Exclude a two-pixel border."""
    require(a.shape == b.shape == (21, 256, 256), "Unexpected CT shape")
    mask = mask.copy()
    mask[:2] = mask[-2:] = False
    mask[:, :2] = mask[:, -2:] = False
    n = int(mask.sum())
    if not n:
        return {"pixels": 0}
    adjacent = mask[:, 1:] & mask[:, :-1]
    x, y = [v[:, mask].astype(float) for v in (a, b)]
    u, v = [np.diff(z.astype(float), axis=2)[:, adjacent] for z in (a, b)]
    return {
        "pixels": n,
        "mae": round(float(np.mean(np.abs(x - y))), 9),
        "r": corr(x, y),
        "adjacent": int(adjacent.sum()),
        "difference_r": corr(u, v) if u.size else None,
        "difference_rms": [round(float(np.sqrt(np.mean(z**2))), 9) for z in (u, v)]
        if u.size
        else None,
    }


def check_chunks(receipt, box):
    lo, hi = np.array(box)
    for code in receipt:
        idx = np.array(list(map(int, code.split(","))))
        require((idx >= lo).all() and (idx <= hi).all(), "Unplanned fine CT footprint")


def field(key, row, replay, fetch, workers):
    from ray_anchor import run

    original, direct, anchor = run(key, row, fetch=fetch, workers=workers)
    arrays = {"original": original, "direct": direct}
    sources = {"anchor": anchor}
    check_chunks(anchor["chunks"], row["chunks_zyx"])
    for method in METHODS:
        meta, stack, p, n, flags, valid = render(
            key,
            row["origin_rc"],
            method=method,
            radius=10,
            workers=workers,
            fetch=fetch,
        )
        check_chunks(meta["chunk_sha256_zyx"], row["chunks_zyx"])
        sources[method] = meta
        arrays[method] = stack
        arrays[method + "_valid"] = valid
        arrays[method + "_quads"] = flags
        if method == "guard":
            arrays["xyz"] = p.transpose(2, 0, 1).astype("<f4")
            arrays["normal"] = n.transpose(2, 0, 1).astype("<f4")
    with (replay / (key + ".npz")).open("xb") as f:
        np.savez_compressed(f, **arrays)
    return arrays, sources


def assess(key, row, arrays, sources):
    original = arrays["original"]
    direct = arrays["direct"]
    enlarged = restore(original)
    masks = [arrays[m + "_valid"] for m in METHODS]
    shared = np.logical_and.reduce(masks)
    require(direct.shape == original.shape, "Reference mismatch")
    effects = {}
    for method in METHODS:
        mask = arrays[method + "_valid"]
        m = sources[method]
        require(
            mask.dtype == bool
            and arrays[method].dtype == np.uint8
            and not arrays[method][:, ~mask].any(),
            "Bad CT or mask",
        )
        require(
            digest(arrays[method]) == m["stack_sha256"]
            and digest(mask) == m["geometry_sha256"]["valid"]
            and digest(arrays[method + "_quads"]) == m["geometry_sha256"]["quad_ok"],
            "Changed samples",
        )
        effects[method] = {
            "vs_supplied": measurements(enlarged, arrays[method], shared),
            "vs_native": measurements(arrays["native"], arrays[method], shared),
            "valid": int(mask.sum()),
        }
    return {
        "origin_rc": row["origin_rc"],
        "arrays": {k: digest(v) for k, v in arrays.items()},
        "direct_vs_original": {
            "r": corr(direct, original),
            "mae": round(float(np.abs(direct.astype(float) - original).mean()), 9),
        },
        "texture": effects,
        "sources": sources,
    }


def report(replay=None, fetch=False, workers=2):
    plan = read(ROOT / "plan.json")["fine"]
    records = {}
    existing = {} if replay else read(ROOT / "fine.json")["fields"]
    for key, row in plan.items():
        print(key, row["origin_rc"], flush=True)
        if replay:
            data, sources = field(key, row, replay, fetch, workers)
        else:
            sources = existing[key]["sources"]
            with np.load(ROOT / (key + ".npz"), allow_pickle=False) as z:
                data = dict(z)
        rec = assess(key, row, data, sources)
        if replay:
            methods = {}
            for method in METHODS:
                _, p, n, ok, valid = geometry(key, row["origin_rc"], method=method)
                methods[method] = (p, n, ok, valid)
            rec["geometry"] = compare(methods, DEPTH)
        else:
            rec["geometry"] = existing[key]["geometry"]
        records[key] = rec
    return {
        "fields": records,
        "overall": summarize([v["geometry"] for v in records.values()], SIDE, METHODS),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay", type=Path, help="Reconstruct CT and geometry into a new directory"
    )
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    parser.add_argument(
        "--fetch", action="store_true", help="Allow missing scan data to be downloaded"
    )
    parser.add_argument(
        "--compare", action="store_true", help="Compare raw replay to this release"
    )
    a = parser.parse_args()
    if (a.fetch or a.compare) and not a.replay:
        parser.error("Use --replay for --fetch or --compare")
    if a.replay:
        a.replay.mkdir(parents=True, exist_ok=False)
    result = report(a.replay, a.fetch, a.workers)
    if a.replay:
        write(a.replay / "fine.json", result)
    if not a.replay or a.compare:
        require(read(ROOT / "fine.json") == result, "Fine CT measurements differ")
    print("Verified", len(result["fields"]), "fields")
