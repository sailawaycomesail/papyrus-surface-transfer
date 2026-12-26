# SPDX-License-Identifier: MIT
"""Exploratory stability checks on the 96 existing PHerc0343P spatial sites only."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import median

import numpy as np

import atlas_render as atlas
from fine_compare import (
    LOCK,
    RATIO,
    SAMPLE,
    bounds,
    load,
    mesh,
    points,
    replay,
    require,
)
from fine_reader import Reader
from fine_scores import PLANES, corr
from local_source import checked

PAGE = Path(__file__).resolve().parent / "results" / "fine_compare" / "sensitivity.json"
PIN = "50c46928de411f2bfdc6969db2cde1031cab461019dcd75950d93c15e4658fc6"
METHODS = ("profile", "affine", "axial")
SIGNALS = ("blurred", "raw", "box")
IDS = tuple(
    f"b{band:02d}-{group:02d}" for band in range(1, 9) for group in range(1, 13)
)


def _tent_integral(x):
    """Integral of max(0, 1−|t|) from −∞ to x."""
    x = np.clip(x, -1.0, 1.0)
    return np.where(x < 0, 0.5 * (1 + x) ** 2, 1 - 0.5 * (1 - x) ** 2)


def weights(fraction):
    """Integral weights on floor(x)−2 to floor(x)+3 for a one-pitch box."""
    f = np.asarray(fraction, dtype=float)
    require(
        np.isfinite(f).all() and np.all((0 <= f) & (f < 1)),
        "Expected fractions in [0,1)",
    )
    distances = f[..., None] - np.arange(-2, 4)
    h = RATIO / 2
    return (_tent_integral(distances + h) - _tent_integral(distances - h)) / RATIO


def average(block, zyx):
    """Average the continuous trilinear signal over cubes aligned with the fine scan axes."""
    require(
        block.ndim == 3 and zyx.shape[-1] == 3 and np.isfinite(zyx).all(),
        "Invalid block or points",
    )
    p = zyx.reshape(-1, 3)
    require(np.all(p >= 2) and np.all(p < np.asarray(block.shape) - 3), "Truncated box")
    anchor = np.floor(p).astype(int)
    w = weights(p - anchor)
    view = np.lib.stride_tricks.sliding_window_view(block, (6, 6, 6))
    patches = view[tuple((anchor - 2).T)]
    value = np.einsum(
        "ij,ik,il,ijkl->i", w[:, 0], w[:, 1], w[:, 2], patches, optimize=False
    )
    require(np.isfinite(value).all(), "Nonfinite box projection")
    return value.reshape(zyx.shape[:-1])


def compute_box(cache, spec):
    """First verify the full frozen replay, then reuse its arrays and same fine objects."""
    result, arrays = replay(cache, "spatial")
    require(
        result["fine_chunks"] == 523 and tuple(arrays["ids"]) == IDS,
        "Unexpected roster",
    )
    _, mask = atlas.geometry(SAMPLE)
    basis = atlas.triangles(mesh(spec), mask)
    index = {tuple(rc): i for i, rc in enumerate(np.argwhere(mask))}
    reader = Reader(cache, pins=spec["sources"])
    box = {}
    for j, key in enumerate(IDS):
        pos = points(basis, index[tuple(arrays["cell_rc"][j])], scale=RATIO)
        lo, hi = bounds(pos, 4)
        values = average(reader.read(lo, hi), pos - lo)
        box[key] = {
            m: [corr(a, b) for a, b in zip(arrays[m][j], values, strict=True)]
            for m in METHODS
        }
    require(len(reader.reads) == 524, "Expected 523 fine objects and one header")
    return box


def med(x):
    v = x[np.isfinite(x)]
    return float(np.median(v)) if v.size else None


def paired(d):
    return {
        "median": med(d),
        "wins": int(np.sum(d > 0)),
        "losses": int(np.sum(d < 0)),
        "ties": int(np.sum(d == 0)),
        "missing": int(np.sum(~np.isfinite(d))),
    }


def by_band(d):
    """Use all sites apart from the named whole bands. A band contains 12 cells."""
    require(d.shape == (96,), "Expected one delta per spatial site")
    which = np.repeat(np.arange(1, 9), 12)
    band = [med(d[which == i]) for i in range(1, 9)]
    out = {
        "band_medians": band,
        "median_of_band_medians": None if None in band else median(band),
    }
    for n in (1, 2):
        omitted = {
            ",".join(map(str, q)): med(d[~np.isin(which, q)])
            for q in combinations(range(1, 9), n)
        }
        keep = [v for v in omitted.values() if v is not None]
        out[f"omit_{n}"] = {
            "median_by_omitted_bands": omitted,
            "median_of_retained_medians": median(keep) if keep else None,
            "range": [min(keep), max(keep)] if keep else None,
        }
    return out


def stability(matrix):
    """Classify once per cell. Omit no unavailable, tied or reversing case."""
    require(
        matrix.ndim == 2 and len(matrix) == len(IDS) and matrix.shape[1] > 0,
        "Wrong cell set",
    )
    result = {
        k: []
        for k in (
            "always_profile",
            "always_affine",
            "both_signs",
            "ties_no_reversal",
            "incomplete",
        )
    }
    for key, row in zip(IDS, matrix, strict=True):
        if not np.isfinite(row).all():
            group = "incomplete"
        elif row.min() > 0:
            group = "always_profile"
        elif row.max() < 0:
            group = "always_affine"
        elif row.min() < 0 < row.max():
            group = "both_signs"
        else:
            group = "ties_no_reversal"
        result[group].append(key)
    large = [
        key
        for key, row in zip(IDS, matrix, strict=True)
        if np.isfinite(row).all() and row.min() < -0.01 and row.max() > 0.01
    ]
    return {
        "counts": {k: len(v) for k, v in result.items()},
        "ids": result,
        "both_beyond_0.01": {"n": len(large), "ids": large},
    }


def assemble(spec, box):
    """Read scores at fixed placements. Do not optimize a setting for each cell."""
    sites = spec["samples"]["spatial"]
    require(
        tuple(row["id"] for row in sites) == IDS and set(box) == set(IDS),
        "Unexpected IDs",
    )
    summaries = {}
    bands = {}
    changes = {}
    for ref in SIGNALS:
        rows = (
            [box[x] for x in IDS]
            if ref == "box"
            else [
                {m: [row["expected"][ref][m][k] for k in PLANES] for m in METHODS}
                for row in sites
            ]
        )
        require(all(set(r) == set(METHODS) for r in rows), "Unexpected arm")
        x = {m: np.array([r[m] for r in rows], dtype=float) for m in METHODS}
        for a in x.values():
            require(
                a.shape == (96, 5) and np.all(np.isnan(a) | (np.abs(a) <= 1 + 1e-12)),
                "Invalid correlation values",
            )
        summaries[ref] = {}
        for i, k in enumerate(PLANES):
            row = {"medians": {m: med(x[m][:, i]) for m in METHODS}}
            for a, b in combinations(METHODS, 2):
                row[a + "_minus_" + b] = paired(x[a][:, i] - x[b][:, i])
            summaries[ref][k] = row
        changes[ref] = x["profile"] - x["affine"]
        bands[ref] = by_band(changes[ref][:, 2])
    signs = {k + "_across_depth": stability(changes[k]) for k in SIGNALS}
    stack = np.concatenate(list(changes.values()), axis=1)
    signs["surface_across_references"] = stability(stack[:, [2, 7, 12]])
    signs["all_15"] = stability(stack)
    return {
        "sample": SAMPLE,
        "segment": spec["segment"],
        "cohort": "spatial",
        "sites": 96,
        "manifest_sha256": LOCK,
        "credit": spec["credit"],
        "frozen_primary": "blurred depth_0 profile_minus_affine median",
        "scope": "Exploratory stability audit. Same 96 cells across 15 conditions. Box averaging, two-band omissions and sign consistency are post hoc.",
        "box_arms_by_site": box,
        "depths": spec["depths"],
        "by_reference": summaries,
        "profile_minus_affine_at_zero": bands,
        "profile_minus_affine_signs": signs,
    }


def check_close(a, b):
    """Keep every count, decision and identifier exact across platforms."""
    if isinstance(a, dict):
        require(isinstance(b, dict) and a.keys() == b.keys(), "Different result keys")
        for k in a:
            check_close(a[k], b[k])
    elif isinstance(a, list):
        require(isinstance(b, list) and len(a) == len(b), "Different array length")
        for x, y in zip(a, b, strict=True):
            check_close(x, y)
    elif isinstance(a, float):
        require(isinstance(b, float) and abs(a - b) < 1e-9, "Score changed")
    else:
        require(type(a) is type(b) and a == b, "Count or identity changed")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--verify",
        action="store_true",
        help="Recompute statistics from saved values. Add --cache to remeasure CT.",
    )
    mode.add_argument(
        "--out",
        metavar="NEW.json",
        type=Path,
        help="Recompute from CT to a new JSON file. Requires --cache.",
    )
    cli.add_argument(
        "--cache", type=Path, help="Populated spatial CT cache. No network."
    )
    args = cli.parse_args()
    if args.out and (
        not args.cache
        or args.out.exists()
        or args.out.is_symlink()
        or not args.out.parent.is_dir()
    ):
        cli.error("--out needs a new path and --cache")
    try:
        spec = load()
        saved = json.loads(checked(PAGE, PIN)) if args.verify else None
        box = compute_box(args.cache, spec) if args.cache else saved["box_arms_by_site"]
        data = assemble(spec, box)
        if args.verify:
            check_close(saved, data)
        else:
            with args.out.open("x", encoding="utf-8") as f:
                json.dump(data, f, sort_keys=True, allow_nan=False, indent=2)
                f.write("\n")
        print(
            json.dumps(
                {
                    "verified": args.verify,
                    "ct_replayed": bool(args.cache),
                    "fixed_primary": data["by_reference"]["blurred"]["depth_0"][
                        "profile_minus_affine"
                    ],
                    "exploratory_signs": data["profile_minus_affine_signs"]["all_15"][
                        "counts"
                    ],
                },
                indent=2,
            )
        )
    except (OSError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
