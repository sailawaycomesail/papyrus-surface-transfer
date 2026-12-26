# SPDX-License-Identifier: MIT
"""Recheck the PHerc1667 spatial screen without reading ink classes or CT."""

from __future__ import annotations

import argparse
import json
from io import BytesIO
from pathlib import Path

import numpy as np

import clearance_witness
from clearance_geometry import (
    MODES,
    bounds,
    contains,
    diameter,
    full,
    lookup,
    lower_bound,
)
from clearance_sources import (
    CASES,
    PITCH,
    SURFACES,
    released,
    require,
    september,
    sources,
)


def cohort(case):
    """Return pinned origins [N,2], September V∩S [N,128,128] and strict flags [N]."""
    if case not in CASES:
        raise ValueError("Unknown PHerc1667 candidate")
    with np.load(BytesIO(released("masks.npz")), allow_pickle=False) as z:
        return tuple(z[case + "_" + k] for k in ("origins", "mask", "strict"))


def controls():
    """Sparse control coordinates and absolute XYZ in scan 20251217075048 voxels."""
    tables = {}
    with np.load(BytesIO(released("controls.npz")), allow_pickle=False) as z:
        for q in SURFACES:
            rc, xyz = z[q + "_rc"], z[q + "_xyz"]
            shape = np.asarray(sources()[q]["training"]["shape"]) // 5
            require(
                rc.shape == (len(rc), 2)
                and rc.dtype == "<i2"
                and xyz.shape == (len(rc), 3)
                and xyz.dtype == "<f4"
                and np.all((rc >= 0) & (rc < shape))
                and np.isfinite(xyz).all()
                and np.all((xyz > 0).all(1) | (xyz == -1).all(1)),
                "Invalid sparse XYZ",
            )
            require(
                (np.diff(rc[:, 0].astype("i8") * 32768 + rc[:, 1]) > 0).all(),
                "Duplicate/unsorted controls",
            )
            tables[q] = rc, xyz
    return tables


def census(q, roi):
    """Rebuild the complete eligible roster and check the August same-surface guard."""
    groups = september(q)
    a, b = groups["validation"], groups["supervision"]
    origins, mask, flags = roi
    ledger = sources()[q]["training"]
    occupied = {(r, c) for r, c, _ in ledger["potential"]}
    joint = {k: a[k] & b[k] for k in sorted(a.keys() & b.keys()) if (a[k] & b[k]).any()}
    require(
        origins.dtype == "<i4"
        and origins.tolist() == [list(k) for k in joint]
        and flags.shape == (len(joint),)
        and flags.dtype == bool
        and mask.dtype == bool
        and mask.shape == (len(joint), 128, 128),
        "Changed candidate cohort",
    )
    for i, (rc, m) in enumerate(joint.items()):
        require(
            m.shape == (128, 128) and np.array_equal(m, mask[i]),
            "Incomplete or changed September mask",
        )
        r, c = rc
        require(
            not any(
                (r + u, c + v) in occupied
                for u in (-128, 0, 128)
                for v in (-128, 0, 128)
            ),
            "August supervision possible inside 3×3 neighborhood",
        )
    return {
        "fields": len(origins),
        "validation": sum(int(x.sum()) for x in a.values()),
        "supervision": sum(int(x.sum()) for x in b.values()),
        "joint": int(mask.sum()),
        "complete": int(mask.all(axis=(1, 2)).sum()),
        "strict_fields": int(flags.sum()),
        "strict_centers": int(mask[flags].sum()),
    }


def _pair(row, train, source, pair, tables):
    a, b = pair["candidate_rc"], pair["other_rc"]
    va = lookup(tables[row], a).astype("d")
    vb = lookup(tables[source], b).astype("d")
    require(
        (va > 0).all()
        and (vb > 0).all()
        and va.tolist() == pair["candidate_xyz"]
        and vb.tolist() == pair["other_xyz"],
        "Changed endpoint or hole",
    )
    distance = float(np.linalg.norm(va - vb) * PITCH)
    lo, depth = lower_bound(distance, train[0], train[1])
    require(
        np.allclose(
            [distance, lo, depth],
            [pair["um"], pair["surface_lower"], pair["depth_lower"]],
            rtol=0,
            atol=1e-7,
        ),
        "Distance or bound mismatch",
    )


def strict(context):
    """Post hoc sensitivity screen, evaluated on the entire candidate context."""
    require(set(context["dist"]) == set(SURFACES), "Missing surface")
    return (
        context["missing"] == 0
        and min(v["depth_lower"] for v in context["dist"].values()) > 250
    )


def check_fields(rows, training, tables, roi):
    expected = [
        (q, p, int(m.sum()), bool(keep))
        for q, (origins, mask, flags) in roi.items()
        for p, m, keep in zip(origins.tolist(), mask, flags, strict=True)
    ]
    observed = [(f["case"], f["origin"], f["joint"], f["strict"]) for f in rows]
    require(observed == expected and len(rows) == 167, "Changed field list")
    boxes = {}
    for mode, halo in MODES.items():
        for q in SURFACES:
            ledger = sources()[q]["training"]
            boxes[mode, q] = [
                bounds((r, c), halo, ledger["shape"]) for r, c, _ in ledger["potential"]
            ]
            report = training[mode][q]
            require(
                report["empty_blocks"] == 0
                and report["n_blocks"] == len(boxes[mode, q]),
                "Incomplete training geometry",
            )
    for f in rows:
        case = f["case"]
        require(strict(f["context"]) == f["strict"], "Strict flag mismatch")
        for mode, h in MODES.items():
            report = f[mode]
            box = bounds(f["origin"], h, sources()[case]["training"]["shape"])
            size = tuple(s.stop - s.start for s in box)
            require(
                report["count"] + report["missing"] == int(np.prod(size))
                and report["count"] > 0
                and set(report["dist"]) == set(SURFACES),
                "Incomplete geometry footprint",
            )
            if mode == "tile":
                rc = np.indices(size).transpose(1, 2, 0) + [s.start for s in box]
                grid = lookup(tables[case], rc)
                valid = grid[..., 0] != -1
                require(
                    int(valid.sum()) == report["count"]
                    and abs(diameter(grid, valid) - report["diameter"]) < 1.0e-7,
                    "Changed tile geometry",
                )
            for q, d in report["dist"].items():
                require(
                    contains(d["candidate_rc"], box)
                    and any(contains(d["other_rc"], s) for s in boxes[mode, q]),
                    "Endpoint outside selection",
                )
                _pair(
                    case,
                    (report["diameter"], training[mode][q]["diameter"]),
                    q,
                    d,
                    tables,
                )
                if mode == "context":
                    require(
                        all(
                            d[key] <= f["tile"]["dist"][q][key] + 1.0e-7
                            for key in ("um", "surface_lower", "depth_lower")
                        ),
                        "Non-monotone context bound",
                    )


def summarize(rows, roi):
    result = {}
    for q in CASES:
        group = [f for f in rows if f["case"] == q]
        report = census(q, roi[q])
        for mode in MODES:
            section = {"holes": sum(f[mode]["missing"] > 0 for f in group)}
            for subset in ("all", "other"):
                stats = {}
                for metric in ("um", "surface_lower", "depth_lower"):
                    values = [
                        min(
                            p[metric]
                            for s, p in f[mode]["dist"].items()
                            if subset == "all" or s != q
                        )
                        for f in group
                    ]
                    stats[metric] = {
                        "minimum": min(values),
                        "median": float(np.median(values)),
                        "maximum": max(values),
                        "zero": values.count(0.0),
                        "le250": sum(v <= 250 for v in values),
                        "le1250": sum(v <= 1250 for v in values),
                    }
                section[subset] = stats
            report[mode] = section
        result[q] = report
    return {
        "cases": result,
        "training_blocks": sum(r["training"]["all"] for r in sources().values()),
        "potential_blocks": sum(
            len(r["training"]["potential"]) for r in sources().values()
        ),
        "pairs": len(rows) * len(MODES) * len(SURFACES),
    }


def run(cache=None, *, fetch=False, witness=False, exhaustive=False):
    require(
        not fetch or (witness or exhaustive),
        "Select --full or --witness before fetching",
    )
    require(
        not (exhaustive or witness) or cache is not None, "Explicit --cache required"
    )
    roi = {q: cohort(q) for q in CASES}
    tables = controls()
    rows = json.loads(released("fields.json"))
    training = json.loads(released("training.json"))
    examples = json.loads(released("witnesses.json"))
    result = summarize(rows, roi)
    check_fields(rows, training, tables, roi)
    chosen = clearance_witness.examples(tables, roi, rows, examples)
    if witness or exhaustive:
        clearance_witness.replay(cache, fetch, tables, roi, chosen, examples)
    if exhaustive:
        full(cache, fetch, rows, tables, training)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--full",
        action="store_true",
        help="also recheck all 18 grid rasters and 29 presence blocks",
    )
    group.add_argument(
        "--witness",
        action="store_true",
        help="also recompute proximity counts from 29 August presence blocks",
    )
    p.add_argument(
        "--cache", type=Path, help="local directory for optional source reads"
    )
    p.add_argument(
        "--fetch",
        action="store_true",
        help="download missing optional sources from pinned official URLs",
    )
    action = p.add_mutually_exclusive_group()
    action.add_argument(
        "--verify", action="store_true", help="verify the published summary (default)"
    )
    action.add_argument(
        "--out", type=Path, help="write a new summary file instead of comparing it"
    )
    args = p.parse_args()
    if (args.witness or args.full) and args.cache is None:
        p.error("provide --cache for --witness or --full")
    if args.fetch and not (args.witness or args.full):
        p.error("--fetch requires --witness or --full")
    if args.out and args.out.exists():
        p.error("--out must be a new file")
    data = run(args.cache, fetch=args.fetch, witness=args.witness, exhaustive=args.full)
    if args.out:
        with args.out.open("x", encoding="utf-8") as stream:
            print(
                json.dumps(data, indent=2, sort_keys=True, allow_nan=False), file=stream
            )
    else:
        require(data == json.loads(released("summary.json")), "Changed summary")
    for q, row in data["cases"].items():
        print(
            q,
            row["fields"],
            "fields,",
            row["joint"],
            "eligible centers,",
            row["strict_fields"],
            "strict fields",
        )
    print(data["pairs"], "control pairs and four witness geometries matched.")
    if not (args.full or args.witness):
        print(
            "Historical supervision values and full nearest searches were not rechecked."
        )


if __name__ == "__main__":
    main()
