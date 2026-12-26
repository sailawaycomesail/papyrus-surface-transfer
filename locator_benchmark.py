# SPDX-License-Identifier: MIT
"""Repeat the paired placement and synthetic full-field return test, offline."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from field_locator import RESULTS, box, centers, choose, details, extent, fits
from field_project import check, read, write_doc
from field_return import apply, numeric_id
from inspect_surface import get_grid, summed, windows, REQUIRED
from locator_requests import save


def brush(info, xyz, limits, pick):
    k, i, j = pick
    r, c = i - k, j - k
    pts = xyz[r : i + k + 1, c : j + k + 1]
    low, size = box(pts.min((0, 1)), pts.max((0, 1)))
    if not fits(low, size, limits):
        return "CT limits"
    offset = low.astype("f4")
    local = pts - offset
    if not np.array_equal(local + offset, pts):
        return "Precision"
    title = info["sample"] + "-" + info["segment"]
    spec = {
        "sample": info["sample"],
        "segment": info["segment"],
        "volume": info["target"],
        "surface": title,
        "target": info["target"],
        "scale": info["scale"],
        "parent_files": {},
        "grid_origin_rc": [r, c],
        "local_shape_rc": list(local.shape[:2]),
        "origin_xyz": low.tolist(),
        "shape_zyx": size[::-1].tolist(),
    }
    meta = {
        "uuid": numeric_id(spec),
        "name": title,
        "coordinates": {"volume_uuid": info["target"], "scale_factor": 1.0},
        "scale": info["scale"],
        "tiff_dimensions": spec["local_shape_rc"][::-1],
    }
    edited = local.copy()
    edited[..., 2] += 0.5
    try:
        lifted, report = apply(spec, xyz, local, edited, meta, include_rim=True)
    except ValueError as exc:
        return str(exc)
    expected = xyz.copy()
    expected[r : i + k + 1, c : j + k + 1, 2] += 0.5
    check(
        np.array_equal(lifted, expected)
        and report["boundary_moved"]
        and report["changed"] == (2 * k + 1) ** 2,
        "Unexpected parent edit",
    )
    return "OK"


def compare(row):
    info, xyz, flags, codes = get_grid(row["sample"], row["segment"], cells=8)
    limits = extent(info)
    lattice = centers(xyz, flags, codes, limits)
    original = np.argwhere(windows(summed(codes), 8)) + 4
    grades = {}
    records = []
    for q in row["queries"]:
        nearest = None
        if len(original):
            d = original - q
            nearest = [4, *original[np.argmin(np.einsum("ij,ij->i", d, d))].tolist()]
        exact = nearest if nearest and nearest[1:] == q else None
        pick = choose(lattice, q)
        fixed = pick if pick and pick[0] == 4 else None
        record = {"q": q, "flags": int(flags[tuple(q)])}
        for name, choice in zip(NAMES, [exact, nearest, fixed, pick], strict=True):
            if choice:
                key = tuple(choice)
                if key not in grades:
                    grades[key] = brush(info, xyz, limits, choice)
                record[name] = [choice, grades[key]]
            else:
                record[name] = None
        records.append(record)
    return {"sample": row["sample"], "segment": row["segment"], "records": records}


NAMES = ["exact", "nearest", "fixed", "locator"]


def summary(records):
    methods = {}
    wins = {}
    overlap = []
    moved = []
    for name in NAMES:
        tally = Counter()
        refusals = Counter()
        accepted = set()
        for i, record in enumerate(records):
            if not record[name]:
                tally["no_square"] += 1
                continue
            choice, status = record[name]
            if status in ("CT limits", "Precision"):
                tally["invalid_box"] += 1
                continue
            data = details(record["q"], choice)
            shift = max(map(abs, data["shift_rc"]))
            inside = shift < choice[0]
            tally["placed"] += 1
            tally[f"side_{data['side']}"] += 1
            tally["shifted"] += int(shift > 0)
            tally["strict"] += int(inside)
            tally["on_edge"] += int(shift == choice[0])
            tally["outside"] += int(shift > choice[0])
            if status == "OK":
                tally["returned"] += 1
                if inside:
                    accepted.add(i)
                    if name == "locator":
                        retained = data["retained_of_81"]
                        overlap.append(retained)
                        if shift:
                            moved.append(retained)
            else:
                refusals[status] += 1
        wins[name] = accepted
        methods[name] = {
            **tally,
            "strict_and_returned": len(accepted),
            "return_refusals": dict(refusals),
        }
    paired = {}
    for name in NAMES[:-1]:
        a, b = wins[name], wins["locator"]
        paired[name] = {
            "both": len(a & b),
            "locator_only": len(b - a),
            "prior_only": len(a - b),
            "neither": len(records) - len(a | b),
        }
    return {
        "n": len(records),
        "methods": methods,
        "vs_locator": paired,
        "retained_of_81": dict(sorted(Counter(map(str, overlap)).items())),
        "shifted_retained_of_81": dict(sorted(Counter(map(str, moved)).items())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New results directory")
    args = parser.parse_args()
    args.output.mkdir()
    roster = read(RESULTS / "requests.json")
    rows = [compare(r) for r in roster["rows"]]
    all_records = [record for r in rows for record in r["records"]]
    by_scroll = {
        s: summary(
            [
                v
                for r in rows
                if r["sample"] == s
                for v in r["records"]
                if v["flags"] == REQUIRED
            ]
        )
        for s in sorted({r["sample"] for r in rows})
    }
    study = {
        "supported": summary([v for v in all_records if v["flags"] == REQUIRED]),
        "negative": summary([v for v in all_records if v["flags"] != REQUIRED]),
        "supported_by_scroll": by_scroll,
    }
    save(args.output / "outcomes.json", {"rows": rows})
    write_doc(args.output / "study.json", study)


if __name__ == "__main__":
    main()
