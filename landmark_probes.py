"""Audit the raw address lookup on the predefined fractional mesh coordinates."""

from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np

from landmark_map import read_winner
from landmark_query import Lookup, ROOT, coordinates


def describe(numbers):
    if not len(numbers):
        return {"n": 0}
    med, p95, high = np.percentile(numbers, [50, 95, 100])
    return {
        "n": len(numbers),
        "median": round(float(med), 8),
        "p95": round(float(p95), 8),
        "max": round(float(high), 8),
    }


def evaluate(rows):
    results = {
        "drawn": len(rows),
        "status": dict(sorted(Counter(r["status"] for r in rows).items())),
        "reference": sum(r["supported"] for r in rows),
    }
    for key in ["copied", "affine", "lookup"]:
        results[key] = describe([r[key] for r in rows if key in r])
    for key in ["copied", "affine"]:
        both = [(r["lookup"], r[key]) for r in rows if key in r and "lookup" in r]
        results["paired_" + key] = {
            "lookup": describe([x for x, y in both]),
            key: describe([y for x, y in both]),
            "wins": sum(x < y for x, y in both),
            "ties": sum(x == y for x, y in both),
        }
    return results


def audit(source):
    ref, boxes = read_winner(source)
    tables = Lookup()
    if boxes != tables.doc["boxes"]:
        raise ValueError("Location records changed")
    historical = tables.grids["source"]
    affine = tables.affine()
    rows = []
    for b in boxes:
        idx = b["id"]
        x0, y0, x1, y1 = b["raw_xyxy"]
        for i, j in np.ndindex(9, 9):
            x = x0 + (j + 0.5) * (x1 - x0) / 9
            y = y0 + (i + 0.5) * (y1 - y0) / 9
            raw = np.array([y, x]) / 20
            expected = [
                coordinates(ref, raw, far_diagonal=other) for other in (False, True)
            ]
            ans = tables.locate(idx, x, y)
            valid = all(point is not None for point in expected)
            row = {
                "box": idx,
                "ij": [i, j],
                "raw_xy": [round(x, 10), round(y, 10)],
                "supported": valid,
                "status": ans["status"],
            }
            if ans["status"] == "ok":
                row["rc"] = [round(v, 10) for v in ans["catalog_rc"]]
                row["cell"] = ans["cell"]
            if valid:
                row["reference_split"] = round(
                    float(np.linalg.norm(expected[0] - expected[1])), 8
                )
                test = {
                    "copied": coordinates(historical, raw),
                    "affine": coordinates(historical, np.r_[raw, 1.0] @ affine),
                    "lookup": ans.get("historical_xyz"),
                }
                for key, point in test.items():
                    if point is not None:
                        row[key] = round(
                            float(max(np.linalg.norm(t - point) for t in expected)), 8
                        )
            rows.append(row)
    return {
        "format": "raw-landmark-audit-1",
        "units": "8.64 um historical voxels",
        "summary": evaluate(rows),
        "by_box": [evaluate([r for r in rows if r["box"] == b["id"]]) for b in boxes],
        "addresses": rows,
    }


def main():
    from pathlib import Path

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", required=True, type=Path)
    flags = cli.add_mutually_exclusive_group(required=True)
    flags.add_argument("--verify", action="store_true")
    flags.add_argument("--output", type=Path)
    args = cli.parse_args()
    result = audit(args.source)
    if args.verify:
        if json.loads((ROOT / "probes.json").read_bytes()) != result:
            raise ValueError("Probe results changed")
    else:
        with args.output.open("x", encoding="utf8") as f:
            json.dump(result, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
            f.write("\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
