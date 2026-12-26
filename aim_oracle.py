# SPDX-License-Identifier: MIT
"""Independent offline checks on the paired saved grids and shared brush motion.

This reads only the frozen addresses, exported XYZ and original parent geometry.
Desktop hover and save metadata are observations, not new app or CT checks.
"""

import argparse
import json
from base64 import b64decode
from collections import Counter
from hashlib import sha256
from itertools import combinations
from math import dist
from pathlib import Path

import numpy as np
from inspect_surface import get_grid

ROOT = Path(__file__).resolve().parent / "results/aim"
METHODS = ("nearest", "locator")


def check(p, reason):
    if not p:
        raise ValueError(reason)


def digest(a):
    return sha256(a.astype("<f4", copy=False).tobytes()).hexdigest()


def same(x, y):
    return np.allclose(x, y, rtol=0, atol=1e-12)


def unit(x):
    return x / np.linalg.norm(x)


def decision(before, after):
    """Corner tests from cyclic directed quad edges instead of tangent grids."""
    if np.any(before < 0):
        return "Incomplete outer neighbors"

    def normals(x):
        p = x.astype("f8")
        ring = np.stack([p[:-1, :-1], p[:-1, 1:], p[1:, 1:], p[1:, :-1]])
        sides = np.roll(ring, -1, axis=0) - ring
        return np.cross(sides, -np.roll(sides, 1, axis=0))

    a, b = normals(before), normals(after)
    if np.any(np.linalg.norm(b, axis=-1) <= 0.01) or np.any(
        np.sum(a * b, axis=-1) <= 0
    ):
        return "Collapsed or reversed face"
    if any(np.any(np.sum(u * v, axis=-1) <= 0) for u, v in combinations(b, 2)):
        return "Inconsistent corner normals"
    return None


def field(row, parent):
    name = row["id"]
    i, j = row["center"]
    r = i - 4
    c = j - 4
    ay, ax = row["query"]
    at = (ay - r, ax - c)
    check(0 < at[0] < 8 and 0 < at[1] < 8 and list(at) == row["target_local_rc"], name)
    original = parent[r : r + 9, c : c + 9].astype("f8")
    low = original.min((0, 1)).astype(int) - 24
    span = np.ceil(original.max((0, 1))).astype(int) + 25 - low
    shape = (span + 15) // 16 * 16
    shift = low - (shape - span) // 2
    prior = original - shift
    check(
        shift.tolist() == row["origin_xyz"]
        and shape[::-1].tolist() == row["shape_zyx"]
        and digest(parent) == row["parent_xyz_sha256"]
        and digest(prior) == row["initial_local_xyz_sha256"],
        name,
    )
    check(
        np.array_equal(prior, prior.astype("f4"))
        and prior[at].tolist() == row["target_local_xyz"]
        and original[at].tolist() == row["target_xyz"],
        name,
    )
    saved = np.frombuffer(
        b64decode(row["edited_xyz_le_f32"], validate=True), dtype="<f4"
    ).reshape(9, 9, 3)
    check(
        digest(saved) == row["edited_local_xyz_sha256"]
        and np.all((saved >= 0) & (saved < shape)),
        name,
    )
    hover = dist(prior[at], row["hover_xyz"])
    check(hover <= 0.001 and same(hover, row["hover_error_voxels"]), name)
    change = saved - prior
    rounded = (original + change).astype("f4")
    delta = rounded - original
    mag = np.linalg.norm(change, axis=-1)
    moved = mag > 0
    kept = np.any(delta != 0, axis=-1)
    rim = moved.copy()
    rim[1:-1, 1:-1] = False
    peaks = np.argwhere(mag == mag.max()).tolist()
    peak = peaks == [list(at)]
    step = bool(peak and abs(mag[at] - 0.20) <= 0.001)
    check(
        mag.max() <= 4
        and np.linalg.norm(delta, axis=-1).max() <= 4
        and moved[at]
        and rim.any(),
        name,
    )
    whole = parent.copy()
    whole[r : r + 9, c : c + 9] = rounded
    a = parent[r - 1 : r + 10, c - 1 : c + 10]
    b = whole[r - 1 : r + 10, c - 1 : c + 10]
    check(a.shape == (11, 11, 3), name)
    lost = int((moved != kept).sum())
    components_lost = int(np.count_nonzero((change != 0) & (delta == 0)))
    why = "An edit disappears at parent float32 precision" if lost else decision(a, b)
    gate = row["include_rim"]
    check(
        gate["accepted"] == (why is None)
        and gate.get("reason") == why
        and not row["default"]["accepted"],
        name,
    )
    if why is None:
        check(
            digest(whole) == gate["xyz_sha256"]
            and gate["changed"] == int(kept.sum())
            and gate["outside_changed"] == 0
            and gate["components_rounded_to_zero"] == components_lost
            and gate["holes_preserved"],
            name,
        )
    horizontal = parent[ay, ax + 1].astype("f8") - parent[ay, ax - 1]
    vertical = parent[ay + 1, ax].astype("f8") - parent[ay - 1, ax]
    normal = unit(np.cross(horizontal, vertical))
    cosine = float(normal @ unit(change[at]))
    metrics = {
        "target_delta_xyz": change[at],
        "projected_target_delta_xyz": delta[at],
        "target_motion_voxels": mag[at],
        "max_motion_voxels": mag.max(),
        "max_rim_motion_voxels": mag[rim].max(),
        "central_normal_xyz": normal,
        "cosine_to_central_normal": cosine,
    }
    check(all(same(v, row[k]) for k, v in metrics.items()), name)
    counts = {
        "changed": int(moved.sum()),
        "changed_rim": int(rim.sum()),
        "missing_outer_controls": int((a < 0).any(-1).sum()),
        "unique_target_peak": peak,
        "single_step": step,
        "parent_precision_losses": lost,
        "success": bool(why is None and kept[at]),
        "peak_count": len(peaks),
        "peak_rc": peaks[0],
    }
    check(all(v == row[k] for k, v in counts.items()), name)
    return {
        "top": (r, c),
        "local": change,
        "projected": delta,
        "success": counts["success"],
        "count": int(kept.sum()),
        "lost": lost,
        "components_lost": components_lost,
        "peak": peak,
        "step": step,
        "cosine": cosine,
        "hover": hover,
        "why": why,
        "points": {(r + u, c + v): rounded[u, v] for u, v in zip(*np.nonzero(kept))},
    }


def compare(item, methods):
    a, b = (methods[k] for k in METHODS)
    top = np.maximum(a["top"], b["top"])
    bottom = np.minimum(a["top"], b["top"]) + 9
    q = tuple(np.asarray(item["query"]) - top)

    def shared(field, key):
        y, x = top - field["top"]
        u, v = bottom - field["top"]
        return field[key][y:u, x:v]

    vectors = [
        np.linalg.norm(shared(a, key) - shared(b, key), axis=-1)
        for key in ("local", "projected")
    ]
    x, y = vectors
    return {
        "pair": item["pair"],
        "sample": item["sample"],
        "segment": item["segment"],
        "query": item["query"],
        "matched": bool(a["step"] and b["step"] and x[q] <= 0.001),
        "common": int(x.size),
        "target_difference_voxels": float(x[q]),
        "rounded_target_difference_voxels": float(y[q]),
        "same_after_rounding": int((y == 0).sum()),
        "max_common_difference_voxels": float(x.max()),
        "max_common_rounded_difference_voxels": float(y.max()),
        "nearest": a["success"],
        "locator": b["success"],
    }


def audit(plan, rows):
    pairs = []
    allfields = []
    groups = {}
    masks = {m: Counter() for m in METHODS}
    grouped = {m: Counter() for m in METHODS}
    overlap = Counter()
    previous = None
    check(len(plan) == len(rows) == 40, "Expected 40 fields")
    for case, row in zip(plan, rows, strict=True):
        check(all(row[k] == v for k, v in case.items()), "Roster mismatch")
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        check(
            all(a[k] == b[k] for k in ("sample", "segment", "query", "pair")),
            "Unexpected pair",
        )
        pair = a["pair"]
        _, parent, _, _ = get_grid(a["sample"], a["segment"], cells=8)
        fields = {r["method"]: field(r, parent) for r in (a, b)}
        allfields.extend(fields.values())
        p = compare(a, fields)
        pairs.append(p)
        # The comparison includes the full intersection, even stationary addresses.
        left, right = (fields[key]["points"] for key in METHODS)
        common_changed = left.keys() & right.keys()
        overlap["moved_in_both"] += len(common_changed)
        overlap["unequal_among_moved_in_both"] += sum(
            not np.array_equal(left[k], right[k]) for k in common_changed
        )
        overlap["projected_pairs"] += 1
        if pair % 2:
            previous = (a["sample"], a["segment"], fields)
        for method, current in fields.items():
            s = masks[method]
            s["full_returns"] += int(current["success"])
            s["motion_lost"] += current["lost"]
            if current["success"]:
                s["returned_vector_components_rounded_to_zero"] += current[
                    "components_lost"
                ]
            s["projected_movements"] += current["count"]
            s["returned_movements"] += current["count"] if current["success"] else 0
            if current["why"]:
                s[current["why"]] += 1
            if p["matched"]:
                s["matched_returns"] += int(current["success"])
            if pair % 2:
                continue
            check(previous[:2] == (a["sample"], a["segment"]), "Wrong composition grid")
            first = previous[2][method]
            if not (first["success"] and current["success"]):
                continue
            combined = first["points"] | current["points"]
            check(
                len(combined) == first["count"] + current["count"],
                "Overlapping assignments",
            )
            merged = parent.copy()
            for k, v in combined.items():
                merged[k] = v
            g = grouped[method]
            g["available"] += 1
            g["first"] += first["count"]
            g["second"] += current["count"]
            g["changed"] += len(combined)
            g["holes"] += int(np.count_nonzero((parent < 0).any(-1)))
            g["unchanged"] += int(np.prod(parent.shape[:2])) - len(combined)
            affected = {
                (y + y0, x + x0)
                for y, x in combined
                for y0 in (-1, 0)
                for x0 in (-1, 0)
            }
            g["affected_cells"] += len(affected)
            groups[f"join-{pair - 1:02d}-{pair:02d}-{method}"] = digest(merged)
    return {
        "methods": masks,
        "common_motion": overlap,
        "group_counts": grouped,
        "merged_xyz_sha256": groups,
        "pairs": pairs,
        "matched": sum(x["matched"] for x in pairs),
        "admitted": len(pairs),
        "unique_peaks": sum(d["peak"] for d in allfields),
        "single_steps": sum(d["step"] for d in allfields),
        "max_hover_error_voxels": max(d["hover"] for d in allfields),
        "min_cosine_to_central_normal": min(d["cosine"] for d in allfields),
        "common_controls": sum(x["common"] for x in pairs),
        "common_unchanged_between_placements": sum(
            x["same_after_rounding"] for x in pairs
        ),
        "max_rounded_shared_difference_voxels": max(
            p["max_common_rounded_difference_voxels"] for p in pairs
        ),
        "max_target_difference_voxels": max(
            x["target_difference_voxels"] for x in pairs
        ),
        "max_rounded_target_difference_voxels": max(
            x["rounded_target_difference_voxels"] for x in pairs
        ),
        "max_common_difference_voxels": max(
            x["max_common_difference_voxels"] for x in pairs
        ),
    }


def verify(evidence, analysis, groups):
    """Compare geometry and exact XYZ hashes with the release summaries."""
    for key, v in analysis.items():
        if key in evidence and key != "pairs":
            check(same(v, evidence[key]), "Mismatch: " + key)
    for test, saved in zip(evidence["pairs"], analysis["pairs"], strict=True):
        for key, v in test.items():
            check(
                same(v, saved[key]) if isinstance(v, float) else v == saved[key],
                f"Pair {test['pair']} {key}",
            )
    for scroll, summary in analysis["by_scroll"].items():
        cohort = [p for p in evidence["pairs"] if p["sample"] == scroll]
        check(
            {k: sum(p[k] for p in cohort) for k in (*METHODS, "matched")} == summary,
            "Scroll counts differ",
        )
    for method in METHODS:
        counts = evidence["methods"][method]
        check(
            analysis["matched_returns"][method] == counts["matched_returns"]
            and analysis["all"][method]["primary_success"] == counts["full_returns"]
            and analysis["all"][method]["default_accepted"] == 0
            and analysis["all"][method]["include_rim_accepted"]
            == counts["full_returns"],
            "Return counts disagree",
        )
        check(
            all(
                groups["totals"][method][k] == v
                for k, v in evidence["group_counts"][method].items()
            ),
            "Group counts disagree",
        )
    got = {
        k: v["xyz_sha256"] for k, v in groups["disjoint"].items() if v["status"] == "ok"
    }
    check(evidence["merged_xyz_sha256"] == got, "Merged geometry differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Optional new JSON receipt")
    args = parser.parse_args()
    plan = json.loads((ROOT / "pairs.json").read_bytes())
    data = json.loads((ROOT / "strokes.json").read_bytes())
    check(
        not data["development"]
        and sha256((ROOT / "pairs.json").read_bytes()).hexdigest()
        == data["roster_sha256"],
        "Different roster",
    )
    result = audit(plan["cases"], data["cases"])
    verify(
        result,
        json.loads((ROOT / "analysis.json").read_bytes()),
        json.loads((ROOT / "groups.json").read_bytes()),
    )
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), file=f)
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("pairs", "merged_xyz_sha256")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
