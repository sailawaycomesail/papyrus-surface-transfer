# SPDX-License-Identifier: MIT
"""Replay the recorded same-control comparisons offline against the full parent grids."""

import argparse
from base64 import b64decode
from collections import Counter
import json
from pathlib import Path

import numpy as np

import field_project
from field_return import h, read_doc, require, store_doc
from gesture_replay import replay, summary, xyz_hash

HERE = Path(__file__).resolve().parent
DATA = HERE / "results/aim"
ROSTER = "5ce55a6269dc40b61bd87f3a1b9af39430d553162faf8c9f471752d58ca49d84"
TOLERANCE = 0.001


def cases():
    plan = DATA / "pairs.json"
    log = read_doc(DATA / "strokes.json")
    require(h(plan.read_bytes()) == ROSTER == log["roster_sha256"], "Unexpected roster")
    require(not log["development"], "Expected the full comparison")
    require(
        log["appimage_sha256"]
        == "6ffe32932322610ff9cb13ea1edb3236162b9ff5886bc417f256d2444dd0145d",
        "Unexpected build",
    )
    for name in (
        "field_return.py",
        "gesture_replay.py",
        "field_project.py",
        "aim_push.py",
    ):
        # Resolve these relative to the installed modules when building from a staged tree.
        p = HERE / name
        if name != "aim_push.py":
            p = Path(field_project.__file__).with_name(name)
        require(
            h(p.read_bytes()) == log["sources_sha256"][name], "Different code: " + name
        )
    rows = log["cases"]
    require(len(rows) == 40, "Incomplete comparison")
    for item, row in zip(read_doc(plan)["cases"], rows, strict=True):
        require(all(row[k] == v for k, v in item.items()), "Different request or order")
    return rows


def edited(row):
    data = b64decode(row["edited_xyz_le_f32"], validate=True)
    require(h(data) == row["edited_local_xyz_sha256"], "Different coordinate array")
    return np.frombuffer(data, dtype="<f4").reshape(9, 9, 3)


def unit(v):
    norm = np.linalg.norm(v)
    require(norm > 0 and np.isfinite(norm), "Missing direction")
    return v / norm


def check_aim(row):
    """Check sampled hover, direction, actual save and both return gates."""
    replay(row)
    info, parent, local, offset, _ = field_project.source(
        row["sample"], row["segment"], row["center"], 4
    )
    ref = local.astype(np.float64)
    i, j = row["target_local_rc"]
    r, c = info["patch"]["start_rc"]
    require(
        [r + i, c + j] == row["query"]
        and row["target_local_xyz"] == ref[i, j].tolist(),
        "Wrong address",
    )
    require(
        all(
            row[key] is True
            for key in (
                "originals_unchanged",
                "initial_store_and_export_match",
                "closed_store_and_export_match",
                "bound_writable_activated",
                "started",
                "stopped",
            )
        )
        and row["saved_revision"] == 2
        and row["requested_ms"] == row["wait_ms"] == 0,
        "Expected one confirmed save",
    )
    error = np.linalg.norm(np.subtract(row["hover_xyz"], ref[i, j]))
    require(
        error <= TOLERANCE and abs(error - row["hover_error_voxels"]) < 1e-12,
        "Pointer mismatch",
    )
    normal = unit(
        np.cross(ref[i, j + 1] - ref[i, j - 1], ref[i + 1, j] - ref[i - 1, j])
    )
    delta = edited(row).astype(np.float64) - ref
    distance = np.linalg.norm(delta, axis=2)
    rim = np.ones((9, 9), bool)
    rim[1:-1, 1:-1] = False
    require(
        abs(distance[rim].max() - row["max_rim_motion_voxels"]) < 1e-12,
        "Edge motion mismatch",
    )
    step = unit(delta[i, j])
    hover = np.array(row["hover_normal_xyz"])
    require(
        abs(np.linalg.norm(hover) - 1) <= 1e-4
        and np.allclose(normal, row["central_normal_xyz"], atol=1e-12, rtol=0),
        "Invalid normal",
    )
    for name, n in (("central", normal), ("hover", unit(hover))):
        require(
            abs(float(np.dot(n, step)) - row[f"cosine_to_{name}_normal"]) < 1e-12,
            "Direction mismatch",
        )
    peaks = np.argwhere(distance == distance.max()).tolist()
    unique = peaks == [[i, j]]
    single = bool(unique and abs(distance[i, j] - 0.20) <= TOLERANCE)
    require(
        row["peak_rc"] == peaks[0]
        and row["peak_count"] == len(peaks)
        and row["unique_target_peak"] == unique
        and row["single_step"] == single
        and row["aimed_success"] == (single and row["success"]),
        "Peak or classification mismatch",
    )
    before = parent[r : r + 9, c : c + 9]
    after = (edited(row).astype("f8") + offset).astype("f4")
    projected = after.astype("f8") - before
    require(
        row["projected_target_delta_xyz"] == projected[i, j].tolist(),
        "Parent rounding mismatch",
    )
    return {(r + y, c + x): (delta[y, x], projected[y, x]) for y, x in np.ndindex(9, 9)}


def comparison(a, b):
    require(
        a["method"] == "nearest"
        and b["method"] == "locator"
        and all(
            a[k] == b[k]
            for k in (
                "pair",
                "sample",
                "segment",
                "query",
                "target_xyz",
                "parent_xyz_sha256",
            )
        ),
        "Not a pair",
    )
    m, n = check_aim(a), check_aim(b)
    common = sorted(set(m) & set(n))
    q = tuple(a["query"])
    local, parent = (
        np.array([np.linalg.norm(m[p][i] - n[p][i]) for p in common]) for i in (0, 1)
    )
    idx = common.index(q)
    matched = bool(a["single_step"] and b["single_step"] and local[idx] <= TOLERANCE)
    return {
        "pair": a["pair"],
        "sample": a["sample"],
        "segment": a["segment"],
        "query": a["query"],
        "matched": matched,
        "target_difference_voxels": float(local[idx]),
        "rounded_target_difference_voxels": float(parent[idx]),
        "common": len(common),
        "same_after_rounding": int((parent == 0).sum()),
        "max_common_difference_voxels": float(local.max()),
        "max_common_rounded_difference_voxels": float(parent.max()),
        "nearest": a["success"],
        "locator": b["success"],
    }


def analysis(rows):
    pairs = []
    for pos in range(0, len(rows), 2):
        sequence = rows[pos : pos + 2]
        require(len(sequence) == 2, "Unpaired field")
        pairs.append(
            comparison(*sorted(sequence, key=lambda row: row["method"], reverse=True))
        )
    matched = [p for p in pairs if p["matched"]]
    return {
        "all": summary(rows),
        "admitted": len(pairs),
        "matched": len(matched),
        "matched_returns": {
            key: sum(p[key] for p in matched) for key in ("nearest", "locator")
        },
        "max_hover_error_voxels": max(r["hover_error_voxels"] for r in rows),
        "unique_peaks": sum(r["unique_target_peak"] for r in rows),
        "single_steps": sum(r["single_step"] for r in rows),
        "min_cosine_to_central_normal": min(
            r["cosine_to_central_normal"] for r in rows
        ),
        "max_target_difference_voxels": max(
            p["target_difference_voxels"] for p in pairs
        ),
        "max_rounded_target_difference_voxels": max(
            p["rounded_target_difference_voxels"] for p in pairs
        ),
        "max_common_difference_voxels": max(
            p["max_common_difference_voxels"] for p in pairs
        ),
        "common_controls": sum(p["common"] for p in pairs),
        "common_unchanged_between_placements": sum(
            p["same_after_rounding"] for p in pairs
        ),
        "by_scroll": {
            name: {
                key: sum(p[key] for p in pairs if p["sample"] == name)
                for key in ("nearest", "locator", "matched")
            }
            for name in sorted(Counter(p["sample"] for p in pairs))
        },
        "pairs": pairs,
    }


def export(row, spec, out):
    """Regenerate only the untrimmed geometry from the archived float32 data."""
    require(not out.exists() and not out.is_symlink(), "Use a new export path")
    require(
        spec["sample"] == row["sample"]
        and spec["segment"] == row["segment"]
        and spec["ct_sha256"] == row["ct_sha256"]
        and spec["center_rc"] == row["center"],
        "Wrong project",
    )
    points = edited(row)
    require(xyz_hash(points) == row["edited_local_xyz_sha256"], "Invalid coordinates")
    field_project.grid_files(out, points, row["scale_xy"], row["surface_uuid"])
    meta = read_doc(out / "meta.json")
    meta.update(
        name=spec["surface"],
        tags=["transfer"],
        coordinates={"volume_uuid": spec["volume"], "scale_factor": 1.0},
        tiff_dimensions=[9, 9],
    )
    store_doc(out / "meta.json", meta)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out",
        type=Path,
        help="New JSON path. Default compares against the published record.",
    )
    args = p.parse_args()
    values = analysis(cases())
    if args.out is not None:
        with args.out.open("x", encoding="utf-8") as f:
            print(json.dumps(values, indent=2, sort_keys=True, allow_nan=False), file=f)
    else:
        require(values == read_doc(DATA / "analysis.json"), "Comparison differs")
    print(
        json.dumps(
            {k: v for k, v in values.items() if k != "pairs"}, indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
