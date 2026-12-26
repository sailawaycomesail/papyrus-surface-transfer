# SPDX-License-Identifier: MIT
"""Replay recorded VC3D edits against the released parent grids. No CT or GUI needed."""

from __future__ import annotations

import argparse
import json
from base64 import b64decode
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from field_project import source
from field_return import apply, numeric_id, require
from selected_support import BUNDLES, read

HERE = Path(__file__).resolve().parent / "results/locator"
PAIRS = "1cfbfbb61b4a92e11dade3fdf6d9d2faf57f3c403595b5d49c4aedbaa6c73ab2"


def xyz_hash(a):
    return sha256(a.astype("<f4", copy=False).tobytes()).hexdigest()


def replay(row):
    """Reconstruct the unedited local frame, decode the observed XYZ, and check both gates."""
    sample, segment = row["sample"], row["segment"]
    info, parent, ref, origin, shape = source(sample, segment, row["center"], 4)
    require(
        origin.tolist() == row["origin_xyz"] and shape.tolist() == row["shape_zyx"],
        "Crop changed",
    )
    require(
        xyz_hash(parent) == row["parent_xyz_sha256"]
        and xyz_hash(ref) == row["initial_local_xyz_sha256"],
        "Grid changed",
    )
    edited = np.frombuffer(
        b64decode(row["edited_xyz_le_f32"], validate=True), dtype="<f4"
    ).reshape(9, 9, 3)
    require(
        xyz_hash(edited) == row["edited_local_xyz_sha256"]
        and np.isfinite(edited).all(),
        "Invalid edited XYZ",
    )
    r, c = info["patch"]["start_rc"]
    i, j = row["query"][0] - r, row["query"][1] - c
    require(
        0 < i < 8 and 0 < j < 8 and [i, j] == row["target_local_rc"],
        "Unexpected target",
    )
    require(parent[r + i, c + j].tolist() == row["target_xyz"], "Wrong target location")
    delta = edited.astype("f8") - ref
    distance = np.linalg.norm(delta, axis=2)
    moved = (delta != 0).any(-1)
    ring = np.pad((parent >= 0).all(-1), 1)[r : r + 11, c : c + 11]
    actual = {
        "changed": int(moved.sum()),
        "changed_rim": int(moved.sum() - moved[1:-1, 1:-1].sum()),
        "target_moved": bool(moved[i, j]),
        "target_delta_xyz": delta[i, j].tolist(),
        "missing_outer_controls": 121 - int(ring.sum()),
        "scale_xy": info["scale"],
    }
    # Add the displacements to the original parent independently of apply's
    # local-to-global conversion. Count controls lost to binary32 rounding.
    expected = parent.copy()
    patch = expected[r : r + 9, c : c + 9]
    patch[:] = patch.astype("f8") + delta
    retained = (patch != parent[r : r + 9, c : c + 9]).any(-1)
    actual["parent_precision_losses"] = int((moved & ~retained).sum())
    actual["projected_target_moved"] = bool(retained[i, j])
    require(
        all(row[k] == v for k, v in actual.items()), "Motion, support or scale mismatch"
    )
    require(
        np.allclose(
            [distance[i, j], distance.max()],
            [row["target_motion_voxels"], row["max_motion_voxels"]],
            rtol=0,
            atol=1e-12,
        ),
        "Motion distance mismatch",
    )
    # Only the hashes of the parent files enter the report. The recorded CT hash
    # supplies the original field name. No volume is opened or verified here.
    manifest = read(BUNDLES / (sample + ".json"))
    (entry,) = [g for g in manifest["grids"] if g["directory"] == info["directory"]]
    target = info["target"]
    name = f"{sample}-{target}-{segment}-r{r}-c{c}-4-{row['ct_sha256'][:12]}"
    spec = {
        "sample": sample,
        "segment": segment,
        "target": target,
        "parent_files": entry["sha256"],
        "grid_origin_rc": [r, c],
        "local_shape_rc": [9, 9],
        "shape_zyx": shape.tolist(),
        "origin_xyz": origin.tolist(),
        "scale": info["scale"],
        "volume": "field-" + name,
        "surface": "local-" + name,
    }
    require(numeric_id(spec) == row["surface_uuid"], "Wrong surface ID")
    meta = {
        "uuid": row["surface_uuid"],
        "name": spec["surface"],
        "scale": spec["scale"],
        "tiff_dimensions": [9, 9],
        "coordinates": {"volume_uuid": spec["volume"], "scale_factor": 1.0},
    }
    for mode in ("default", "include_rim"):
        try:
            lifted, report = apply(
                spec, parent, ref, edited, meta, include_rim=mode == "include_rim"
            )
        except ValueError as exc:
            outcome = {"accepted": False, "reason": str(exc)}
        else:
            require(
                lifted.tobytes() == expected.tobytes(), "Reconstructed parent differs"
            )
            serialized = (
                json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
            ).encode()
            outcome = {
                "accepted": True,
                "xyz_sha256": xyz_hash(lifted),
                "changed": report["changed"],
                "outside_changed": 0,
                "holes_preserved": np.array_equal(
                    (lifted < 0).any(-1), (parent < 0).any(-1)
                ),
                "report_sha256": sha256(serialized).hexdigest(),
                "components_rounded_to_zero": report["components_rounded_to_zero"],
                "max_rounding_error_voxels": report["max_rounding_error_voxels"],
            }
        require(outcome == row[mode], f"Different {mode} outcome")
    success = bool(moved[i, j] and retained[i, j] and row["include_rim"]["accepted"])
    require(success == row["success"], "Success flag changed")
    return success


def summary(rows):
    counts = {}
    for method in ("nearest", "locator"):
        group = [r for r in rows if r["method"] == method]
        counts[method] = {
            "fields": len(group),
            "target_moved": sum(r["target_moved"] for r in group),
            "rim_moved": sum(r["changed_rim"] > 0 for r in group),
            "default_accepted": sum(r["default"]["accepted"] for r in group),
            "include_rim_accepted": sum(r["include_rim"]["accepted"] for r in group),
            "primary_success": sum(r["success"] for r in group),
            "include_rim_refusals": dict(
                Counter(
                    r["include_rim"]["reason"]
                    for r in group
                    if not r["include_rim"]["accepted"]
                )
            ),
        }
    pairs = Counter()
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        require(
            a["pair"] == b["pair"]
            and a["target_xyz"] == b["target_xyz"]
            and a["parent_xyz_sha256"] == b["parent_xyz_sha256"],
            "Different pair targets",
        )
        if a["success"] == b["success"]:
            pairs["both" if a["success"] else "neither"] += 1
        else:
            pairs[(a if a["success"] else b)["method"] + "_only"] += 1
    counts["pairs"] = {
        k: pairs[k] for k in ("both", "nearest_only", "locator_only", "neither")
    }
    return counts


def verify():
    data = read(HERE / "gesture.json")
    raw = (HERE / "pairs.json").read_bytes()
    require(
        sha256(raw).hexdigest() == data["pairs_sha256"] == PAIRS, "Different roster"
    )
    rows = data["cases"]
    for planned, row in zip(json.loads(raw)["cases"], rows, strict=True):
        require(all(row[k] == v for k, v in planned.items()), "Case or order changed")
        try:
            replay(row)
        except ValueError as exc:
            raise ValueError(f"{planned['id']}: {exc}") from exc
    result = summary(rows)
    require(result == data["summary"], "Different aggregate")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        print(json.dumps(verify(), indent=2))
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))
