# SPDX-License-Identifier: MIT
"""Return an edit from a supported December field to copies of both parent grids."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import field_return as field
from field_return import require
from local_source import digest, grid, scan
from shift_measure import transfer
from shift_profile import PARAMETERS, fit, training

# Exact unedited field manifests. These also authenticate local and parent TIFXYZ.
FIELDS = {
    "a891292139622d7431dda6c43bb893fcfa3763b60e7cd65e486b1ebfb4876225": (
        "PHerc0343",
        "axial",
    ),
    "bbe48b5aca92d1f7cb8896cc33e0e6b7bc0968f8fc2265252c6dae74ffd390e1": (
        "PHerc0343",
        "profile",
    ),
    "d182c6a7f3b1749ba61efb77bd5b654a8a1bb1acdc10b70fee60e7fca35716a2": (
        "PHerc0343P",
        "axial",
    ),
    "a7884f3a13fcbb3041e196efda0c4361c777e946db1aeed700b2e8a34d0cbddd": (
        "PHerc0343P",
        "profile",
    ),
}
LIMIT = 4.0
TOLERANCE = 0.002


@lru_cache(maxsize=4)
def slope_bound(sample, method):
    """Conservative Lipschitz bound on F - identity. See SHIFT_RETURN.md."""
    if sample not in PARAMETERS or method not in ("axial", "profile"):
        raise ValueError("Unsupported placement")
    if method == "axial":
        return 0.0
    length, _, weight = PARAMETERS[sample]
    matrix, w = fit(*training(sample), PARAMETERS[sample])
    affine = np.linalg.norm(matrix[:3] - np.eye(3), ord=2)
    residual = (
        np.exp(-0.5) * max(1.0, weight**0.5) * np.linalg.norm(w, axis=1).sum() / length
    )
    return float(affine + residual)


def reverse_motion(sample, method, x, delta):
    """Solve F(x + d) − F(x) = delta without injecting grid storage roundoff."""
    bound = slope_bound(sample, method)
    require(0 <= bound < 1, "Unverified inverse")
    x = np.asarray(x, dtype="f8")
    delta = np.asarray(delta, dtype="f8")
    require(
        x.ndim == 2
        and x.shape == delta.shape
        and x.shape[1] == 3
        and np.isfinite(delta).all(),
        "Invalid edit",
    )
    require(np.all(np.linalg.norm(delta, axis=1) <= LIMIT), "Excessive edit")
    base = transfer(sample, method, x)
    position = x + delta
    for _ in range(64):
        error = transfer(sample, method, position) - base - delta
        if np.all(np.linalg.norm(error, axis=1) <= (1 - bound) * 1e-7):
            return position
        position -= error
    raise ValueError("Inverse did not converge")


def motion_norm(a):
    return float(np.linalg.norm(a, axis=-1).max(initial=0))


def place(spec, parent, edited):
    sample = spec["sample"]
    method = spec["method"]
    original = grid(sample, spec["segment"])
    result = original.copy()
    require(original.shape == edited.shape == parent.shape, "Grid identity mismatch")
    r, c = spec["grid_origin_rc"]
    region = np.s_[r - 1 : r + 8, c - 1 : c + 8]
    require(
        spec["local_shape_rc"] == [7, 7]
        and original[region].shape == (9, 9, 3)
        and (original[region] >= 0).all()
        and (parent[region] >= 0).all(),
        "Need the complete exterior ring",
    )
    center = original[region].reshape(-1, 3)
    expected = transfer(sample, method, center).astype("<f4")
    require(
        np.array_equal(expected, parent[region].reshape(-1, 3)), "Wrong matched grid"
    )
    changed = (parent != edited).any(axis=-1)
    require(
        changed.sum() == changed[r : r + 7, c : c + 7].sum(),
        "Edit outside the selected field",
    )
    x = original[changed].astype(float)
    delta = edited[changed].astype(float) - parent[changed].astype(float)
    z = reverse_motion(sample, method, x, delta)
    result[changed] = z
    new = result[changed].astype(float)
    require(
        np.array_equal(changed, (result != original).any(axis=-1)),
        "Motion lost at historical storage precision",
    )
    require(
        motion_norm(new - x) <= LIMIT and motion_norm(z - x) <= LIMIT,
        "Excessive inverse motion",
    )
    require(
        (new >= 0).all() and (new < scan(sample, "old")["header"]["shape"][::-1]).all(),
        "Outside historical scan",
    )
    field.check_faces(original[region], result[region])
    # Whole-control round trip to the actual rounded December edit.
    mapped = transfer(sample, method, new)
    residual = motion_norm(mapped - edited[changed].astype(float))
    require(residual <= TOLERANCE, "Inconsistent round trip")
    report = {
        "format": "historical-motion-1",
        "sample": sample,
        "segment": spec["segment"],
        "method": method,
        "target": scan(sample, "old")["id"],
        "december": spec["target"],
        "parent_sha256": digest(original.astype("<f4", copy=False).tobytes()),
        "xyz_sha256": digest(result.astype("<f4", copy=False).tobytes()),
        "changed": int(changed.sum()),
        "unchanged_including_holes": int(changed.size - changed.sum()),
        "checked_cells": 64,
        "motion_slope_bound": slope_bound(sample, method),
        "max_motion_voxels": motion_norm(new - x),
        "max_forward_error_voxels": residual,
        "edits": [
            {
                "parent_rc": index,
                "before_xyz": before.tolist(),
                "after_xyz": after.tolist(),
            }
            for index, before, after in zip(
                np.argwhere(changed).tolist(), x, new, strict=True
            )
        ],
        "credit": "Vesuvius Challenge and contributors, CC BY-NC 4.0. Experimental reverse transfer by OpenAI Codex agents.",
    }
    return result, report


def handle(root, edit, *, include_rim=False, output=None):
    """Use just the four frozen fields. Keep outputs separate from all inputs."""
    root, edit = Path(root), Path(edit)
    manifest = digest(field.blob(root / "field.json"))
    require(manifest in FIELDS, "Use a supported, original 7 × 7 field")
    spec, parent, pm, ref = field.load_field(root)
    require((spec["sample"], spec["method"]) == FIELDS[manifest], "Mismatched field")
    field.volume(root, spec)
    if edit.is_dir():
        data, meta = field.read_grid(edit, [7, 7])
    else:
        data, meta = field.read_store(edit, spec)
    destination, forward = field.apply(
        spec, parent, ref, data, meta, include_rim=include_rim
    )
    original, reverse = place(spec, parent, destination)
    require(reverse["changed"] == forward["changed"], "Mismatched edit count")
    if output is not None:
        output = Path(output)
        require(
            not output.exists() and not output.is_symlink(), "Choose a fresh output"
        )
        require(
            not any(output.resolve().is_relative_to(f.resolve()) for f in (root, edit)),
            "Keep inputs separate",
        )
        with TemporaryDirectory(dir=output.parent) as tmp:
            path = Path(tmp) / "both"
            path.mkdir()
            field.write_result(path / "december", destination, pm, forward)
            old = {
                "uuid": spec["segment"] + "-on-" + str(reverse["target"]),
                "scale": spec["scale"],
            }
            field.write_result(path / "historical", original, old, reverse)
            for tag, report, xyz in (
                ("december", forward, destination),
                ("historical", reverse, original),
            ):
                folder = next((path / tag).glob("*.tifxyz"))
                meta = field.read_doc(folder / "meta.json")
                # Stock VC3D parses the object UUID separately from its surface
                # name. Keep the existing directory and human-readable label.
                label = meta["uuid"]
                meta.update(
                    uuid=field.numeric_id(
                        {"volume": str(report["target"]), "surface": label}
                    ),
                    name=label,
                    tiff_dimensions=list(xyz.shape[1::-1]),
                    coordinates={
                        "volume_uuid": str(report["target"]),
                        "scale_factor": 1.0,
                    },
                )
                (folder / "meta.json").write_text(
                    json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
                check, header = field.read_grid(folder, list(xyz.shape[:2]))
                require(
                    header == meta and np.array_equal(check, xyz), "Wrong output frame"
                )
            path.rename(output)
    return {k: v for k, v in reverse.items() if k != "edits"} | {
        "december_xyz_sha256": forward["xyz_sha256"]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field", type=Path)
    parser.add_argument(
        "edit", type=Path, help="untrimmed TIFXYZ export or closed surfaces.vcobj"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="write two new copies after checking both, omit for a preview",
    )
    parser.add_argument(
        "--include-rim",
        action="store_true",
        help="allow boundary movement after checking surrounding cells",
    )
    args = parser.parse_args()
    result = handle(
        args.field, args.edit, include_rim=args.include_rim, output=args.output
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
