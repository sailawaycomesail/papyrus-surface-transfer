# SPDX-License-Identifier: MIT
"""Replay an omitted CT block, a repair and a saved edit with the same UUID.

Use the public PHerc1447-small.zip. No live project or additional data needed.
Vesuvius Challenge data and contributors, CC BY-NC 4.0. See DATA.md.
Prepared with OpenAI Codex.
"""

import argparse
import hashlib
import io
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import extend_markers as extension
import numpy as np
import prepare_markers as kit
import review_points as review
import tifffile
from review_view import review_page


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


HERE = Path(__file__).resolve().parent
EXAMPLE = HERE / "results/locator/PHerc1447-small.zip"
SUPPLEMENT = HERE / "results/markers/PHerc1447-y2769.u8"


def replay(archive, root, supplement=SUPPLEMENT):
    """Use fresh directories only. Keep each intermediate result available to callers."""
    source = kit.prepare(archive, root / "source")
    project = root / "source" / "project"
    clean = project / "ct.zarr"
    missing = root / "source" / "partial.zarr"
    raw = root / "source" / "inputs" / "local.tifxyz"
    edited = root / "edit.tifxyz"
    edited.mkdir()
    blob = archive.read_bytes()
    require(hashlib.sha256(blob).hexdigest() == kit.PIN, "Unexpected example archive")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for key in ("meta.json", "x.tif", "y.tif", "z.tif"):
            (edited / key).write_bytes(z.read("example-edit.tifxyz/" + key))
    before, after = [
        np.stack([tifffile.imread(folder / (axis + ".tif")) for axis in "xyz"], axis=-1)
        for folder in (raw, edited)
    ]
    delta = after - before
    require(
        np.count_nonzero(delta) == 1 and delta[2, 2, 2] == 0.5,
        "Expected one half-voxel Z edit",
    )

    def run(name, surface, store, partial=False):
        return review.generate(
            surface,
            store,
            root / name,
            offsets=(-34, 0, 34),
            subdivide=20,
            allow_missing=partial,
        )

    full = run("full", raw, clean)
    partial = run("partial", raw, missing, True)
    change = run("edit", edited, missing, True)
    # Restore the diagnostic copy only. Leave the full project unchanged.
    restored = root / "restored.zarr"
    shutil.copytree(missing, restored)
    shutil.copyfile(clean / kit.OMIT, restored / kit.OMIT)
    repaired = run("repaired", raw, restored)
    require(review.verify(raw, missing, root / "partial") == partial, "Changed review")
    for changed_grid, changed_store in [(edited, missing), (raw, restored)]:
        try:
            review.verify(changed_grid, changed_store, root / "partial")
        except ValueError as exc:
            require("Stale review" in str(exc), "Unexpected mismatch")
        else:
            raise ValueError("Stale review accepted")
    require(repaired == full, "Fresh and repaired summaries differ")

    def contents(name, item):
        return (root / name / item).read_bytes()

    for item in (
        "sites.json",
        "markers.json",
        "strip/status.tif",
        "strip/depth.tif",
        "strip/chunks.json",
    ):
        require(
            contents("full", item) == contents("repaired", item),
            f"Repair changed {item}",
        )
    require(partial["issued"] == 2 and full["issued"] == 1, "Unexpected marker counts")
    require(
        full["issues"][0]["type"] == "outside" and full["issues"][0]["pixels"] == 14,
        "Crop mismatch",
    )
    require(
        partial["issues"][1]["missing_zyx"] == [[1, 0, 2]]
        and partial["issues"][1]["pixels"] == 53,
        "Block mismatch",
    )
    for key in ("surface_uuid", "volume_uuid", "status_sha256", "chunks_sha256"):
        require(
            partial["context"][key] == change["context"][key],
            f"Unexpected change to {key}",
        )
    require(
        partial["context"]["input_xyz_sha256"] == source["points_sha256"]
        and partial["context"]["input_xyz_sha256"]
        != change["context"]["input_xyz_sha256"],
        "Grid identity mismatch",
    )
    for a, b in zip(partial["issues"], change["issues"], strict=True):
        require(a["collection_uuid"] != b["collection_uuid"], "Stale collection UUID")
        require(
            a["stored_xyz"] == b["stored_xyz"]
            and a["endpoint_xyz"] == b["endpoint_xyz"],
            "Marker changed",
        )
    base, other = (
        tifffile.imread(root / k / "strip" / "depth.tif") for k in ("partial", "edit")
    )
    valid = np.isfinite(base)
    require(np.array_equal(valid, np.isfinite(other)), "Validity mismatch")
    difference = np.where(valid, abs(base.astype(float) - other), 0)
    pos = np.unravel_index(difference.argmax(), difference.shape)
    frame = extension.extend(root / "source", supplement, root / "extended")
    expanded = run(
        "expanded", root / "extended" / "local.tifxyz", root / "extended" / "ct.zarr"
    )
    require(
        not expanded["issues"] and frame["unchanged_global_controls"] == 25,
        "Unexpected geometry or missing support",
    )

    def layers(name, file):
        return tifffile.imread(root / name / "strip" / (file + ".tif"))

    restored_values = layers("repaired", "depth")
    expanded_values = layers("expanded", "depth")
    intact = np.isfinite(restored_values)
    require(
        np.isfinite(expanded_values).all()
        and int(intact.sum()) == 19669
        and restored_values[intact].tobytes() == expanded_values[intact].tobytes()
        and base[valid].tobytes() == restored_values[valid].tobytes(),
        "Existing intensities changed",
    )
    status = layers("partial", "status")
    require(
        np.array_equal(status == 3, ~intact) and int((status == 4).sum()) == 53,
        "Unexpected affected sets",
    )
    extra = expanded_values[~intact]
    stages = [
        (layers(name, "depth")[2], layers(name, "status")[2])
        for name in ("repaired", "expanded")
    ]
    (root / "compare.html").write_text(
        review_page(partial, status, base, repairs=stages), encoding="utf-8"
    )
    return {
        "after_extension": int(np.isfinite(expanded_values).sum()),
        "restored_by_block": int((status == 4).sum()),
        "restored_by_extension": len(extra),
        "restored_range": [float(extra.min()), float(extra.max())],
        "prior_supported_float32_unchanged": int(intact.sum()),
        "unchanged_global_controls": frame["unchanged_global_controls"],
        "expanded_sha256": frame["ct_sha256"],
        "stale_geometry_and_restored_store_refused": True,
        "status_count": int(valid.size),
        "unsupported_before": int((~valid).sum()),
        "unsupported_after": full["issues"][0]["pixels"],
        "fresh_and_repaired_match": True,
        "center_control_delta_xyz": [0, 0, 0.5],
        "same_surface_uuid": True,
        "same_marker_locations": True,
        "same_support_and_chunk_log": True,
        "different_geometry_and_collection_ids": True,
        "supported": int(valid.sum()),
        "changed_float32": int((difference > 0).sum()),
        "absolute_change_ge_one": int((difference >= 1).sum()),
        "peak_absolute_change": float(difference[pos]),
        "peak_offset_row_col": [(-34, 0, 34)[pos[0]], int(pos[1]), int(pos[2])],
        "peak_values": [float(base[pos]), float(other[pos])],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=EXAMPLE)
    parser.add_argument("--supplement", type=Path, default=SUPPLEMENT)
    parser.add_argument("--output", type=Path, help="Keep results in a new directory")
    args = parser.parse_args()
    if args.output is None:
        with tempfile.TemporaryDirectory() as temp:
            result = replay(args.archive, Path(temp), args.supplement)
    else:
        args.output.mkdir()
        result = replay(args.archive, args.output, args.supplement)
        review.write(args.output / "results.json", result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
