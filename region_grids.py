# SPDX-License-Identifier: MIT
"""Rebuild six local placements per historical mesh, without reading CT."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import local_source as source
import local_v2
import numpy as np
import shift_profile
import tifffile
from bundles import shape_checks
from field_return import require
from mesh import remap
from scipy.spatial import ConvexHull

SUPPORT = {
    "0": "original hole",
    "1": "outside fit hull",
    "2": "inside fit hull, no known historical fill",
    "5": "outside fit hull, unlisted historical fragment object",
    "6": "inside fit hull, unlisted historical fragment object",
}
BITS = {
    "1": "clipped vertex retained",
    "2": "status 2 removed for having no complete status-2 quad",
    "4": "full boundary vertex",
    "8": "clipped boundary vertex",
    "16": "upper-left vertex of complete full quad",
    "32": "upper-left vertex of complete clipped quad",
    "64": "center of complete full 9x9 controls",
    "128": "center of complete clipped 9x9 controls",
}
LEGEND = {
    "support.tif": SUPPORT,
    "clipped.tif": {"0": "absent", "1": "retained"},
    "topology.tif": {
        "bits": BITS,
        "boundary": "retained vertex touching fewer than four complete quads",
    },
    "address": "zero-based [row, column] on the original control lattice",
    "frame": "level zero XYZ in destination voxels, holes (-1,-1,-1)",
    "scope": "A historical object listing screen applies only to PHerc0343P. Neither hull membership nor object presence verifies signal or sheet identity.",
}
METHODS = ("axial", "affine", "profile")
VERSIONS = ("full", "clipped")
CREDIT = "Vesuvius Challenge and contributors, CC BY-NC 4.0. Local transfers, masks and checks by OpenAI Codex agents."


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def pin(file):
    return source.digest(file.read_bytes())


def tiff(path, a):
    # Uncompressed so output and point queries require no external TIFF codec.
    tifffile.imwrite(
        path, a, metadata=None, software=False, photometric="minisblack", byteorder="<"
    )
    reread = tifffile.imread(path, maxworkers=1)
    require(
        reread.shape == a.shape
        and reread.dtype == a.dtype
        and reread.tobytes() == a.tobytes(),
        "TIFF readback failed",
    )


def quads(mask):
    """One Boolean per possible top-left address, excluding the last row/column."""
    return mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, :-1] & mask[1:, 1:]


def incidents(mask):
    result = np.zeros(mask.shape, np.uint8)
    complete = quads(mask)
    for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
        result[i : i + complete.shape[0], j : j + complete.shape[1]] += complete
    return result


def centers(mask):
    result = np.zeros(mask.shape, bool)
    if min(mask.shape) >= 9:
        windows = np.lib.stride_tricks.sliding_window_view(mask, (9, 9))
        result[4:-4, 4:-4] = windows.all(axis=(-2, -1))
    return result


def nearest(mask):
    """Closest eligible address to the array center, row then column for ties."""
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return None
    r, c = mask.shape
    i = np.argmin((2 * rows + 1 - r) ** 2 + (2 * cols + 1 - c) ** 2)
    return [int(rows[i]), int(cols[i])]


def topology(flags):
    """Retain exactly the union of complete eligible quads. Never fill a hole."""
    require(
        flags.ndim == 2
        and flags.dtype == np.uint8
        and min(flags.shape) >= 2
        and np.isin(flags, [0, 1, 2, 5, 6]).all(),
        "Invalid support grid",
    )
    full = flags != 0
    eligible = flags == 2
    clipped = incidents(eligible) > 0
    require(
        np.array_equal(quads(clipped), quads(eligible)), "Clipping lost a complete quad"
    )
    bits = clipped.astype(np.uint8)
    bits[eligible & ~clipped] |= 2
    for mask, shift in ((full, 0), (clipped, 1)):
        bits[mask & (incidents(mask) < 4)] |= 4 << shift
        bits[:-1, :-1] |= quads(mask).astype(np.uint8) << (4 + shift)
        bits[centers(mask)] |= 64 << shift
    return clipped, bits


def classify(xyz, halfspaces, sizes=None):
    """Evaluate the original coordinates against retained training centers."""
    valid = (xyz >= 0).all(-1)
    require(
        valid.any() and np.isfinite(xyz).all() and (xyz[~valid] == -1).all(),
        "Invalid source",
    )
    pts = xyz[valid].astype(np.float64)
    inside = (pts @ halfspaces[:, :3].T + halfspaces[:, 3]).max(axis=1) <= 1e-8
    flags = np.zeros(valid.shape, np.uint8)
    flags[valid] = 1 + inside.astype(np.uint8)
    if sizes is not None:
        addresses = (pts[:, ::-1] // 128).astype(int)
        require((addresses < sizes.shape).all(), "Point outside fragment inventory")
        stored = sizes[tuple(addresses.T)]
        require(
            np.isin(stored, (0, 128**3)).all(),
            "Malformed historical object at a source control",
        )
        flags[valid] += 4 * (stored == 0).astype(np.uint8)
    return flags


def mask_summary(flags, bits):
    def count(a):
        return int(np.count_nonzero(a))

    return {
        "source_valid": count(flags),
        "holes": count(flags == 0),
        "outside_fit_hull": count((flags & 3) == 1),
        "inside_unlisted": count(flags == 6),
        "outside_unlisted": count(flags == 5),
        "status_2": count(flags == 2),
        "clipped": count(bits & 1),
        "orphans_removed": count(bits & 2),
        "full_boundary": count(bits & 4),
        "clipped_boundary": count(bits & 8),
        "full_quads": count(bits & 16),
        "clipped_quads": count(bits & 32),
        "full_centers_9x9": count(bits & 64),
        "clipped_centers_9x9": count(bits & 128),
    }


def grids_for_sample(sample):
    """Yield one segment at a time. All placements share the same support."""
    scans = source.load("scans")[sample]
    old, new = (source.scan(sample, side) for side in ("old", "new"))
    training = source.load("training")[sample]
    rows, fit = training["rows"], training["fit"]
    kept = [rows[i] for i in fit["kept_indices"]]
    require(
        len(kept) >= 12
        and all(r["reliable"] and r["row"]["split"] == "train" for r in kept),
        "Bad fit support",
    )
    hull = ConvexHull(np.array([r["old_xyz"] for r in kept])).equations
    sizes = local_v2.sizes() if sample == local_v2.SAMPLE else None
    matrices = {m: fit[m + "_xyz"] for m in METHODS if m != "profile"}
    for name, entry in sorted(source.load("source").items()):
        owner, segment = name.split("/")
        if owner != sample:
            continue
        xyz = source.grid(sample, segment)
        flags = classify(xyz, hull, sizes)
        clipped, bits = topology(flags)
        require(bool((bits & 128).any()), "No complete clipped 9x9 neighborhood")
        variants = {}
        for method in METHODS:
            if method == "profile":
                full = np.full_like(xyz, -1)
                valid = flags > 0
                full[valid] = shift_profile.apply_profile(
                    sample, xyz[valid].astype(np.float64)
                ).astype("<f4")
                require(
                    (full[valid] < np.asarray(new["header"]["shape"])[::-1]).all(),
                    "Profile outside scan",
                )
            else:
                full, info = remap(
                    xyz,
                    np.asarray(matrices[method])[:3],
                    new["header"]["shape"],
                    old["header"]["shape"],
                )
                require(info["n_outside"] == 0, "Scan bounds changed")
            require(np.array_equal((full >= 0).all(-1), flags > 0), "Validity changed")
            variants[method, "full"] = full
            variants[method, "clipped"] = np.where(
                clipped[..., None], full, np.float32(-1)
            )
        yield segment, entry, xyz, variants, (flags, clipped, bits), scans, matrices


def write_grid(parent, segment, target, method, version, xyz, original):
    title = f"{segment}-{method}-{version}-on-{target}"
    folder = parent / (title + ".tifxyz")
    folder.mkdir(parents=True)
    ok = (xyz >= 0).all(-1)
    pts = xyz[ok]
    require(
        pts.size and np.isfinite(xyz).all() and (xyz[~ok] == -1).all(),
        "Invalid returned points",
    )
    bbox = [pts.min(0).tolist(), pts.max(0).tolist()]
    meta = {
        "format": "tifxyz",
        "type": "seg",
        "name": title,
        "uuid": title,
        "bbox": bbox,
        "scale": [0.05, 0.05],
        "tiff_dimensions": list(ok.shape[::-1]),
        "coordinates": {"volume_uuid": target, "scale_factor": 1.0},
    }
    (folder / "meta.json").write_bytes(encoded(meta))
    for axis, plane in zip("xyz", np.moveaxis(xyz, -1, 0), strict=True):
        tiff(folder / (axis + ".tif"), plane)
    geometry = shape_checks(original, xyz)
    require(
        not geometry["degenerate_source_triangles"]
        and not geometry["opposed_or_collapsed_normals"],
        "Unexpected degenerate or reversed triangle",
    )
    return dict(
        segment=segment,
        method=method,
        version=version,
        directory=folder.name,
        shape_rc=list(ok.shape),
        scale=meta["scale"],
        bbox=bbox,
        retained=int(ok.sum()),
        xyz_sha256=source.digest(xyz.astype("<f4").tobytes()),
        sha256={p.name: pin(p) for p in folder.iterdir()},
        **geometry,
    )


def write_geometry(sample, root):
    """Build inside an empty working directory or raise. No CT or native dependency."""
    require(sample in source.SAMPLES, "Unknown sample")
    require(
        not root.is_symlink()
        and (not root.exists() or (root.is_dir() and not any(root.iterdir()))),
        "Expected an unused geometry directory",
    )
    parts, grids = {}, []
    for seg, entry, xyz, variants, masks, scans, matrices in grids_for_sample(sample):
        flags, _clipped, bits = masks
        folder = root / "masks" / seg
        folder.mkdir(parents=True)
        for name, arr in zip(("support", "clipped", "topology"), masks, strict=True):
            tiff(folder / (name + ".tif"), arr.astype(np.uint8))
        parts[seg] = {
            "shape_rc": list(flags.shape),
            "source_mesh_url": source.BASE + entry["path"],
            "source_sha256": entry["sha256"],
            "mask_sha256": {p.name: pin(p) for p in folder.iterdir()},
            "counts": mask_summary(flags, bits),
            "nearest_valid_rc": nearest(flags != 0),
            "review_center_rc": nearest(bits & 128),
        }
        for key, positions in variants.items():
            grids.append(
                write_grid(
                    root / "input", seg, scans["new"]["id"], *key, positions, xyz
                )
            )
    require(
        len(parts) == (8 if sample == local_v2.SAMPLE else 1), "Unexpected segment set"
    )
    totals = {
        k: sum(v["counts"][k] for v in parts.values())
        for k in next(iter(parts.values()))["counts"]
    }
    result = {
        "format": "local-placements-1",
        "sample": sample,
        "source": scans["old"]["id"],
        "target": scans["new"]["id"],
        "acquisition": scans["acquisition"],
        "pitch_um": scans["pitch_um"],
        "source_url": source.BASE + scans["old"]["path"].rstrip("/"),
        "target_url": source.BASE + scans["new"]["path"].rstrip("/"),
        "credit": CREDIT,
        "matrices_xyz": matrices,
        "legend": LEGEND,
        "segments": parts,
        "profile": {
            "method": "Experimental Gaussian kernel ridge correction to a local affine fit",
            "length_z_voxels": shift_profile.PARAMETERS[sample][0],
            "ridge": shift_profile.PARAMETERS[sample][1],
            "relative_xy_precision": shift_profile.PARAMETERS[sample][2],
        },
        "counts_by_address": totals,
        "grids": grids,
        "counts": {"grids": len(grids), "retained": sum(r["retained"] for r in grids)},
        "source_pins": {
            k: source.PINS[k]
            for k in ("source.json", "training.json", "scans.json", "inventory.json")
        },
    }
    (root / "manifest.json").write_bytes(encoded(result))
    return result


def fresh(output, operation):
    """Build next to a new destination. Never merge into an existing directory."""
    require(
        output.parent.is_dir() and not os.path.lexists(output),
        "Choose a new path with an existing parent",
    )
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        result = operation(stage)
        require(not os.path.lexists(output), "Output already exists")
        stage.rename(output)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sample", choices=source.SAMPLES)
    p.add_argument(
        "output", type=Path, help="New directory for TIFXYZ, masks and manifest"
    )
    a = p.parse_args()
    try:
        result = fresh(a.output, lambda d: write_geometry(a.sample, d))
    except (OSError, ValueError, KeyError) as e:
        p.error(str(e))
    print(json.dumps(result["counts_by_address"], indent=2))


if __name__ == "__main__":
    main()
