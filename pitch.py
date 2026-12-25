# SPDX-License-Identifier: MIT
"""Measure TIFXYZ sampling in physical units and optionally write a separate grid.

Use an isotropic scan's level-0 voxel size in micrometers. Only local files
are read. A new scale changes the UV raster, leaving all XYZ samples in place.
"""

from __future__ import annotations

import argparse
import json
import math
from hashlib import sha256
from io import BytesIO
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile


def require(ok, message):
    if not ok:
        raise ValueError(message)


def positive(value, name):
    require(
        isinstance(value, Real) and not isinstance(value, bool),
        f"Expected a number for {name}",
    )
    value = float(value)
    require(math.isfinite(value) and value > 0, f"Expected positive finite {name}")
    return value


def scale(value):
    require(
        isinstance(value, (tuple, list, np.ndarray)) and np.shape(value) == (2,),
        "Expected a pair of scales in X,Y order",
    )
    return [positive(v, "scale") for v in value]


def extent(shape, step):
    """Villa fullExtent multiplies by the reciprocal of float32(scale)."""
    result = []
    for n, v in zip(shape, reversed(step), strict=True):
        if v is None:
            return None
        with np.errstate(over="ignore", under="ignore"):
            f = float(np.float32(v))
        if not math.isfinite(f) or f <= 0:
            return None
        size = n * (1.0 / f)
        a = math.floor(size)
        size = max(1, a + int(size - a >= 0.5))
        if size >= 2**31:
            return None
        result.append(size)
    return result


def convert_uv(uv, source_xy, destination_xy, *, centered=False):
    """Map continuous XY indices without rounding, clipping or sampling a raster."""
    p = np.asarray(uv, dtype=float)
    require(p.shape[-1:] == (2,) and np.isfinite(p).all(), "Expected finite UV pairs")
    offset = 0.5 if centered else 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        mapped = (p + offset) * scale(source_xy) / scale(destination_xy) - offset
    require(np.isfinite(mapped).all(), "Unrepresentable UV conversion")
    return mapped


def edge_stats(g, good, step, voxel, target):
    """One orientation. Adjacent rows in this view share each edge exactly once."""
    take = good[:-1] & good[1:]
    d = np.subtract(g[1:][take], g[:-1][take], dtype=np.float64)
    length = np.linalg.norm(d, axis=1)
    require(np.isfinite(length).all(), "Unrepresentable coordinate difference")
    values = length[length > 0]
    info = {
        "positive_edges": int(values.size),
        "zero_edges": int(length.size - values.size),
        "missing_edges": int(take.size - length.size),
    }
    if not values.size:
        return info, None, None, None
    q = np.percentile(values, [5, 50, 95])
    median = float(q[1])
    unit = positive(median * voxel, "physical edge length")
    native = positive(unit * step, "native pitch")
    proposal = None if target is None else positive(target / unit, "proposed scale")

    def pitches(increment):
        if increment is None:
            return None
        return [positive(float(t) * voxel * increment, "local pitch") for t in q]

    info.update(
        edge_voxels_p05_p50_p95=q.tolist(),
        native_pitch_um_p05_p50_p95=pitches(step),
        target_pitch_um_p05_p50_p95=pitches(proposal),
        relative_mad=float(np.median(np.abs(values - median)) / median),
        longest_edge_voxels=float(values.max()),
    )
    return info, median, native, proposal


def cells(g, good):
    """Check both triangles on the top-left to bottom-right diagonal."""
    complete = collapsed = opposed = 0
    for r in range(0, len(g) - 1, 128):
        ok = good[r : r + 129]
        take = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]
        complete += int(take.sum())
        if not take.any():
            continue
        block = g[r : r + 129]
        a, b, c, d = [
            q[take].astype(float)
            for q in (block[:-1, :-1], block[:-1, 1:], block[1:, 1:], block[1:, :-1])
        ]
        u, v, w = b - a, c - a, d - a
        first, second = np.cross(u, v), np.cross(v, w)
        degenerate = (np.linalg.norm(first, axis=1) == 0) | (
            np.linalg.norm(second, axis=1) == 0
        )
        turn = np.sum(first * second, axis=1) <= 0
        collapsed += int(degenerate.sum())
        opposed += int((turn & ~degenerate).sum())
    return {
        "complete_cells": complete,
        "collapsed_cells": collapsed,
        "opposed_cells": opposed,
        "valid_cells": complete - collapsed - opposed,
    }


def measure(xyz, scale_xy, voxel_um, target_um=None):
    """Estimate per-axis pitch on H×W×3 voxel coordinates. Inputs are unchanged.

    X is the column direction and Y the row direction. Each undirected edge
    enters its own distribution once if both vertices are finite, nonnegative
    and distinct. Every positive edge counts, even next to a hole. An empty
    distribution gives null for that axis. A target is optional for inspection.
    """
    g = np.asarray(xyz)
    require(
        g.ndim == 3
        and g.shape[2] == 3
        and min(g.shape[:2]) >= 2
        and g.dtype.kind in "fiu",
        "Expected a real H×W×3 grid with at least two rows and columns",
    )
    require(not np.ma.isMaskedArray(xyz), "Use negative triples for absent vertices")
    voxel = positive(voxel_um, "isotropic voxel size")
    target = None if target_um is None else positive(target_um, "target pitch")
    native = scale(scale_xy)
    good = np.all(np.isfinite(g) & (g >= 0), axis=-1)
    info = cells(g, good)
    warnings = []
    if not good.all():
        warnings.append("Missing vertices interrupt edges. No edges span gaps.")
    if not info["valid_cells"]:
        warnings.append(
            "No complete, noncollapsed cell with agreeing triangle normals."
        )
    if info["collapsed_cells"] or info["opposed_cells"]:
        warnings.append(
            "Some complete cells collapse or turn. Scale changes cannot repair them."
        )
    axes = {}
    medians = []
    pitches = []
    steps = []
    for k, axis, step in zip(("x", "y"), (1, 0), native, strict=True):
        a, m, p, s = edge_stats(
            g.swapaxes(0, axis), good.swapaxes(0, axis), step, voxel, target
        )
        axes[k] = a
        medians.append(m)
        pitches.append(p)
        steps.append(s)
        if m is None:
            warnings.append(
                f"No positive {k.upper()} edges. Pitch is undefined on this axis."
            )
            continue
        if a["zero_edges"]:
            warnings.append(f"Coincident {k.upper()} neighbors were excluded.")
        lo, _, hi = a["edge_voxels_p05_p50_p95"]
        if lo < 0.9 * m or hi > 1.1 * m:
            warnings.append(
                f"Local {k.upper()} spacing varies by over 10% at the 5th or 95th percentile."
            )
        if a["longest_edge_voxels"] > 2 * m:
            warnings.append(
                f"Some {k.upper()} edges exceed twice the median. Check for seams."
            )
    shape = list(g.shape[:2])
    native_shape = extent(shape, native)
    new_shape = None if target is None else extent(shape, steps)
    if native_shape is None or (target is not None and new_shape is None):
        warnings.append(
            "A full-resolution shape is unavailable or exceeds the native reader's range."
        )
    if target is not None:
        warnings.append(
            "A new scale changes raster coordinates. Remap annotations and regenerate textures before reuse."
        )
        if any(s is not None and s > 1 for s in steps):
            warnings.append(
                "The requested raster skips control intervals on at least one axis."
            )
    return {
        "shape_rc": shape,
        "voxel_um": voxel,
        "target_um": target,
        "scale_xy": native,
        "step_xy": None if target is None else steps,
        "native_shape_rc": native_shape,
        "target_shape_rc": new_shape,
        "native_pitch_xy_um": pitches,
        "median_edge_xy_voxels": medians,
        "positive_edges_xy": [v["positive_edges"] for v in axes.values()],
        "valid_vertices": int(good.sum()),
        "missing_vertices": int(good.size - good.sum()),
        **info,
        "axes": axes,
        "warnings": warnings,
    }


# Only descriptive fields and geometry properties are known to survive a
# change of UV raster. Arbitrary texture and annotation links may not.
METADATA = {
    "format",
    "type",
    "uuid",
    "bbox",
    "scale",
    "area",
    "area_vx2",
    "papyrus_transfer",
    "provenance",
    "author",
    "source",
    "license",
    "credits",
    "attribution",
    "description",
    "citation",
    "name",
}
DOCS = {
    "README.md",
    "DATA.md",
    "CITATION.cff",
    "LICENSE",
    "LICENSE.md",
    "NOTICE",
    "NOTICE.md",
}


def unique(items):
    d = dict(items)
    require(len(d) == len(items), "Duplicate metadata key")
    return d


def read_image(raw, mask=False):
    # Read one local IFD, never an OME series referencing companion files.
    with tifffile.TiffFile(BytesIO(raw)) as t:
        require(len(t.pages) == 1, "Expected exactly one TIFF page")
        page = t.pages[0]
        require(
            len(page.shape) == 2
            and page.samplesperpixel == 1
            and not page.subifds
            and page.tags.valueof("Orientation", 1) == 1,
            "Expected an upright scalar TIFF",
        )
        if mask:
            require(
                page.dtype.kind in "bu", "Expected an unsigned or Boolean vertex mask"
            )
        else:
            require(page.dtype == np.float32, "Expected float32 XYZ channels")
        return page.asarray()


def load(source):
    def raw(name):
        file = source / name
        require(
            file.is_file() and not file.is_symlink(),
            f"Expected a local regular file for {name}",
        )
        return file.read_bytes()

    text = raw("meta.json").decode("utf-8")
    meta = json.loads(text, object_pairs_hook=unique)
    json.dumps(meta, allow_nan=False)
    require(
        isinstance(meta, dict)
        and meta.get("format") == "tifxyz"
        and meta.get("type", "seg") == "seg",
        "Expected tifxyz segment metadata",
    )
    scale(meta.get("scale"))
    uid = meta.get("uuid", source.name)
    require(
        isinstance(uid, str) and uid.strip() and uid.isprintable(),
        "Invalid source UUID",
    )
    files = {f"{k}.tif": raw(f"{k}.tif") for k in "xyz"}
    xyz = np.stack([read_image(v) for v in files.values()], axis=-1)
    names = {file.name for file in source.iterdir()}
    require(
        not any(
            n.lower() in ("mask.tif", "mask.tiff") and n != "mask.tif" for n in names
        ),
        "Only an unambiguous mask.tif is supported",
    )
    if "mask.tif" in names:
        files["mask.tif"] = raw("mask.tif")
        mask = read_image(files["mask.tif"], mask=True)
        require(
            mask.shape == xyz.shape[:2] and np.isin(mask, [0, 1, 255]).all(),
            "Use a binary mask.tif with one value per stored vertex",
        )
        # Apply the mask to the measurement view only. Copy original TIFF bytes.
        xyz[mask == 0] = -1
    extras = names - files.keys() - DOCS - {"meta.json"}
    return xyz, meta, text, files, extras


def encode(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def write_grid(source, dest, meta, text, files, g, report):
    # Resolve before creating parents. A missing intermediate followed by ".."
    # must not cause mkdir to alter the input tree. Keep a symlink leaf visible.
    dest = dest.parent.resolve() / dest.name
    require(
        dest.suffix == ".tifxyz" and dest.stem.strip(". ") and dest.stem.isprintable(),
        "Choose an output name ending in .tifxyz",
    )
    require(
        not dest.exists()
        and not dest.is_symlink()
        and not dest.resolve().is_relative_to(source.resolve()),
        "Use an unused destination outside the input directory",
    )
    require(
        dest.stem != meta.get("uuid", source.name),
        "Output UUID must differ from the source UUID",
    )
    require(
        report["valid_cells"] > 0
        and not report["collapsed_cells"]
        and not any(a["zero_edges"] for a in report["axes"].values()),
        "A copy requires usable cells, no collapsed triangles and no coincident neighbors",
    )
    for key in ("native_shape_rc", "target_shape_rc"):
        require(
            report[key] and min(report[key]) >= 2,
            "Unusable or unrepresentable full raster dimensions",
        )
    for name in DOCS:
        path = source / name
        if path.exists() or path.is_symlink():
            require(
                path.is_file() and not path.is_symlink(),
                "Expected regular credit files",
            )
            files[name] = path.read_bytes()
    valid = g[np.all(np.isfinite(g) & (g >= 0), -1)]
    bounds = [valid.min(0).tolist(), valid.max(0).tolist()]
    old, new = report["scale_xy"], report["step_xy"]
    changed = {**meta, "scale": new, "uuid": dest.stem}
    if meta.get("bbox") != bounds:
        changed["bbox"] = bounds
    receipt = {
        "operation": "Change raster scale only. XYZ coordinates and hole locations are unchanged.",
        "tool": "https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.8.0/pitch.py",
        "source_meta_json": text,
        "source_meta_sha256": sha256(text.encode()).hexdigest(),
        "copied_sha256": {k: sha256(v).hexdigest() for k, v in sorted(files.items())},
        "new_uuid": dest.stem,
        "new_meta_sha256": sha256(encode(changed)).hexdigest(),
        "uv_conversion": {
            "order": "X (columns), Y (rows)",
            "source_to_output_xy": (np.array(old) / new).tolist(),
            "output_to_source_xy": (np.array(new) / old).tolist(),
            "rule": "new_index = (old_index + offset) * source_to_output_xy - offset",
            "offset": "Use 0 for Villa fullRaster, or 0.5 only if both rasters sample pixel centers that way.",
            "caution": "Keep fractional positions. Check bounds and support. Regenerate dependent rasters and annotations.",
        },
        "credit": "Retain original attribution and terms. Vesuvius Challenge data and derivatives are CC BY-NC 4.0. https://scrollprize.org/data",
        "measurement": report,
    }
    files["meta.json"] = encode(changed)
    files["pitch.json"] = encode(receipt)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / dest.name
        stage.mkdir()
        for name, data in files.items():
            out = stage / name
            out.write_bytes(data)
            require(out.read_bytes() == data, "Grid readback failed for " + name)
        require(
            not dest.exists() and not dest.is_symlink(),
            "Destination appeared during export",
        )
        stage.rename(dest)
    return {"uuid": dest.stem, "sidecar": "pitch.json", "bbox": changed["bbox"]}


def inspect_grid(source, voxel_um, target_um=None, output=None):
    """Inspect one local directory. Write only if output and a target were supplied."""
    require(
        output is None or target_um is not None, "Writing a copy requires --target-um"
    )
    source = Path(source).resolve(strict=True)
    g, meta, text, files, extras = load(source)
    report = measure(g, meta["scale"], voxel_um, target_um)
    report["vertex_mask"] = "mask.tif" in files
    unknown = meta.keys() - METADATA
    if "pitch.json" in extras:
        report["warnings"].append(
            "A pitch sidecar is present. Start from the original grid for another copy."
        )
    if extras - {"pitch.json"} or unknown:
        report["warnings"].append(
            "Unrecognized companions or metadata prevent export. Check for UV-dependent content."
        )
    if output is not None:
        require(
            not extras and not unknown,
            "Use the original geometry without unverified companion files or metadata. Preserve credits.",
        )
        report["output"] = write_grid(
            source, Path(output), meta, text, files, g, report
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path, help="Local TIFXYZ directory")
    parser.add_argument(
        "--voxel-um",
        type=float,
        required=True,
        help="Micrometers per isotropic XYZ voxel",
    )
    parser.add_argument(
        "--target-um", type=float, help="Desired median pitch in both directions"
    )
    parser.add_argument(
        "--output", type=Path, help="Unused .tifxyz directory for a separate grid"
    )
    args = parser.parse_args()
    try:
        details = inspect_grid(args.grid, args.voxel_um, args.target_um, args.output)
        print(json.dumps(details, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
