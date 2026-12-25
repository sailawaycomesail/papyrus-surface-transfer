"""Audit TIFXYZ pitch on aligned original and released vertices without CT reads."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from mesh import CACHE, FILES, HERE, RESULTS, load_grid, valid_mask
from selected_support import BUNDLES, read, zip_grid

OUTPUT = RESULTS / "pitch" / "pairs.json"
REPLICA = "PHerc0814/20260226000000"
AXES = ("row", "column")
CUT = 2.0  # Descriptive split between two observed groups, not a quality threshold.


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def checked_source(folder, expected):
    actual = {name: digest(folder / name) for name in FILES}
    require(actual == expected, "Source hash mismatch for " + folder.name)
    return load_grid(folder)


def metadata(g, meta):
    ok = valid_mask(g)
    require(
        meta["format"] == "tifxyz"
        and meta["type"] == "seg"
        and np.all(g[~ok] == -1)
        and ok.any(),
        "Unexpected grid or missing-vertex representation",
    )
    p = g[ok]
    require(np.array_equal([p.min(0), p.max(0)], meta["bbox"]), "Wrong XYZ bounds")


def lengths(grid, ok, axis):
    """Visit each qualifying horizontal or vertical edge once, without diagonals."""
    a = np.moveaxis(grid, axis, 0)
    m = np.moveaxis(ok, axis, 0)
    take = m[1:] & m[:-1]
    d = a[1:][take].astype(float) - a[:-1][take].astype(float)
    return np.sqrt((d * d).sum(1))


def stretch(grid, cells, scale):
    """Ratio of the two singular values of the bilinear Jacobian at cell centers."""
    a, b, c, d = [
        q[cells].astype(float)
        for q in (grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:])
    ]
    u = ((b - a) + (d - c)) * (scale[0] / 2)
    v = ((c - a) + (d - b)) * (scale[1] / 2)
    uu, vv, uv = ((x * y).sum(1) for x, y in ((u, u), (v, v), (u, v)))
    area = np.linalg.norm(np.cross(u, v), axis=1)
    require(len(area) and np.all(area > 0), "Missing or singular cell centers")
    # Largest eigenvalue of JᵀJ divided by the product of the singular values.
    return (uu + vv + np.hypot(uu - vv, 2 * uv)) / (2 * area)


def rounded(x):
    return round(float(x), 9)


def measure(old, new, scale, voxel_um):
    """Compare exactly the same grid edges. Keep the unfiltered source as a control."""
    s = np.asarray(scale, dtype=float)
    require(
        old.shape == new.shape
        and old.ndim == 3
        and old.shape[-1] == 3
        and s.shape == (2,)
        and np.isfinite(s).all()
        and (s > 0).all()
        and np.isfinite(voxel_um)
        and voxel_um > 0,
        "Invalid grid shape or scale",
    )
    source = valid_mask(old)
    both = valid_mask(new)
    require(source[both].all(), "Selected grid introduced a vertex")
    rec = {"source_vertices": int(source.sum()), "matched_vertices": int(both.sum())}
    for i, name in enumerate(AXES):
        step = s[1 - i]  # TIFXYZ stores X,Y while indexing uses row,column.
        a, b = (lengths(g, both, i) for g in (old, new))
        full = (
            lengths(old, source, i)
            if rec["source_vertices"] != rec["matched_vertices"]
            else a
        )
        require(
            len(a) and np.min(a) > 1e-4 and np.min(b) > 0, "Missing or collapsed edge"
        )
        first, last = np.median(a), np.median(b)
        rec[name] = {
            "source_all_n": len(full),
            "n": len(a),
            "source_all_vox_per_uv": rounded(np.median(full) * step),
            "source_control_vox": rounded(first),
            "selected_control_vox": rounded(last),
            "source_vox_per_uv": rounded(first * step),
            "selected_vox_per_uv": rounded(last * step),
            "source_um_per_uv": rounded(first * step * voxel_um),
            "selected_um_per_uv": rounded(last * step * voxel_um),
            "median_change_fraction": rounded(last / first - 1),
            "max_abs_edge_change_fraction": rounded(np.abs(b / a - 1).max()),
        }
    complete = both[:-1, :-1] & both[1:, :-1] & both[:-1, 1:] & both[1:, 1:]
    before, after = (stretch(g, complete, s) for g in (old, new))
    stats = {
        "n": len(before),
        "source_p50_p95_p99": np.percentile(before, [50, 95, 99]).round(6).tolist(),
        "selected_p50_p95_p99": np.percentile(after, [50, 95, 99]).round(6).tolist(),
    }
    for threshold in (1.1, 2):
        x, y = before > threshold, after > threshold
        stats[f"over_{threshold}"] = [int(k.sum()) for k in (x, y, x & y)]
    rec["stretch"] = stats
    return rec


def replica(old, new, src):
    """Separate the pooled 46527 canvas from the 94 selected-grid outputs."""
    root = RESULTS / "replica"
    path = root / "PHerc0814-46527.zip"
    grid = read(root / "grid.json")
    with ZipFile(path) as z:
        doc = json.loads(z.read("manifest.json"))
        name = doc["grid_directory"]
        hashes = {k: doc["sha256"][name + "/" + k] for k in FILES}
        pooled, meta = zip_grid(z, {"directory": name, "sha256": hashes})
        metadata(pooled, meta)
    require(
        doc["grid"] == grid
        and doc["sources"] == read(root / "sources.json")
        and all(doc["sources"][src["path"] + k] == src["sha256"][k] for k in FILES)
        and np.array_equal(pooled, new)
        and grid["scale"] == meta["scale"] == [0.2, 0.2]
        and grid["canvas_rc"] == [5 * n for n in new.shape[:2]]
        and all(
            sha256(np.ascontiguousarray(g)).hexdigest() == grid[k]
            for g, k in ((old, "previous_xyz"), (new, "december_xyz"))
        ),
        "46527 geometry or canvas mismatch",
    )
    return {
        "archive_sha256": digest(path),
        "scale": meta["scale"],
        "canvas_rc": grid["canvas_rc"],
        "identical_selected_xyz_sha256": grid["december_xyz"],
    }


def pair(cache, key, src, row, archive, pitch):
    require(
        row["source_path"] == src["path"] and set(row["sha256"]) == set(FILES),
        "Source identity or destination file list changed",
    )
    old, m = checked_source(cache / key, src["sha256"])
    new, n = zip_grid(archive, row)
    metadata(old, m)
    metadata(new, n)
    require(
        m["scale"] == n["scale"] == row["scale"]
        and row["bbox"] == n["bbox"]
        and row["shape_rc"] == list(old.shape[:2]),
        "Changed scale, bounds or shape",
    )
    out = measure(old, new, m["scale"], pitch)
    require(
        out["source_vertices"] == row["source_valid"]
        and out["matched_vertices"] == row["retained"]
        and row["source_valid"] - row["retained"]
        == row["outside_source"] + row["outside_target"]
        and sum(out[a]["n"] for a in AXES) == row["edges"]
        and max(out[a]["max_abs_edge_change_fraction"] for a in AXES)
        == rounded(row["max_relative_edge_change"])
        and 2 * out["stretch"]["n"] == row["triangles"],
        "Selected inventory mismatch",
    )
    out.update(
        source_path=src["path"],
        selected_directory=row["directory"],
        shape_rc=row["shape_rc"],
        scale=m["scale"],
        voxel_um=pitch,
        source_sha256=src["sha256"],
        selected_sha256=row["sha256"],
    )
    if key == REPLICA:
        out["pooled_46527"] = replica(old, new, src)
    return out


def grouping(pairs, stage):
    """Each grid contributes two axis medians, regardless of its size."""
    groups = {"lower": [], "higher": []}
    high = []
    for key, row in pairs.items():
        vals = [row[k][stage + "_vox_per_uv"] for k in AXES]
        require(min(vals) > CUT or max(vals) <= CUT, "Axes disagree on group")
        if min(vals) > CUT:
            high.append(key)
            groups["higher"].extend(vals)
        else:
            groups["lower"].extend(vals)
    return {
        "higher_keys": sorted(high),
        "axis_min_median_max": {
            label: np.percentile(values, [0, 50, 100]).round(9).tolist()
            for label, values in groups.items()
            if values
        },
    }


def summary(pairs):
    rows = list(pairs.values())
    axes = [p[k] for p in rows for k in AXES]
    groups = {k: grouping(pairs, k) for k in ("source_all", "source", "selected")}
    return {
        "pairs": len(rows),
        "source_files": sum(len(p["source_sha256"]) for p in rows),
        "selected_files": sum(len(p["selected_sha256"]) for p in rows),
        "source_vertices": sum(p["source_vertices"] for p in rows),
        "matched_vertices": sum(p["matched_vertices"] for p in rows),
        "source_edges": sum(a["source_all_n"] for a in axes),
        "matched_edges": sum(a["n"] for a in axes),
        "max_abs_axis_median_change_fraction": max(
            abs(a["median_change_fraction"]) for a in axes
        ),
        "max_abs_edge_change_fraction": max(
            a["max_abs_edge_change_fraction"] for a in axes
        ),
        "split_vox_per_uv": CUT,
        **groups,
        "same_groups": len({tuple(g["higher_keys"]) for g in groups.values()}) == 1,
        "complete_cells": sum(p["stretch"]["n"] for p in rows),
        "stretch_counts_source_selected_both": {
            k: np.sum([p["stretch"][k] for p in rows], axis=0).tolist()
            for k in ("over_1.1", "over_2")
        },
    }


def audit(cache=CACHE):
    pins = (
        HERE / "mesh_sources.json",
        BUNDLES / "sources.json",
        HERE / "volumes.json",
        RESULTS / "expansion/sources.json",
    )
    first, extra, catalog, expansion = map(read, pins)
    require(not first.keys() & extra.keys(), "Repeated source ID")
    sources = first | extra
    catalog.update({s: row["volumes"] for s, row in expansion.items()})
    samples = {}
    pairs = {}
    for path in sorted(BUNDLES.glob("PHerc*.json")):
        doc = read(path)
        sample = path.stem
        x, y = (catalog[sample][doc[k]] for k in ("source", "target"))
        require(
            sample == doc["sample"]
            and x["scan_id"] == y["scan_id"]
            and x["pixel_size_um"] == y["pixel_size_um"]
            and doc["archive"] == f"{sample}-on-{doc['target']}.zip",
            "Selected acquisition or pitch changed",
        )
        archive = BUNDLES / doc["archive"]
        samples[sample] = {k: doc[k] for k in ("source", "target", "method", "archive")}
        samples[sample].update(
            scan_id=x["scan_id"],
            voxel_um=x["pixel_size_um"],
            archive_sha256=digest(archive),
            manifest_sha256=digest(path),
            grids=len(doc["grids"]),
        )
        with ZipFile(archive) as z:
            require(
                json.loads(z.read("manifest.json")) == doc
                and len(set(z.namelist())) == len(z.namelist()),
                "Archive manifest mismatch or duplicate member",
            )
            for row in doc["grids"]:
                key = sample + "/" + row["segment"]
                src = sources[key]
                require(
                    key not in pairs
                    and row["segment"].isdigit()
                    and src["path"].startswith(sample + "/segments/" + row["segment"])
                    and "-on-" + doc["source"] + "-" in src["path"]
                    and row["directory"]
                    == f"{row['segment']}-{doc['method']}-on-{doc['target']}.tifxyz",
                    "Duplicate or misplaced grid",
                )
                pairs[key] = pair(cache, key, src, row, z, x["pixel_size_um"])
    require(
        len(samples) == 5
        and len(pairs) == 94
        and pairs.keys() == sources.keys()
        and REPLICA in pairs,
        "Expected one selected grid per source in the complete release",
    )
    return {
        "summary": summary(pairs),
        "manifest_sha256": {f.relative_to(HERE).as_posix(): digest(f) for f in pins},
        "samples": samples,
        "pairs": pairs,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache",
        type=Path,
        default=CACHE,
        help="Source directory with SAMPLE/SEGMENT subfolders",
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--verify",
        action="store_true",
        help="Check all hashes and compare the saved receipt",
    )
    group.add_argument(
        "--output", type=Path, help="Write the full receipt to a new file"
    )
    args = p.parse_args()
    if args.output and args.output.exists():
        p.error("Choose a new output file")
    try:
        report = audit(args.cache)
    except FileNotFoundError as exc:
        p.error(f"Missing file {exc.filename}. See PITCH_PAIRS.md for cache setup.")
    if args.verify:
        require(report == read(OUTPUT), "Pitch receipt differs")
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            print(json.dumps(report, indent=2, allow_nan=False), file=f)
    print(json.dumps(report["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
