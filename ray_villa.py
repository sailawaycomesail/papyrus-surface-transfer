"""Check five local December CT exports and native Villa raster semantics offline."""

from __future__ import annotations

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

import numpy as np
import tifffile

from inspect_surface import get_grid
from pitch_check import blocks
from pitch_villa import COMMIT, FILES, check_map, invoke, medians, read, require
from ray_check import audit
from ray_verify import (
    FREEZE,
    INNER,
    ROOT,
    SIDE,
    blur,
    classify,
    correction,
    digest,
    directions,
    interpolate,
    masks,
)

REPORT = ROOT / "villa.json"
TIFS = {
    "stack": ("ZYX", (21, SIDE, SIDE), "uint8"),
    "plane10": ("YX", (SIDE, SIDE), "uint8"),
    "xyz": ("CYX", (3, SIDE, SIDE), "float32"),
    "normal": ("CYX", (3, SIDE, SIDE), "float32"),
    "valid": ("YX", (SIDE, SIDE), "uint8"),
    "quad_ok": ("YX", (SIDE - 1, SIDE - 1), "uint8"),
}


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def choose(sites):
    """Post-hoc demonstrations. Break equal decreases by the full field ID."""

    def rank(key):
        record = sites[key]
        return record["guard"]["reversed"] - record["native"]["reversed"], key

    selected = {}
    for name in sorted(sites, key=rank):
        selected.setdefault(name.split("/")[0], name)
    return dict(sorted(selected.items()))


def reference(name, plan):
    """Reconstruct the guarded field from the original archive, including its halo."""
    base, i = name.rsplit("-", 1)
    sample, segment = base.split("/")
    spec = plan[base]
    site = spec["sites"][int(i) - 1]
    info, grid, _, codes = get_grid(sample, segment)
    require(info["target"] == spec["target"], "Unexpected December reconstruction")
    p = interpolate(grid, codes, site, spec["step_rc"])
    depths = (np.arange(-10, 11) + 0.125) * 9.596 / spec["voxel_um"]
    n = directions(p, 1)
    p = p[4:-4, 4:-4]
    base_check = audit(p, n, depths)
    passed = classify(base_check, base_check.surface)
    v = correction(n, blur(n), passed, max(abs(depths)))
    quads, valid = masks(classify(audit(p, v, depths), base_check.surface))
    return spec, site, depths, p[INNER], v[INNER], quads, valid


def images(folder, meta):
    """Verify each scalar TIFF page and its sidecar array hash and axis order."""
    out = {}
    for key, (axes, shape, dtype) in TIFS.items():
        filename = key + ".tif"
        with tifffile.TiffFile(folder / filename) as f:
            require(
                len(f.series) == 1
                and f.series[0].axes == axes
                and len(f.pages) == (shape[0] if len(shape) == 3 else 1)
                and all(page.shape == shape[-2:] for page in f.pages),
                "Wrong TIFF pages or axes for " + key,
            )
            a = f.asarray()
        require(
            a.shape == shape
            and a.dtype == np.dtype(dtype)
            and meta["files"][filename]
            == {
                "axes": axes,
                "shape": list(shape),
                "dtype": dtype,
                "array_sha256": digest(a),
            },
            "Changed array or descriptor for " + key,
        )
        out[key] = a
    return out


def map_support(valid):
    """Villa's linear query needs the enclosing cell even at a stored vertex."""
    cells = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    return cells, np.pad(cells, ((0, 1), (0, 1)), mode="edge")


def native(binary, folder, xyz, valid):
    """Read every native record, integer pixel and interior half-cell address."""
    size = list(valid.shape)
    inner = [k - 1 for k in size]
    header, stored, observed, (raster, mid) = invoke(
        binary,
        folder,
        [([0, 0], None, size), ([0.5, 0.5], [1, 1], inner)],
        vertices=True,
    )
    require(
        header["shape_rc"] == header["full_shape_rc"] == size
        and header["scale_rc"] == [1, 1]
        and header["uuid"] == folder.stem
        and np.allclose(
            header["median_edge_rc_voxels"], medians(xyz, valid), rtol=2e-15, atol=0
        )
        and all(
            w["step_rc"] == [1, 1] and w["origin_rc"] == [v, v]
            for w, v in zip(header["windows"], [0, 0.5], strict=True)
        ),
        "Unexpected native dimensions, scale, sampling phase, edge medians or UUID",
    )
    require(
        stored.tobytes() == xyz.tobytes() and np.array_equal(observed, valid),
        "Stored native XYZ or validity differs",
    )
    cells, usable = map_support(valid)
    rr = np.where(usable[..., None], xyz, np.nan)
    require(
        check_map(raster, rr) == 0 and not (usable & ~valid).any(),
        "Different integer raster support or values",
    )
    p = xyz.astype(float)
    centers = (p[:-1, :-1] + p[:-1, 1:] + p[1:, :-1] + p[1:, 1:]) / 4
    centers[~cells] = np.nan
    err = check_map(mid, centers)
    gaps = np.argwhere(valid & ~usable)
    return {
        "vertices": int(valid.size),
        "valid_vertices": int(valid.sum()),
        "holes": int((~valid).sum()),
        "linear_integer_valid": int(usable.sum()),
        "additional_integer_gaps": len(gaps),
        "first_additional_gap_rc": gaps[0].tolist() if len(gaps) else None,
        "cell_centers": int(cells.size),
        "valid_cell_centers": int(cells.sum()),
        "max_center_error_voxels": round(err, 9),
    }


def verify_export(a, p, n, quads, valid, depths):
    """Check signed geometry, rejection masks, missing fills and plane offsets."""
    xyz = np.moveaxis(a["xyz"], 0, -1)
    normal = np.moveaxis(a["normal"], 0, -1)
    require(
        np.array_equal(a["valid"], valid)
        and np.array_equal(a["quad_ok"], quads)
        and np.array_equal(a["stack"][10], a["plane10"])
        and (xyz[~valid] == -1).all()
        and (normal[~valid] == 0).all()
        and (a["stack"][:, ~valid] == 0).all(),
        "Mask, central image or invalid fill differs",
    )
    require(
        valid.any()
        and (xyz[valid] >= 0).all()
        and np.array_equal(xyz[valid], p[valid].astype("f4"))
        and np.allclose(normal[valid], n[valid], rtol=0, atol=6e-8),
        "Different zero-offset XYZ or signed directions",
    )
    x, v = xyz[valid].astype(float), normal[valid].astype(float)
    q, u = p[valid], n[valid]
    worst = max(
        float(np.linalg.norm((x + d * v) - (q + d * u), axis=-1).max()) for d in depths
    )
    require(worst < 0.003, "Unexpected float32 coordinate error")
    return xyz, round(worst, 9)


def footprint(p, n, valid, depths, meta):
    """Reconstruct the exact block set from float64 locations, without CT reads."""
    src = read(ROOT / "volumes.json")[meta["volume"]]
    require(
        meta["shape_zyx"] == src["shape_zyx"]
        and meta["volume_metadata_sha256"] == src["sha256"],
        "Unexpected source volume",
    )
    keys = set()
    for d in depths:
        cell = np.floor(p[valid] + d * n[valid])
        require(
            (cell >= 0).all() and (cell + 1 < src["shape_zyx"][::-1]).all(),
            "Interpolation stencil out of range",
        )
        keys.update(blocks(cell, cell + 1))
    names = {",".join(map(str, k)) for k in keys}
    require(
        [list(k) for k in sorted(keys)] == meta["chunks_zyx"]
        and names == set(meta["chunk_sha256_zyx"]),
        "Different CT footprint",
    )
    return len(keys)


def check(binary, folder, name, plan, row):
    sample, segment = name.rsplit("-", 1)[0].split("/")
    spec, site, depths, p, n, quads, valid = reference(name, plan)
    meta = read(folder / "map.json")
    require(
        meta["sample"] == sample
        and meta["segment"] == segment
        and meta["method"] == "guard"
        and meta["origin_rc"] == site["origin_rc"]
        and meta["volume"] == spec["target"]
        and meta["voxel_um"] == spec["voxel_um"]
        and meta["step_rc"] == spec["step_rc"]
        and meta["shape_rc"] == [SIDE, SIDE]
        and meta["control_vertices_rc_inclusive"] == site["vertices_rc"]
        and meta["plan_sha256"] == pin(ROOT / "plan.json")
        and meta["center_plane"] == 10
        and meta["plane10_offset_um"] == 1.1995
        and np.shape(meta["depth_um"]) == (21,)
        and np.allclose(meta["depth_um"], depths * spec["voxel_um"], atol=1e-12, rtol=0)
        and meta["certified_quads"] == int(quads.sum())
        and meta["geometry"]["masks"] == row["guard"]["masks"]
        and meta["valid_pixels"] == int(valid.sum())
        and np.shape(meta["depth_voxels"]) == (21,)
        and np.allclose(meta["depth_voxels"], depths, atol=1e-12, rtol=0)
        and digest(valid) == row["guard"]["masks"]["valid"]
        and digest(quads) == row["guard"]["masks"]["quads"],
        "Field identity, depths or frozen masks differ",
    )
    a = images(folder, meta)
    xyz, err = verify_export(a, p, n, quads, valid, depths)
    require(
        meta["stack_sha256"] == digest(a["stack"])
        and meta["all_zero_valid_rays"] == int((valid & ~a["stack"].any(0)).sum()),
        "Different stack or all-zero ray count",
    )
    chunks = footprint(p, n, valid, depths, meta)
    grid = Path(meta["dense_grid"])
    require(grid.name == str(grid) and grid.suffix == ".tifxyz", "Invalid grid name")
    src = folder / grid
    header = read(src / "meta.json")
    require(
        header["format"] == "tifxyz"
        and header["uuid"] == grid.stem
        and header["scale"] == [1, 1]
        and np.array_equal(header["bbox"], [xyz[valid].min(0), xyz[valid].max(0)])
        and {k: pin(src / k) for k in FILES} == meta["dense_grid_files_sha256"],
        "Unexpected dense grid, scale, bounding box or UUID",
    )
    record = native(binary, src, xyz, valid)
    return {
        "field": name,
        "origin_rc": site["origin_rc"],
        "volume": spec["target"],
        "source_voxel_um": spec["voxel_um"],
        "plane10_offset_voxels": round(float(depths[10]), 12),
        "max_ray_error_voxels": err,
        "ct_chunks": chunks,
        "chunk_ledger_sha256": sha256(
            json.dumps(meta["chunk_sha256_zyx"], sort_keys=True).encode()
        ).hexdigest(),
        "rejected_quads": int((~quads).sum()),
        "arrays_sha256": {k: digest(v) for k, v in a.items()},
        **record,
    }


def report(binary, root):
    manifest = read(ROOT / "freeze.json")
    require(
        pin(ROOT / "freeze.json") == FREEZE
        and pin(ROOT / "plan.json") == manifest["results/rays/plan.json"]
        and pin(ROOT / "fields.json")
        == read(ROOT / "verification.json")["fields_sha256"],
        "Different December geometry plan or field results",
    )
    plan = read(ROOT / "plan.json")["grids"]
    sites = read(ROOT / "fields.json")["sites"]
    selected = choose(sites)
    require(len(selected) == 5 and len(sites) == 279, "Unexpected field roster")
    rows = {
        s: check(binary, root / s, name, plan, sites[name])
        for s, name in selected.items()
    }
    counts = [
        "vertices",
        "valid_vertices",
        "holes",
        "linear_integer_valid",
        "additional_integer_gaps",
        "cell_centers",
        "valid_cell_centers",
        "rejected_quads",
        "ct_chunks",
    ]
    return {
        "villa_source_commit": COMMIT,
        "pitch_villa_cpp_sha256": pin(Path(__file__).with_name("pitch_villa.cpp")),
        "selection": "Largest decline in nonpositive-corner cells per scroll, chosen after measurement",
        "plane10_offset_um": 1.1995,
        "fields": rows,
        "totals": {k: sum(r[k] for r in rows.values()) for k in counts},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--root",
        required=True,
        type=Path,
        help="Parent directory of five exported sample folders",
    )
    parser.add_argument(
        "--binary", type=Path, default=os.environ.get("PITCH_VILLA_BINARY")
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--verify", action="store_true", help="Compare with results/rays/villa.json"
    )
    mode.add_argument("--out", type=Path, help="New receipt path")
    args = parser.parse_args()
    if args.binary is None:
        parser.error("Set PITCH_VILLA_BINARY or provide --binary")
    result = report(args.binary, args.root)
    if args.verify:
        require(result == read(REPORT), "Different Villa receipt")
    else:
        with args.out.open("x", encoding="utf-8") as f:
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), file=f)
    print(result["totals"])
