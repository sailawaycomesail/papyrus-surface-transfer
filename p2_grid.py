"""Place PHerc0500P2’s fine surface in both other scans without changing its lattice."""

from __future__ import annotations

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import numpy as np
import requests
from cross_geometry import Revision2, _array, _Displacement
from mesh import load_grid, save_grid

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results" / "p2"
PUBLIC = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
SAMPLE = "PHerc0500P2"
SEGMENT = "20250825181859--1"
FINE, MID, COARSE = "20250526151718", "20250528085330", "20250820143440"
IDS = {"fine": FINE, "mid": MID, "coarse": COARSE}
PITCH = {"fine": 2.215, "mid": 4.317, "coarse": 9.362}
SHAPES = {
    "fine": (28096, 18209, 18209),
    "mid": (15838, 9423, 9423),
    "coarse": (7057, 4196, 4196),
}
VOLUMES = {
    "fine": FINE + "-2.215um-0.4m-111keV-masked.zarr",
    "mid": MID + "-4.317um-1.2m-111keV-masked.zarr",
    "coarse": COARSE + "-9.362um-1.2m-113keV-masked.zarr",
}
SHAPE = (1238, 694)
CANVAS = (6190, 3470)
SCALE = 0.2
MESH = f"{SAMPLE}/segments/{SEGMENT}/mesh/20250825181859-on-"
SOURCES = "5448013354a45de80e88c03746d056825c4c9dfc6eaa0c871a82589cf275032d"


GRID_HASHES = {
    "fine": "3a5ec93950e53505aff4ef9ca7862872fc81efa2c11172e0f58b27d6a62b38a7",
    "mid": "0b78bb96e386b856e7535943b876da375311413164939dbe3fd246ee2333c088",
    "coarse": "71d97e17e3e8cdf352d21dfc9af3a875b1b4a7ad29e7b0ec6a3607dc32206369",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(a):
    return sha256(np.ascontiguousarray(a, dtype="<f4")).hexdigest()


def present(g):
    """A hole is exactly (-1, -1, -1). These surfaces have nonnegative XYZ elsewhere."""
    g = np.asarray(g)
    require(
        g.ndim == 3 and g.shape[-1] == 3 and np.isfinite(g).all(), "Invalid XYZ raster"
    )
    valid = ~(g == -1).all(axis=-1)
    require(
        np.all((g >= 0).all(axis=-1) | ~valid),
        "Partial sentinel or negative coordinate",
    )
    return valid


def inside(points, shape_zyx):
    return (points >= 0).all(axis=-1) & (points < np.asarray(shape_zyx)[::-1]).all(
        axis=-1
    )


def mesh_name(key, t2=False):
    return MESH + f"{IDS[key]}-{PITCH[key]}um" + ("-t2" if t2 else "") + ".tifxyz"


def transform_name(moving, fixed):
    return f"{SAMPLE}/transforms/{IDS[moving]}-to-{IDS[fixed]}-r2"


def pins():
    raw = (ROOT / "grid_sources.json").read_bytes()
    require(sha256(raw).hexdigest() == SOURCES, "Changed geometry manifest")
    return json.loads(raw)


def inputs(directory=None, fetch=False):
    """Fetch only specifically pinned geometry and calibration files when requested."""
    require(type(fetch) is bool, "Expected a boolean fetch flag")
    folder = (
        Path(directory)
        if directory is not None
        else Path(os.environ.get("P2_GRID_CACHE", HERE / "cache"))
    )
    for key, expected in pins().items():
        path = folder / key
        if fetch and not path.exists():
            with requests.get(
                PUBLIC + key, timeout=(8, 40), allow_redirects=False
            ) as r:
                r.raise_for_status()
                require(
                    r.status_code == 200 and sha256(r.content).hexdigest() == expected,
                    "Changed remote input " + key,
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as f:
                    f.write(r.content)
        require(
            sha256(path.read_bytes()).hexdigest() == expected, "Changed geometry " + key
        )
    return folder


class Calibration(Revision2):
    """Use the batched forward and separately fitted inverse spline in absolute XYZ."""

    def __init__(self, folder, moving, fixed):
        base = folder / transform_name(moving, fixed)
        pair = json.loads((base / "pair.json").read_bytes())
        require(
            pair["pair"] == f"{SAMPLE}-{IDS[moving]}-to-{IDS[fixed]}",
            "Wrong calibration pair",
        )
        for side, level in (("moving", moving), ("fixed", fixed)):
            require(
                Path(pair[side]["url"]).name == VOLUMES[level]
                and pair[side]["voxel_um"] == PITCH[level],
                "Unexpected volume or voxel size",
            )
        raw = json.loads((base / "fit/transform.json").read_bytes())
        require(
            raw["schema_version"] == "1.3.0" and raw["fixed_volume"] == VOLUMES[fixed],
            "Wrong fixed volume",
        )
        d = raw["deformation"]
        require(
            d["model"] == "thin-plate-spline" and d["kernel"] == "-r",
            "Unsupported calibration",
        )
        self.batch = 2048
        self.matrix = _array(raw["transformation_matrix"], (3, 4))
        require(np.linalg.det(self.matrix[:, :3]) > 0, "Singular or reversing affine")
        inv = np.linalg.inv(self.matrix[:, :3])
        self._reverse = np.column_stack((inv, -inv @ self.matrix[:, 3]))
        self._forward_field = _Displacement(d)
        self._reverse_field = _Displacement(d["inverse"])

    def __call__(self, moving_xyz):
        """Map valid level-zero moving XYZ to level-zero fixed XYZ."""
        return super().__call__(moving_xyz)

    def inverse(self, fixed_xyz):
        """Apply the separately fitted fixed-to-moving residual."""
        return super().inverse(fixed_xyz)


def source(folder, key="fine", t2=False):
    g, m = load_grid(folder / mesh_name(key, t2))
    expected = (
        (318, 178)
        if t2
        else {"fine": SHAPE, "mid": (636, 356), "coarse": (294, 165)}[key]
    )
    scale = (
        {"fine": 0.012827194811211489, "coarse": 0.05421589066481353}[key]
        if t2
        else float(np.float32(0.05))
    )
    require(
        g.shape == (*expected, 3) and m["scale"] == [scale] * 2, "Unexpected geometry"
    )
    require(inside(g[present(g)], SHAPES[key]).all(), "Off-scan input geometry")
    return g


def transfer(grid, mapper, shape_zyx):
    good = present(grid)
    out = np.full(grid.shape, -1, dtype="<f4")
    q = mapper(grid[good])
    require(
        q.shape == (int(good.sum()), 3)
        and inside(q, shape_zyx).all()
        and inside(q.astype("<f4"), shape_zyx).all(),
        "Outside target scan",
    )
    out[good] = q
    return out


def _mapped(folder):
    first = Calibration(folder, "mid", "fine")
    second = Calibration(folder, "fine", "coarse")
    fine = source(folder)
    mid = transfer(fine, first.inverse, SHAPES["mid"])
    coarse = transfer(fine, second, SHAPES["coarse"])
    out = {"fine": fine, "mid": mid, "coarse": coarse}
    require(
        {key: digest(grid) for key, grid in out.items()} == GRID_HASHES,
        "Different mapped geometry",
    )
    return out, first, second


def grids(directory=None, fetch=False):
    """Return fine, mid and coarse float32 XYZ on the original fine control grid."""
    return _mapped(inputs(directory, fetch))[0]


def roundtrip(points, original):
    errors = np.linalg.norm(points - original, axis=1)
    require(np.isfinite(errors).all() and len(errors) > 0, "Invalid residuals")
    return {
        "count": len(errors),
        "median": round(float(np.median(errors)), 8),
        "p95": round(float(np.quantile(errors, 0.95)), 8),
        "max": round(float(np.max(errors)), 8),
    }


def cells_of(mask):
    return mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:] & mask[1:, 1:]


def orientation(fine, target, linear):
    """Check cell-center signs in the target frame after the proper affine rotation."""
    require(
        np.shape(linear) == (3, 3) and np.linalg.det(linear) > 0,
        "Expected an orientation-preserving 3D map",
    )
    valid = present(fine)
    require(np.array_equal(valid, present(target)), "Different masks")
    cells = cells_of(valid)
    normal_map = np.linalg.inv(linear)

    def normals(tile, ok):
        a, b, c, d = [
            p[ok].astype(float)
            for p in (tile[:-1, :-1], tile[:-1, 1:], tile[1:, :-1], tile[1:, 1:])
        ]
        return np.cross((c - a) + (d - b), (b - a) + (d - c))

    def unit(n):
        length = np.linalg.norm(n, axis=1)
        require((length > 0).all(), "Degenerate control cell")
        return n / length[:, None]

    comparison = []
    for i in range(0, len(cells), 64):
        ok = cells[i : i + 64]
        source_n = normals(fine[i : i + 65], ok)
        actual = unit(normals(target[i : i + 65], ok))
        # Normal covectors transform by A^{-T}. Here each is a row vector.
        expected = unit(source_n @ normal_map)
        comparison.append((expected * actual).sum(axis=1))
    cosine = np.concatenate(comparison)
    require(len(cosine) > 0, "No complete cells")
    return {
        "cells": len(cosine),
        "minimum_cosine": round(float(cosine.min()), 9),
        "nonpositive": int((cosine <= 0).sum()),
    }


def grid_name(key):
    require(key in ("mid", "coarse"), "Use mid or coarse")
    return f"{SAMPLE}-{SEGMENT}-fine-on-{IDS[key]}.tifxyz"


def bbox(grid):
    points = grid[present(grid)]
    return [points.min(axis=0).tolist(), points.max(axis=0).tolist()]


def distances(grid, pitch):
    ok = present(grid)
    out = []
    for axis in range(2):
        keep = ok[1:] & ok[:-1] if axis == 0 else ok[:, 1:] & ok[:, :-1]
        edge = np.diff(grid.astype(float), axis=axis)
        lengths = np.linalg.norm(edge[keep], axis=1) * pitch * SCALE
        out.append(np.quantile(lengths, [0.025, 0.5, 0.975]).round(7).tolist())
    return out


def audit(folder, grids_, to_fine, to_coarse):
    fine = grids_["fine"]
    valid = present(fine)
    # These two smaller witness meshes share a lattice with each other.
    a = source(folder, "fine", t2=True)
    b = source(folder, "coarse", t2=True)
    shared = present(a)
    require(np.array_equal(shared, present(b)), "Different t2 hole masks")
    witness = roundtrip(to_coarse(a[shared]), b[shared])
    require(witness["max"] < 0.001, "Unexpected t2 discrepancy")
    # The original intermediate and coarse meshes are distinct surfaces in UV.
    # Exercise each at its own vertices and never substitute it for the fine grid.
    mid = source(folder, "mid")
    p = mid[present(mid)]
    mid_check = roundtrip(to_fine.inverse(to_fine(p).astype("<f4")), p)
    coarse = source(folder, "coarse")
    q = coarse[present(coarse)]
    coarse_check = roundtrip(to_coarse(to_coarse.inverse(q).astype("<f4")), q)
    result = {
        "sample": SAMPLE,
        "segment": SEGMENT,
        "fine_volume": FINE,
        "source_mesh": mesh_name("fine"),
        "source_grid_sha256": digest(fine),
        "shape_rc": list(SHAPE),
        "pooled_shape_rc": list(CANVAS),
        "scale_xy": [SCALE] * 2,
        "valid": int(valid.sum()),
        "holes": int((~valid).sum()),
        "t2_fine_to_coarse_in_coarse_voxels": witness,
        "native_mid_round_trip_in_mid_voxels": mid_check,
        "native_coarse_round_trip_in_coarse_voxels": coarse_check,
        "targets": {},
    }
    for key, reverse, linear in [
        ("mid", to_fine, np.linalg.inv(to_fine.matrix[:, :3])),
        ("coarse", to_coarse.inverse, to_coarse.matrix[:, :3]),
    ]:
        grid = grids_[key]
        same = orientation(fine, grid, linear)
        residual = roundtrip(reverse(grid[valid]), fine[valid])
        require(
            same["nonpositive"] == 0 and residual["max"] < 0.02,
            "Unexpected orientation or reverse error",
        )
        result["targets"][key] = {
            "mesh": grid_name(key),
            "volume": IDS[key],
            "voxel_um": PITCH[key],
            "direction": "inverse of mid-to-fine r2"
            if key == "mid"
            else "forward fine-to-coarse r2",
            "xyz_sha256": digest(grid),
            "bbox_xyz": bbox(grid),
            "pitch_rc_p025_p50_p975_um": distances(grid, PITCH[key]),
            "affine_transported_cell_centers": same,
            "round_trip_in_fine_voxels": residual,
        }
    return result


def native(binary, folder, grid):
    """Read all vertices and exercise full-raster and explicitly centered UV windows."""
    from pitch_villa import COMMIT, check_map, interpolate, invoke

    ok = present(grid)
    cells = np.argwhere(cells_of(ok))
    queries = []
    for i in range(1, 10, 2):
        p = cells[len(cells) * i // 10]
        corner = np.clip(5 * p - 24, 0, np.array(CANVAS) - 49)
        queries.extend(
            [
                (corner.tolist(), None, [49, 49]),
                (((corner + 0.5) / 5).tolist(), [SCALE] * 2, [49, 49]),
            ]
        )
    queries.append(((np.asarray(CANVAS) - 49).tolist(), None, [49, 49]))
    meta, raw, mask, maps = invoke(binary, folder, queries, vertices=True)
    require(
        meta["uuid"] == folder.stem
        and meta["scale_rc"] == [SCALE] * 2
        and meta["full_shape_rc"] == list(CANVAS)
        and meta["shape_rc"] == list(SHAPE)
        and np.array_equal(mask, ok)
        and np.array_equal(raw, grid),
        "Native TIFXYZ readback mismatch",
    )
    errors = []
    for m, (origin, step, shape) in zip(maps, queries, strict=True):
        start = np.multiply(origin, SCALE) if step is None else origin
        errors.append(check_map(m, interpolate(grid, start, [SCALE] * 2, shape)))
    return {
        "villa": COMMIT,
        "vertices": int(mask.size),
        "queries": len(maps) * 49**2,
        "missing": sum(int(np.isnan(m[..., 0]).sum()) for m in maps),
        "max_xyz_error_voxels": round(max(errors), 8),
    }


NOTE = """PHerc0500P2 | segment 20250825181859--1

Choose the TIFXYZ directory whose name ends with the destination volume ID.
20250528085330 = 4.317 um, mid. 20250820143440 = 9.362 um, coarse.
Load the entire directory in a compatible reader. Keep each set of files together.

These are derived from the independent 2.215 um TIFXYZ on volume 20250526151718.
All 1238 rows by 694 columns of the fine control lattice retain their original
indices. Each control stores absolute XYZ in level-zero destination voxels.
The missing sentinel is (-1,-1,-1). Do not interpolate across incomplete cells.
A complete quad requires all four vertices. Check scan limits before sampling.

Both grids share the fine scan's 6190 x 3470 pooled canvas. Scale [0.2,0.2]
assigns five output pixels per control interval. For pooled zero-based row
and column i,j, sample the grid at ((i+0.5)/5,(j+0.5)/5). The integer-index
fullRaster starts half a pixel earlier on each axis. The nominal pooled pitch
is 8.860 um. Actual distances vary with the surface. Mid and coarse scans'
own native segment rasters have different UV addresses.

The mid mapping uses the published inverse of mid-to-fine revision 2.
The coarse mapping uses the published forward fine-to-coarse revision 2.
Each affine already accounts for the change in voxel size. The two target
coordinate systems are rotated differently. Compare normals after transport.

manifest.json records geometry checks, URLs (public_root plus a source key)
and SHA-256 digests. Geometric consistency cannot establish scan alignment,
support along offset rays, the correct sheet, or ink. No CT or labels included.
Keep DATA.md and these change notes with derived results.
"""

CREDIT = """# Data and changes

The [Vesuvius Challenge](https://scrollprize.org/data) and its contributors
published the PHerc0500P2 meshes and revision 2 calibrations listed in the
manifest. The derived surfaces apply those calibrations to the independent
fine control grid and assign a shared pooled UV scale. All data and these
derivatives are subject to [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes
Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling,
Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales.
*Vesuvius Challenge – CT Scans of Herculaneum Papyri.* Vesuvius Challenge.

[Dataset citation and terms](https://scrollprize.org/data#how-to-cite).
OpenAI Codex agents generated and checked this independent research.
The data providers have not reviewed or endorsed these derivatives.
"""


def encoded(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def write_archive(archive, contents, geometry):
    files = {**contents, "README.txt": NOTE.encode(), "DATA.md": CREDIT.encode()}
    desc = {
        "geometry": geometry,
        "public_root": PUBLIC,
        "sources": pins(),
        "sha256": {name: sha256(raw).hexdigest() for name, raw in files.items()},
    }
    files["manifest.json"] = encoded(desc)
    with ZipFile(archive, "x") as z:
        for name, raw in sorted(files.items()):
            m = ZipInfo(name, (2026, 12, 26, 0, 0, 0))
            m.create_system = 3
            m.external_attr = 0o100644 << 16
            m.compress_type = ZIP_STORED
            z.writestr(m, raw)


def verify_archive(archive, grids_, geometry, binary=None):
    """Validate exact membership and read the packed files back before use."""
    members = ("meta.json", "x.tif", "y.tif", "z.tif")
    want = {f"{grid_name(k)}/{file}" for k in ("mid", "coarse") for file in members}
    want.update(("DATA.md", "README.txt", "manifest.json"))
    records = {}
    with TemporaryDirectory() as d, ZipFile(archive) as z:
        require(z.namelist() == sorted(want), "Unexpected ZIP contents")
        files = {n: z.read(n) for n in want}
        manifest = json.loads(files.pop("manifest.json"))
        require(
            files["DATA.md"] == CREDIT.encode()
            and files["README.txt"] == NOTE.encode()
            and manifest
            == {
                "geometry": geometry,
                "sources": pins(),
                "public_root": PUBLIC,
                "sha256": {n: sha256(data).hexdigest() for n, data in files.items()},
            },
            "Archive manifest mismatch",
        )
        for key in ("mid", "coarse"):
            out = Path(d) / grid_name(key)
            out.mkdir()
            for name in members:
                (out / name).write_bytes(files[f"{out.name}/{name}"])
            a, m = load_grid(out)
            require(
                m == metadata(key, grids_[key]) and np.array_equal(a, grids_[key]),
                "Packed geometry mismatch",
            )
            if binary:
                records[key] = native(binary, out, a)
    return records


def metadata(key, grid):
    return {
        "format": "tifxyz",
        "type": "seg",
        "scale": [SCALE] * 2,
        "uuid": Path(grid_name(key)).stem,
        "bbox": bbox(grid),
    }


def build(folder, directory=None, fetch=False, binary=None, verify=False):
    cache = inputs(directory, fetch)
    g, first, second = _mapped(cache)
    report = audit(cache, g, first, second)
    folder = Path(folder)
    path = folder / "grids.zip"
    result = folder / "grids.json"
    native_result = folder / "grid_villa.json"
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
        require(
            not any(x.exists() for x in (path, result, native_result)),
            "Use an empty output directory",
        )
        contents = {}
        with TemporaryDirectory() as d:
            for key in ("mid", "coarse"):
                dest = Path(d) / grid_name(key)
                info = metadata(key, g[key])
                save_grid(dest, g[key], info, info)
                for item in dest.iterdir():
                    contents[f"{dest.name}/{item.name}"] = item.read_bytes()
        write_archive(path, contents, report)
    tests = verify_archive(path, g, report, binary)
    checks = {
        "archive_sha256": sha256(path.read_bytes()).hexdigest(),
        "archive_bytes": path.stat().st_size,
        "geometry": report,
    }
    for file, data in [(result, checks), (native_result, tests)]:
        if not data:
            continue
        if verify:
            require(
                json.loads(file.read_bytes()) == data, "Different receipt " + file.name
            )
        else:
            with file.open("xb") as f:
                f.write(encoded(data))
    return checks, tests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, help="Directory holding pinned source objects"
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Allow fetching the 24 geometry and calibration files",
    )
    parser.add_argument(
        "--reader", type=Path, help="Optional pitch_villa binary for native readback"
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT, help="Folder for grids.zip and receipts"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Check an existing release instead of creating it",
    )
    args = parser.parse_args()
    check, tests = build(args.out, args.cache, args.fetch, args.reader, args.verify)
    print(
        check["archive_sha256"], "valid controls per grid", check["geometry"]["valid"]
    )
    if tests:
        print(tests)


if __name__ == "__main__":
    main()
