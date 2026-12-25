"""Map three PHerc0841 fine UV grids to the 9.366 µm donor using revision 2."""

from __future__ import annotations

import argparse
import json
import os
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import numpy as np
import tifffile

import ct
from cross_geometry import _array, _Displacement
from mesh import FILES, load_grid, save_grid, valid_mask
from pitch_villa import COMMIT, check_map, interpolate, invoke, require

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results" / "eight"
SAMPLE = "PHerc0841"
FINE = "20260319124803"
DONOR = "20250821151531"
MOVING = FINE + "-2.403um-0.2m-77keV-masked.zarr"
FIXED = DONOR + "-9.366um-1.2m-113keV-masked.zarr"
WARP = f"{SAMPLE}/transforms/{FINE}-to-{DONOR}-r2/"
SOURCES = "46c2a7cddee1cf2fd8f72e5ac860f62f5d2eae522f612461088c50777b531e3b"
SEGMENTS = ("20260220213127", "20260220214732", "20260221022814")
SHAPES = dict(zip(SEGMENTS, [(823, 928), (904, 920), (733, 955)], strict=True))
CANVAS = {s: (h * 5, w * 5) for s, (h, w) in SHAPES.items()}
FINE_ZYX = (15121, 30469, 30469)
DONOR_ZYX = (19400, 7703, 7703)
SCALE = 0.2
TARGETS = {
    "20260220213127": "6b4c9d5644e33b5941573594176bef61215b44189e7711e6fa09cf09ec755df7",
    "20260220214732": "06996d3ff7e28b38de6d92f57b8df4a63680b12cf365d1d9fad66f8b996d4cb2",
    "20260221022814": "9836c50085012db1ccc606f6e648dd035ae5de8deb1b9a54646aa787a1886ee8",
}


def digest(a):
    return sha256(np.ascontiguousarray(a, dtype="<f4")).hexdigest()


def present(g):
    """Source geometry exists outside the scan. Only (-1,-1,-1) is missing."""
    require(
        g.ndim == 3 and g.shape[-1] == 3 and np.isfinite(g).all(), "Invalid XYZ raster"
    )
    ok = ~(g == -1).all(axis=-1)
    require(
        ((g[..., :2] >= 0).all(axis=-1) | ~ok).all(), "Partial sentinel or negative XY"
    )
    return ok


def inside(x, shape_zyx):
    return valid_mask(x) & (x < np.asarray(shape_zyx)[::-1]).all(axis=-1)


def source_safe(x, shape_zyx=FINE_ZYX):
    """Separate copy for fine-volume access. Never use this to calibrate the grid."""
    return np.where((present(x) & inside(x, shape_zyx))[..., None], x, -1).astype("<f4")


class EightRevision2:
    """Moving fine → fixed donor. The forward residual accepts signed fine Z."""

    def __init__(self, raw):
        require(
            raw["schema_version"] == "1.3.0" and raw["fixed_volume"] == FIXED,
            "Wrong revision or fixed scan",
        )
        d = raw["deformation"]
        require(
            d["model"] == "thin-plate-spline" and d["kernel"] == "-r",
            "Unexpected residual",
        )
        self.a = _array(raw["transformation_matrix"], (3, 4))
        require(np.linalg.det(self.a[:, :3]) > 0, "Reversed or singular mapping")
        inv = np.linalg.inv(self.a[:, :3])
        self.b = np.column_stack((inv, -inv @ self.a[:, 3]))
        self.forward = _Displacement(d)
        self.backward = _Displacement(d["inverse"])

    def _map(self, x, reverse):
        x = np.asarray(x)
        require(
            x.ndim == 2
            and x.shape[1] == 3
            and np.isfinite(x).all()
            and (x[:, :2] >= 0).all()
            and (not reverse or (x[:, 2] >= 0).all()),
            "Expected present XYZ points in the selected direction",
        )
        a, d = (self.b, self.backward) if reverse else (self.a, self.forward)
        result = np.empty(x.shape, float)
        for start in range(0, len(x), 512):
            part = slice(start, start + 512)
            u = x[part].astype(float)
            result[part] = u @ a[:, :3].T + a[:, 3] + d(u)
        require(np.isfinite(result).all(), "Nonfinite warp output")
        return result

    def __call__(self, x):
        return self._map(x, False)

    def inverse(self, x):
        return self._map(x, True)


def transfer(raw, warp, shape_zyx=DONOR_ZYX):
    """Preserve the exact hole mask. Fail on any out-of-range donor projection."""
    good = present(raw)
    q = warp(raw[good])
    require(
        q.shape == (int(good.sum()), 3)
        and inside(q, shape_zyx).all()
        and inside(q.astype("<f4"), shape_zyx).all(),
        "Outside donor volume",
    )
    grid = np.full(raw.shape, -1, dtype="<f4")
    grid[good] = q
    return grid


def pins():
    data = (ROOT / "grid_sources.json").read_bytes()
    require(sha256(data).hexdigest() == SOURCES, "Changed geometry manifest")
    return json.loads(data)


def read(key):
    return json.loads((ct.CACHE / key).read_bytes())


def inputs(fetch=False):
    require(type(fetch) is bool, "Pass a boolean fetch flag")
    manifest = pins()
    for key, pin in manifest.items():
        data = ct.fetch(key) if fetch else (ct.CACHE / key).read_bytes()
        require(sha256(data).hexdigest() == pin, "Changed input " + key)
    pair = read(WARP + "pair.json")
    require(
        pair["pair"] == f"{SAMPLE}-{FINE}-to-{DONOR}"
        and pair["coarse_side"] == "fixed"
        and Path(pair["moving"]["url"]).name == MOVING
        and Path(pair["fixed"]["url"]).name == FIXED
        and pair["moving"]["voxel_um"] == 2.403
        and pair["fixed"]["voxel_um"] == 9.366,
        "Unexpected calibration direction",
    )
    for volume, shape in ((MOVING, FINE_ZYX), (FIXED, DONOR_ZYX)):
        path = f"{SAMPLE}/volumes/{volume}"
        fast = path.removesuffix(".zarr") + "-fast-q1-c64-v0.3.2.vcd3d.zarr"
        require(
            read(path + "/0/.zarray")["shape"]
            == read(fast + "/0/zarr.json")["shape"]
            == list(shape),
            "Scan bounds changed",
        )
    return manifest, EightRevision2(read(WARP + "fit/transform.json"))


def meshes(segment, manifest):
    def one(ending):
        paths = [
            k
            for k in manifest
            if k.startswith(f"{SAMPLE}/segments/{segment}-") and k.endswith(ending)
        ]
        require(len(paths) == 1, "Ambiguous segment geometry")
        return paths[0]

    def grid(suffix, scale):
        folder = Path(one(f"/mesh/{segment}-on-" + suffix + ".tifxyz/meta.json")).parent
        g, meta = load_grid(ct.CACHE / folder)
        require(meta["scale"] == [scale, scale], "Different grid scale")
        return g

    a = grid(FINE + "-2.403um", float(np.float32(0.05)))
    require(a.shape == (*SHAPES[segment], 3), "Unexpected fine shape")
    for level, mult in [(0, 20), (2, 5)]:
        header = read(one(f"-volume-{FINE}.zarr/{level}/.zarray"))
        require(
            header["shape"] == [109, len(a) * mult, a.shape[1] * mult],
            "Different layer dimensions",
        )
    return (
        a,
        grid(DONOR + "-9.366um", 0.05),
        grid(FINE + "-2.403um-t2", 0.012828315182575274),
    )


def mapped(segment, manifest, warp):
    raw, coarse, t2 = meshes(segment, manifest)
    good = present(coarse)
    require(
        coarse.shape == t2.shape
        and np.array_equal(good, present(t2))
        and np.array_equal(warp.inverse(coarse[good]).astype("<f4"), t2[good]),
        "Coarse-to-fine t2 parity failed",
    )
    donor = transfer(raw, warp)
    require(digest(donor) == TARGETS[segment], "Mapped grid changed")
    return raw, donor, coarse, t2


def grids(fetch=False):
    """Return float32 donor XYZ rasters with the original sentinel holes."""
    manifest, warp = inputs(fetch)
    return {s: mapped(s, manifest, warp)[1] for s in SEGMENTS}


def fine_grids(fetch=False):
    """Return fine XYZ for source checks, masking every point outside the scan."""
    manifest, _ = inputs(fetch)
    return {s: source_safe(meshes(s, manifest)[0]) for s in SEGMENTS}


def grid_name(segment):
    require(segment in SEGMENTS, "Unknown segment")
    return f"{SAMPLE}-{segment}-on-{DONOR}.tifxyz"


def orientation(a, b):
    """Cosines of signed row × column normals at complete bilinear cell centers."""
    valid = present(a) & present(b)
    cells = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]

    def normals(p, mask):
        x, y, z, w = [
            g[mask].astype(float)
            for g in (p[:-1, :-1], p[:-1, 1:], p[1:, :-1], p[1:, 1:])
        ]
        v = np.cross(z - x + w - y, y - x + w - z)
        length = np.linalg.norm(v, axis=1)
        require((length > 0).all(), "Degenerate cell center")
        return v / length[:, None]

    values = []
    for i in range(0, len(cells), 64):
        mask = cells[i : i + 64]
        left = normals(a[i : i + 65], mask)
        right = normals(b[i : i + 65], mask)
        values.append((left * right).sum(axis=1))
    cosine = np.concatenate(values)
    require(len(cosine) > 0, "No complete cells")
    return {
        "cells": len(cosine),
        "nonpositive": int((cosine <= 0).sum()),
        "minimum_cosine": round(float(cosine.min()), 9),
    }


def summary(segment, warp, raw, donor, coarse, t2):
    keep = present(raw)
    off = keep & ~inside(raw, FINE_ZYX)
    require(
        np.array_equal(keep, valid_mask(donor))
        and np.array_equal(off, keep & (raw[..., 2] < 0)),
        "Unexpected hole or source exclusion",
    )
    pts = donor[keep]
    residual = np.linalg.norm(warp.inverse(pts) - raw[keep], axis=1)
    direction = orientation(raw, donor)
    require(direction["nonpositive"] == 0, "Cell direction disagreement")
    return {
        "folder": grid_name(segment),
        "shape_rc": list(SHAPES[segment]),
        "canvas_rc": list(CANVAS[segment]),
        "scale": [SCALE, SCALE],
        "valid": len(pts),
        "holes": int((~keep).sum()),
        "bbox": [pts.min(0).tolist(), pts.max(0).tolist()],
        "source_xyz_sha256": digest(raw),
        "xyz_sha256": digest(donor),
        "hole_mask_sha256": sha256(np.ascontiguousarray(~keep)).hexdigest(),
        "outside_fine": int(off.sum()),
        "outside_fine_file": f"flags/{segment}-outside-fine.tif",
        "t2_shape_rc": list(t2.shape[:2]),
        "t2_exact_vertices": int(present(coarse).sum()),
        "t2_signed_z": int((present(t2) & (t2[..., 2] < 0)).sum()),
        "roundtrip_fine_voxels_p50_p95_max": np.percentile(residual, [50, 95, 100])
        .round(8)
        .tolist(),
        "orientation": direction,
    }, off


def native(binary, folder, grid):
    mask = valid_mask(grid)
    cells = mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:] & mask[1:, 1:]
    candidates = np.argwhere(cells)
    extent = np.array(mask.shape) * 5
    requests = []
    for i in range(1, 10, 2):
        rc = candidates[len(candidates) * i // 10]
        start = np.clip(rc * 5 - 24, 0, extent - 49)
        requests.append((start.tolist(), None, [49, 49]))
        requests.append((((start + 0.5) / 5).tolist(), [SCALE] * 2, [49, 49]))
    requests.append(((extent - 49).tolist(), None, [49, 49]))
    header, xyz, valid, maps = invoke(binary, folder, requests, vertices=True)
    require(
        header["shape_rc"] == list(mask.shape)
        and header["full_shape_rc"] == extent.tolist()
        and header["scale_rc"] == [SCALE] * 2
        and header["uuid"] == folder.stem
        and np.array_equal(valid, mask)
        and np.array_equal(xyz, grid),
        "Villa donor grid mismatch",
    )
    errors = []
    for result, (start, step, shape) in zip(maps, requests, strict=True):
        origin = np.multiply(start, SCALE) if step is None else start
        errors.append(check_map(result, interpolate(grid, origin, [SCALE] * 2, shape)))
    return {
        "villa_commit": COMMIT,
        "windows": len(requests),
        "queries": sum(a.shape[0] * a.shape[1] for a in maps),
        "missing": sum(int(np.isnan(a[..., 0]).sum()) for a in maps),
        "max_error_voxels": round(max(errors), 8),
        "median_pitch_rc_um": np.round(
            np.array(header["median_edge_rc_voxels"]) * 9.366 * SCALE, 7
        ).tolist(),
    }


NOTE = """PHerc0841 | Three pooled-UV surfaces on volume 20250821151531

Each .tifxyz folder is a separate surface on the 9.366 micrometer scan.
These derivatives preserve the independent 2.403 micrometer surfaces'
UV coordinates and apply the published forward revision 2 calibration.
The input and output grids use level-zero voxel XYZ in their own scans.
Holes are (-1,-1,-1). Each control interval covers five output pixels.
For centered sampling use (global row or column index + 0.5) / 5.
The nominal raster pitch is 9.612 micrometers. Local stretch varies.

The matching flags/*-outside-fine.tif uses 255 at extrapolated controls
whose fine Z lies outside the fine scan. It is on the control lattice.
Avoid fine CT queries there. To exclude extrapolation, omit any cell
with a flagged corner. Verify local sheet correspondence before use.

Derived from Vesuvius Challenge CT Scans of Herculaneum Papyri,
Angelotti et al., and the segmentation and registration contributors.
Source https://scrollprize.org/data
Keep DATA.md and the manifest. Data and derivatives are CC BY-NC 4.0.
"""


def flag_bytes(off):
    buf = BytesIO()
    tifffile.imwrite(
        buf,
        off.astype("u1") * 255,
        metadata=None,
        software=False,
        compression="deflate",
    )
    raw = buf.getvalue()
    require(
        np.array_equal(tifffile.imread(BytesIO(raw)), off * 255), "Flag TIFF differs"
    )
    return raw


def pack(path, contents, report):
    files = {
        **contents,
        "DATA.md": (HERE / "DATA.md").read_bytes(),
        "README.txt": NOTE.encode(),
    }
    manifest = {
        "geometry": report,
        "sources": pins(),
        "public_root": ct.BASE,
        "sha256": {k: sha256(v).hexdigest() for k, v in files.items()},
    }
    files["manifest.json"] = (
        json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    with ZipFile(path, "x") as z:
        for name, raw in sorted(files.items()):
            member = ZipInfo(name, (2026, 12, 25, 0, 0, 0))
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            member.compress_type = ZIP_STORED
            z.writestr(member, raw)
    with ZipFile(path) as z:
        require(
            z.namelist() == sorted(files)
            and all(z.read(k) == v for k, v in files.items()),
            "Archive changed",
        )
    return {
        "bytes": path.stat().st_size,
        "sha256": sha256(path.read_bytes()).hexdigest(),
    }


def build(folder, binary=None, fetch=False):
    manifest, warp = inputs(fetch)
    report = {
        "sample": SAMPLE,
        "fine": FINE,
        "donor": DONOR,
        "donor_voxel_um": 9.366,
        "nominal_pitch_um": 9.612,
        "control_rc": "(global_rc + 0.5) / 5",
        "grid_sources_sha256": SOURCES,
        "segments": {},
    }
    checks = {}
    contents = {}
    with TemporaryDirectory() as tmp:
        for s in SEGMENTS:
            raw, grid, coarse, t2 = mapped(s, manifest, warp)
            rec, off = summary(s, warp, raw, grid, coarse, t2)
            report["segments"][s] = rec
            dst = Path(tmp) / rec["folder"]
            save_grid(
                dst,
                grid,
                {"type": "seg", "format": "tifxyz", "scale": rec["scale"]},
                rec,
            )
            for name in FILES:
                contents[dst.name + "/" + name] = (dst / name).read_bytes()
            contents[rec["outside_fine_file"]] = flag_bytes(off)
            if binary:
                checks[s] = native(binary, dst, grid)
                path = next(
                    k
                    for k in manifest
                    if k.endswith(f"/{s}-on-{FINE}-2.403um.tifxyz/meta.json")
                )
                _, xyz, valid, _ = invoke(
                    binary, ct.CACHE / Path(path).parent, [], vertices=True
                )
                require(
                    np.array_equal(valid, valid_mask(source_safe(raw)))
                    and np.array_equal(xyz[valid], raw[valid]),
                    "Villa source mask mismatch",
                )
                checks[s]["fine_excluded_negative_z"] = int(
                    (present(raw) & ~valid).sum()
                )
    report["archive"] = pack(folder / "grids.zip", contents, report)
    if binary:
        report["native"] = checks
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Cache missing public geometry and headers only",
    )
    p.add_argument("--binary", type=Path, default=os.environ.get("PITCH_VILLA_BINARY"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--out",
        type=Path,
        help="Write grids.zip and geometry.json into a new directory",
    )
    mode.add_argument(
        "--verify", action="store_true", help="Rebuild and check the release (default)"
    )
    args = p.parse_args()
    try:
        if args.out:
            args.out.mkdir(parents=True, exist_ok=False)
            result = build(args.out, args.binary, args.fetch)
            with (args.out / "geometry.json").open("x") as f:
                print(
                    json.dumps(result, sort_keys=True, indent=2, allow_nan=False),
                    file=f,
                )
        else:
            with TemporaryDirectory() as tmp:
                result = build(Path(tmp), args.binary, args.fetch)
            expected = json.loads((ROOT / "geometry.json").read_bytes())
            if not args.binary:
                expected.pop("native", None)
            require(
                expected == result
                and sha256((ROOT / "grids.zip").read_bytes()).hexdigest()
                == result["archive"]["sha256"],
                "Different geometry or ZIP",
            )
        print(
            "Verified",
            len(SEGMENTS),
            "grids, native reader",
            bool(args.binary),
            result["archive"]["sha256"],
        )
    except (OSError, KeyError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
