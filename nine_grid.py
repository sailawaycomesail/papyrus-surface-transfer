"""Keep the PHerc0009B source UV lattice and map its vertices into December CT."""

from __future__ import annotations

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import numpy as np

import ct
from cross_geometry import Revision2, _array, _Displacement
from mesh import FILES, load_grid, save_grid, valid_mask
from pitch_villa import COMMIT, check_map, interpolate, invoke, require
from refine import fit

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results" / "nine"
SAMPLE = "PHerc0009B"
SEGMENT = "20250919125754"
FINE = "20250820154339"
PREVIOUS = "20250521125136"
TARGET = "20261223152530"
SHAPE = (1268, 1026)
EXTENT = (6340, 5130)
SCALE = 0.2
GRID_NAME = f"{SAMPLE}-{SEGMENT}-on-{TARGET}.tifxyz"
SOURCES = "b708cb253b5ddf0869f6917951dc8b95abb6485285ee9d81d09207e845bbe75d"
REGISTRATION = "3aa14c8cfe7e3b73a7f688cfd2383493896edcf0bfc4fef1b7c894209e27a30b"
BASE = f"{SAMPLE}/segments/{SEGMENT}-auto_grown_20250919055754487_inp_hr/mesh/{SEGMENT}-on-"
ORIGINAL = BASE + FINE + "-2.401um.tifxyz/"
COARSE = BASE + PREVIOUS + "-8.64um.tifxyz/"
T2 = BASE + FINE + "-2.401um-t2.tifxyz/"
WARP = f"{SAMPLE}/transforms/{PREVIOUS}-to-{FINE}-r2/"
FIXED = FINE + "-2.401um-0.3m-77keV-masked.zarr"
MOVING = PREVIOUS + "-8.640um-1.2m-116keV-masked.zarr"


def checked(path, expected):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, "Changed input " + path.name)
    return json.loads(data)


class NineRevision2(Revision2):
    """Historical coarse moving XYZ to fine fixed XYZ, with a separate inverse."""

    def __init__(self, raw):
        self.batch = 2048
        require(
            raw["fixed_volume"] == FIXED and raw["schema_version"] == "1.3.0",
            "Wrong fine volume or calibration schema",
        )
        d = raw["deformation"]
        require(
            d["model"] == "thin-plate-spline" and d["kernel"] == "-r",
            "Unexpected residual model",
        )
        self.matrix = _array(raw["transformation_matrix"], (3, 4))
        require(
            np.linalg.det(self.matrix[:, :3]) > 0, "Reversed or singular calibration"
        )
        inv = np.linalg.inv(self.matrix[:, :3])
        self._reverse = np.column_stack((inv, -inv @ self.matrix[:, 3]))
        self._forward_field = _Displacement(d)
        self._reverse_field = _Displacement(d["inverse"])

    def __call__(self, xyz):
        """Map from 8.64 µm historical to 2.401 µm fine voxel coordinates."""
        return super().__call__(xyz)

    def inverse(self, xyz):
        """Map from 2.401 µm fine to 8.64 µm historical voxel coordinates."""
        return super().inverse(xyz)


def _mesh(path, shape, scale):
    g, m = load_grid(ct.CACHE / path)
    require(
        g.shape == (*shape, 3)
        and m["scale"] == [scale] * 2
        and (g[~valid_mask(g)] == -1).all(),
        "Unexpected mesh, scale or hole encoding",
    )
    return g


def inputs(fetch=False):
    """Verify all source bytes, registration direction and the historical t2."""
    require(type(fetch) is bool, "Use a boolean fetch option")
    pins = checked(ROOT / "sources.json", SOURCES)
    for key, pin in pins.items():
        raw = ct.fetch(key) if fetch else (ct.CACHE / key).read_bytes()
        require(sha256(raw).hexdigest() == pin, "Changed public geometry " + key)
    pair = json.loads((ct.CACHE / WARP / "pair.json").read_bytes())
    require(
        pair["pair"] == f"{SAMPLE}-{PREVIOUS}-to-{FINE}"
        and pair["coarse_side"] == "moving"
        and Path(pair["fixed"]["url"]).name == FIXED
        and Path(pair["moving"]["url"]).name == MOVING
        and pair["fixed"]["voxel_um"] == 2.401
        and pair["moving"]["voxel_um"] == 8.64,
        "Wrong revision 2 pair or direction",
    )
    warp = NineRevision2(
        json.loads((ct.CACHE / WARP / "fit/transform.json").read_bytes())
    )
    old = _mesh(COARSE, (352, 285), 0.05)
    t2 = _mesh(T2, (352, 285), 0.013894675925925925)
    good = valid_mask(old)
    require(
        np.array_equal(good, valid_mask(t2))
        and int(good.sum()) == 87961
        and np.array_equal(warp(old[good]).astype("f4"), t2[good]),
        "Historical t2 parity failed",
    )
    g = _mesh(ORIGINAL, SHAPE, float(np.float32(0.05)))
    require(valid_mask(g).sum() == 1132176, "Wrong independent fine mesh")
    reg = checked(ROOT.parent / (SAMPLE + ".json"), REGISTRATION)
    require(
        reg["old_id"] == PREVIOUS
        and reg["new_id"] == TARGET
        and all(x["split"] == "train" for x in reg["points"] if x["used_for_fit"]),
        "Unexpected December training points",
    )
    return g, warp, reg


def move(g, transform, shape_zyx):
    """Evaluate valid vertices only and replace out-of-bounds results with holes."""
    good = valid_mask(g)
    out = np.full(g.shape, -1, dtype=np.float32)
    if good.any():
        q = np.asarray(transform(g[good].astype(float)), dtype=float)
        require(q.shape == (int(good.sum()), 3), "Unexpected mapping shape")
        ext = np.asarray(shape_zyx)[::-1]
        keep = valid_mask(q) & (q < ext).all(axis=1)
        pts = q[keep].astype(np.float32)
        keep[keep] = (pts < ext).all(axis=1)
        good[good] = keep
        out[good] = q[keep].astype(np.float32)
    return out


def _axial(reg):
    pairs = [p for p in reg["points"] if p["used_for_fit"]]
    x, y = [
        np.array([p[k + "_xyz"] for p in pairs], dtype=float) for k in ("old", "new")
    ]
    a, b = np.linalg.lstsq(
        np.column_stack((x[:, 2], np.ones(len(x)))), y[:, 2], rcond=None
    )[0]
    xy = (y[:, :2] - x[:, :2]).mean(0)
    return lambda p: np.column_stack((p[:, :2] + xy, p[:, 2] * a + b))


def _build(fine, warp, reg):
    previous = move(fine, warp.inverse, reg["source_shape_zyx"])
    return {
        "fine": fine,
        "previous": previous,
        "axial": move(previous, _axial(reg), reg["target_shape_zyx"]),
        "smooth": move(previous, fit(reg), reg["target_shape_zyx"]),
    }


def grids(fetch=False):
    """Return unmodified fine, historical, axial and smooth float32 XYZ lattices."""
    return _build(*inputs(fetch))


def digest(a):
    return sha256(np.ascontiguousarray(a, dtype="<f4")).hexdigest()


def quantiles(values):
    return np.percentile(values, [0, 50, 95, 100]).round(8).tolist()


def orientation(a, b):
    """Compare signed row-cross-column directions on complete corresponding cells."""
    good = valid_mask(a) & valid_mask(b)
    ok = good[:-1, :-1] & good[:-1, 1:] & good[1:, :-1] & good[1:, 1:]

    def normals(x):
        p, q, r, s = [
            z[ok].astype(float)
            for z in (x[:-1, :-1], x[:-1, 1:], x[1:, :-1], x[1:, 1:])
        ]
        v = np.cross((r - p) + (s - q), (q - p) + (s - r))
        size = np.linalg.norm(v, axis=1)
        require((size > 0).all(), "Collapsed cell center")
        return v / size[:, None]

    dot = np.einsum("ij,ij->i", normals(a), normals(b))
    return {
        "cells": len(dot),
        "nonpositive": int((dot <= 0).sum()),
        "cosine": quantiles(dot),
    }


def recipe(data, warp):
    grid = data["smooth"]
    ok = valid_mask(grid)
    require(
        all(np.array_equal(valid_mask(v), ok) for v in data.values()), "Different holes"
    )
    xyz = grid[ok]
    coarse = load_grid(ct.CACHE / COARSE)[0]
    t2 = load_grid(ct.CACHE / T2)[0]
    keep = valid_mask(t2)
    reverse = np.linalg.norm(warp.inverse(t2[keep]) - coarse[keep], axis=1)
    return {
        "sample": SAMPLE,
        "segment": SEGMENT,
        "source": FINE,
        "previous": PREVIOUS,
        "target": TARGET,
        "shape_rc": list(SHAPE),
        "canvas_rc": list(EXTENT),
        "scale": [SCALE, SCALE],
        "valid": len(xyz),
        "holes": int((~ok).sum()),
        "bbox": [xyz.min(0).tolist(), xyz.max(0).tolist()],
        "xyz_sha256": {k: digest(a) for k, a in data.items()},
        "sources_sha256": SOURCES,
        "registration_sha256": REGISTRATION,
        "percentiles": [0, 50, 95, 100],
        "historical_t2_exact_vertices": int(keep.sum()),
        "historical_t2_inverse_error_voxels": quantiles(reverse),
        "fine_to_previous": orientation(data["fine"], data["previous"]),
        "previous_to_smooth": orientation(data["previous"], grid),
    }


def native(binary, folder, grid):
    mask = valid_mask(grid)
    requests = []
    cells = mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:] & mask[1:, 1:]
    candidates = np.argwhere(cells)
    for index in range(1, 10, 2):
        rc = candidates[len(candidates) * index // 10]
        start = np.clip(rc * 5 - 24, 0, np.array(EXTENT) - 49)
        requests.extend(
            [
                (start.tolist(), None, [49, 49]),
                (((start + 0.5) * SCALE).tolist(), [SCALE] * 2, [49, 49]),
            ]
        )
    requests.append(((np.array(EXTENT) - 49).tolist(), None, [49, 49]))
    header, raw, valid, maps = invoke(binary, folder, requests, vertices=True)
    require(
        header["shape_rc"] == list(SHAPE)
        and header["full_shape_rc"] == list(EXTENT)
        and header["scale_rc"] == [SCALE] * 2
        and header["uuid"] == folder.stem
        and np.array_equal(mask, valid)
        and raw.tobytes() == grid.tobytes(),
        "Native TIFXYZ readback failed",
    )
    errors = []
    for result, (start, step, shape) in zip(maps, requests, strict=True):
        origin = np.multiply(start, SCALE) if step is None else start
        errors.append(check_map(result, interpolate(grid, origin, [SCALE] * 2, shape)))
    return {
        "villa_commit": COMMIT,
        "windows": len(maps),
        "queries": sum(a.shape[0] * a.shape[1] for a in maps),
        "missing": sum(int(np.isnan(a[..., 0]).sum()) for a in maps),
        "max_error_voxels": round(max(errors), 9),
        "median_pitch_rc_um": np.round(
            np.array(header["median_edge_rc_voxels"]) * 8.64 * SCALE, 7
        ).tolist(),
    }


NOTE = """PHerc0009B, segment 20250919125754. December scan 20261223152530.
The independent 2.401 micrometer fine mesh was mapped through the inverse
revision 2 calibration to 20250521125136, then the smooth December correction.
XYZ is in 8.64 micrometer December voxels. Holes use (-1,-1,-1).
Each 0.2-scale interval spans five output pixels on the 6340 x 5130 canvas.
For centered sampling use (index + 0.5) / 5. Check local alignment before use.
Derived from Vesuvius Challenge CT Scans of Herculaneum Papyri, Angelotti et al.,
and the Vesuvius Challenge segmentation and registration contributors.
Source and attribution https://scrollprize.org/data
Data and derivatives CC BY-NC 4.0 https://creativecommons.org/licenses/by-nc/4.0/
Reproduction https://github.com/sailawaycomesail/papyrus-surface-transfer
"""


def pack(folder, record, path):
    contents = {GRID_NAME + "/" + name: (folder / name).read_bytes() for name in FILES}
    contents["README.txt"] = NOTE.encode()
    manifest = {
        "grid": record,
        "public_root": ct.BASE,
        "sources": checked(ROOT / "sources.json", SOURCES),
        "sha256": {k: sha256(v).hexdigest() for k, v in contents.items()},
    }
    contents["manifest.json"] = (
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    ).encode()
    with ZipFile(path, "x") as z:
        for name, raw in sorted(contents.items()):
            item = ZipInfo(name, (2026, 12, 25, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            item.compress_type = ZIP_STORED
            z.writestr(item, raw)
    with ZipFile(path) as z:
        require(
            z.namelist() == sorted(contents)
            and all(z.read(k) == v for k, v in contents.items()),
            "ZIP verification failed",
        )
    return {
        "bytes": path.stat().st_size,
        "sha256": sha256(path.read_bytes()).hexdigest(),
    }


def build(folder, binary=None, fetch=False):
    g, warp, reg = inputs(fetch)
    data = _build(g, warp, reg)
    record = recipe(data, warp)
    grid = data["smooth"]
    with TemporaryDirectory() as tmp:
        dst = Path(tmp) / GRID_NAME
        save_grid(
            dst, grid, {"format": "tifxyz", "type": "seg", "scale": [SCALE] * 2}, record
        )
        if binary:
            record["native"] = native(binary, dst, grid)
        record["archive"] = pack(
            dst, {k: v for k, v in record.items() if k != "native"}, folder / "grid.zip"
        )
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--binary", type=Path, default=os.environ.get("PITCH_VILLA_BINARY")
    )
    parser.add_argument(
        "--fetch", action="store_true", help="Download missing source geometry"
    )
    parser.add_argument(
        "--out", type=Path, help="Write grid.zip and geometry.json to a new directory"
    )
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        result = build(args.out, args.binary, args.fetch)
        with (args.out / "geometry.json").open("x") as f:
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), file=f)
    else:
        with TemporaryDirectory() as tmp:
            result = build(Path(tmp), args.binary, args.fetch)
        expected = json.loads((ROOT / "geometry.json").read_bytes())
        if not args.binary:
            expected.pop("native")
        require(
            expected == result
            and sha256((ROOT / "grid.zip").read_bytes()).hexdigest()
            == result["archive"]["sha256"],
            "Published geometry or archive differs",
        )
    print(
        "Verified vertices",
        result["valid"],
        "holes",
        result["holes"],
        "native",
        bool(args.binary),
    )
