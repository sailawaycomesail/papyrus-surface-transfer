"""Inspect or export a 128-square December CT crop with checked depth rays."""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import BadZipFile

import numpy as np

import ct
from continuous import save, write_json
from demo import Sampler
from ink import digest
from inspect_surface import get_grid
from mesh import FILES, save_grid
from pitch_patch import CREDITS, destination, pinned
from pitch_plan import require
from pitch_study import Limited
from ray_fields import METHODS, depths, frames, metric, surface
from ray_plan import HALO, ROOT, SIDE, rect
from reader_oracle import cached

PLAN_SHA = "539d3414d1b80eb2f9e476f206179e0290e7dab9356b29755785c93bef513569"
VOLUMES_SHA = "2a29eb35680ebd2a32df0244e29a9c0c8a6fabf850180887f2c9e63373eb88f1"
FREEZE_SHA = "b87868930de3fba6f4083536ec00c331e71e2ca3e1095d833ae74052325efc6b"


def roster():
    return pinned(ROOT / "plan.json", PLAN_SHA)["grids"]


def volume(key):
    return pinned(ROOT / "volumes.json", VOLUMES_SHA)[key]


def footprint(p, n, valid, d, shape):
    """Exact trilinear stencil. Reject sampling outside the volume before fetching."""
    require(valid.any(), "No admissible rays")
    a, b = p[valid], n[valid]
    for offset in (d[0], d[-1]):
        xyz = a + offset * b
        require(
            (xyz >= 0).all() and (xyz < np.array(shape[::-1]) - 1).all(),
            "Depth interval leaves the CT volume",
        )
    indices = set()
    dims = (np.array(shape) + 63) // 64
    for offset in d:
        xyz = np.floor(a + offset * b).astype(np.int32)
        for shift in product((0, 1), repeat=3):
            chunk = (xyz + shift) // 64
            indices.update(np.unique(np.ravel_multi_index(chunk.T[::-1], dims)))
    require(len(indices) <= 128, "Excessive footprint for a single field")
    return [list(map(int, np.unravel_index(i, dims))) for i in sorted(indices)]


def geometry(sample, segment, origin, method="guard"):
    """All coordinates refer to the frozen pitch-adjusted global canvas."""
    name = sample + "/" + segment
    grids = roster()
    require(name in grids, "Unknown grid. Use --list.")
    require(method in METHODS, "Unknown tangent method")
    require(
        len(origin) == 2 and all(type(x) is int and 0 <= x < 2**31 for x in origin),
        "Choose nonnegative row and column indices",
    )
    spec = grids[name]
    key = spec["target"]
    src = volume(key)
    pins = pinned(ROOT / "freeze.json", FREEZE_SHA)
    paths = [
        "results/coverage/masks.json",
        f"results/coverage/{name}.png",
        f"results/selected/{sample}-on-{key}.zip",
    ]
    for path in paths:
        require(
            sha256((ROOT.parents[1] / path).read_bytes()).hexdigest() == pins[path],
            "Different grid or support " + path,
        )
    info, grid, _, codes = get_grid(sample, segment)
    require(
        info["target"] == key and src["path"].startswith(f"{sample}/volumes/{key}-"),
        "Different target",
    )
    d = depths(spec["voxel_um"])
    step = spec["step_rc"]
    extended = surface(grid, codes, origin, step)
    modes = dict(frames(extended, d))
    p, n, ok, valid = modes[method]
    report = metric(p, n, ok, valid, modes["native"][1], d)
    if method == "guard":
        require(report["peak"] <= 1.0, "Excessive movement")
    box = rect(origin, np.asarray(step))
    meta = {
        "sample": sample,
        "segment": segment,
        "volume": key,
        "volume_url": ct.BASE + src["path"] + "0/",
        "volume_metadata_sha256": src["sha256"],
        "shape_zyx": src["shape_zyx"],
        "source_files_sha256": {k: pins[k] for k in paths},
        "grid_directory": info["directory"],
        "plan_sha256": PLAN_SHA,
        "method": method,
        "origin_rc": list(origin),
        "step_rc": step,
        "shape_rc": [SIDE, SIDE],
        "control_rc": "(origin_rc + local_rc + 0.5) * step_rc",
        "control_vertices_rc_inclusive": box,
        "halo_pixels": HALO,
        "depth_voxels": d.tolist(),
        "voxel_um": spec["voxel_um"],
        "depth_um": ((np.arange(21) - 10) * 9.596 + 1.1995).tolist(),
        "center_plane": 10,
        "plane10_offset_um": 1.1995,
        "ray": "level-zero XYZ + depth_voxels[k] * signed unit direction",
        "valid_pixels": int(valid.sum()),
        "certified_quads": int(ok.sum()),
        "geometry": report,
        "xyz_sha256": digest(p.astype("<f8")),
        "direction_sha256": digest(n.astype("<f8")),
        "chunks_zyx": footprint(p, n, valid, d, src["shape_zyx"]),
    }
    return meta, p, n, ok, valid


def open_volume(meta):
    sample, key = meta["sample"], meta["volume"]
    src = volume(key)
    header = ct.fetch(src["path"] + "0/zarr.json")
    require(
        sha256(header).hexdigest() == src["sha256"], "Different December volume header"
    )
    with patch.object(ct, "catalog", return_value={sample: {key: src}}):
        v = ct.Volume(sample, key)
    require(list(v.shape) == src["shape_zyx"], "Different December volume shape")
    return v


def render(sample, segment, origin, *, method="guard", fetch=False, workers=2):
    require(type(workers) is int and 1 <= workers <= 4, "Choose one to four workers")
    meta, p, n, ok, valid = geometry(sample, segment, origin, method)
    allowed = set(map(tuple, meta["chunks_zyx"]))
    with nullcontext() if fetch else patch.object(ct, "fetch", cached):
        try:
            v = Limited(open_volume(meta), allowed)
            sampler = Sampler(v, workers)
            stack = np.zeros((21, SIDE, SIDE), np.uint8)
            a, b = p[valid], n[valid]
            for plane, d in zip(stack, meta["depth_voxels"], strict=True):
                plane[valid] = np.rint(sampler.get(a + d * b)).astype(np.uint8)
        except FileNotFoundError as exc:
            raise ValueError(f"{exc}. Set SCROLL_CACHE or use --fetch.") from exc
    require(v.seen == allowed, "Incomplete CT footprint")
    meta.update(
        chunk_sha256_zyx=sampler.digests,
        stack_sha256=digest(stack),
        all_zero_valid_rays=int((valid & ~stack.any(axis=0)).sum()),
    )
    return meta, stack, p, n, ok, valid


def export(out, data):
    """Include the direction field because the zero grid alone cannot encode it."""
    out = Path(out)
    destination(out)
    meta, stack, p, n, ok, valid = data
    xyz = np.where(valid[..., None], p, -1).astype("<f4")
    normal = np.where(valid[..., None], n, 0).astype("<f4")
    images = {
        "stack": (stack, "ZYX"),
        "plane10": (stack[10], "YX"),
        "xyz": (xyz.transpose(2, 0, 1), "CYX"),
        "normal": (normal.transpose(2, 0, 1), "CYX"),
        "quad_ok": (ok.astype("u1"), "YX"),
        "valid": (valid.astype("u1"), "YX"),
    }
    r, c = meta["origin_rc"]
    uid = f"{meta['segment']}-on-{meta['volume']}-r{r}-c{c}-{meta['method']}"
    inside = xyz[valid]
    box = [inside.min(axis=0).tolist(), inside.max(axis=0).tolist()]
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        files = {k + ".tif": save(stage, k, a, axes) for k, (a, axes) in images.items()}
        folder = stage / (uid + ".tifxyz")
        save_grid(
            folder,
            xyz,
            {"type": "seg", "format": "tifxyz", "scale": [1.0, 1.0]},
            {"bbox": box},
        )
        sidecar = {
            **meta,
            "files": files,
            "dense_grid": folder.name,
            "dense_grid_files_sha256": {
                k: sha256((folder / k).read_bytes()).hexdigest() for k in FILES
            },
            "mask": "valid=1 requires all four incident quads including the exterior ring. Valid CT may be zero.",
            "invalid": "Zero scan and direction, XYZ (-1,-1,-1).",
            "components": "Float32 voxel XYZ and signed unit directions in CYX order. Stack is uint8 ZYX.",
            "warning": "Plane 10 lies 1.1995 micrometers above zero along the signed ray. Grid vertices store zero. Local geometry does not establish global separation, correct sheet or writing.",
        }
        (stage / "DATA.md").write_bytes(CREDITS.read_bytes())
        write_json(stage / "map.json", sidecar)
        destination(out)
        stage.rename(out)
    return sidecar


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("sample", nargs="?")
    parser.add_argument("segment", nargs="?")
    parser.add_argument("row", nargs="?", type=int)
    parser.add_argument("column", nargs="?", type=int)
    parser.add_argument("out", nargs="?", type=Path)
    parser.add_argument(
        "--list", action="store_true", help="List grid names and study origins offline"
    )
    parser.add_argument("--method", choices=METHODS, default="guard")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="Inspect geometry and CT footprint offline"
    )
    mode.add_argument("--cache-only", action="store_true")
    mode.add_argument(
        "--fetch",
        action="store_true",
        help="Allow missing public CT ranges to be fetched",
    )
    a = parser.parse_args()
    try:
        if a.list:
            require(
                a.sample is None and not (a.fetch or a.check or a.cache_only),
                "Run --list alone",
            )
            for name, s in roster().items():
                origins = [" ".join(map(str, site["origin_rc"])) for site in s["sites"]]
                print(
                    name.replace("/", " "), " | ".join(origins) or "(no study origin)"
                )
            return
        require(a.column is not None, "Supply SAMPLE SEGMENT ROW COLUMN. Use --list.")
        args = a.sample, a.segment, (a.row, a.column)
        if a.check:
            require(a.out is None, "Omit the output path for --check")
            print(
                json.dumps(
                    geometry(*args, a.method)[0],
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
            )
            return
        require(
            a.out is not None and (a.fetch or a.cache_only),
            "Specify NEW_FOLDER and --fetch or --cache-only",
        )
        destination(a.out)
        meta = export(
            a.out, render(*args, method=a.method, workers=a.workers, fetch=a.fetch)
        )
        print(
            f"Wrote {a.out} with {meta['valid_pixels']} of {SIDE**2} valid rays. Keep valid.tif with the stack."
        )
        if meta["all_zero_valid_rays"]:
            print(
                f"{meta['all_zero_valid_rays']} valid rays have zero signal throughout."
            )
    except (ValueError, RuntimeError, OSError, KeyError, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
