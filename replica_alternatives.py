"""Export axial and affine PHerc0814 surfaces, check them or compare a UV crop.

All commands use the local SCROLL_CACHE unless --fetch is requested.
Only geometry, support and CT enter these operations.
"""

import argparse
import json
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch as replace

import numpy as np
import tifffile

import ct
from cross_native import patch as native_patch
from demo import native_grid
from ink import digest
from ink_split import read, sha
from mesh import FILES, load_grid, save_grid, valid_mask
from pooled_grid import DEPTH, lattice, patch, points, sample_xyz
from replica_bundle import GRID_NAME, ZIP, read_grid, unpack
from replica_geometry import EXTENT, ROOT, SAMPLE, SHAPE, T2
from replica_native import ORIGINS
from replica_plan import REG, mapped

PINS = {
    "axial": "f9cf522eeee222b9ab3119da1441beea2aac394bb0635b5cc066770a30b225cb",
    "affine": "5876a05eec3081e082e4def9e8f845dc51db39ba8f59f8b0c5a9886c0f98bb0b",
}
METHODS = (*PINS, "smooth")


def cached(key, byte_range=None, *, sparse=False):
    """Missing sparse index files are unknown. Only cached empties mean zero."""
    if Path(key).is_absolute() or ".." in Path(key).parts:
        raise ValueError("Invalid cache key")
    suffix = "" if byte_range is None else "." + byte_range
    return (ct.CACHE / (key + suffix)).read_bytes()


@contextmanager
def fresh(folder):
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        staging = Path(tmp) / "output"
        staging.mkdir()
        yield staging
        staging.rename(folder)


def name(method):
    return f"PHerc0814-46527-{method}-20261223201937.tifxyz"


def source():
    """Use the published t2 vertices checked against revision 2 in replica_geometry."""
    freeze = read(ROOT / "freeze.json")
    for key in [
        "results/replica/sources.json",
        "results/replica/grid.json",
        "results/PHerc0814.json",
    ]:
        if sha(ROOT.parents[1] / key) != freeze[key]:
            raise ValueError("Changed input " + key)
    pins = read(ROOT / "sources.json")
    for f in FILES:
        ct.fetch(T2 + f)
        if sha(ct.CACHE / T2 / f) != pins[T2 + f]:
            raise ValueError("Changed published t2 grid")
    t2, _ = load_grid(ct.CACHE / T2)
    if digest(t2) != read(ROOT / "grid.json")["previous_xyz"]:
        raise ValueError("Wrong previous-volume XYZ")
    return t2


def alternative(folder, m):
    path = folder / name(m)
    g, meta = load_grid(path)
    mask = valid_mask(g)
    valid = g[mask]
    if not (
        g.shape == (*SHAPE, 3)
        and digest(g) == PINS[m]
        and mask.sum() == 175568
        and (g[~mask] == -1).all()
        and (valid < np.asarray(REG["target_shape_zyx"])[::-1]).all()
        and meta
        == {
            "format": "tifxyz",
            "type": "seg",
            "scale": [0.2, 0.2],
            "uuid": path.stem,
            "bbox": [valid.min(0).tolist(), valid.max(0).tolist()],
        }
    ):
        raise ValueError("Different alternative grid or metadata")
    return g


def export(folder):
    prev = source()
    report = {
        "sample": SAMPLE,
        "via": REG["old_id"],
        "target": REG["new_id"],
        "source": T2,
        "shape_rc": list(SHAPE),
        "canvas_rc": list(EXTENT),
        "scale": [0.2, 0.2],
        "valid": int(valid_mask(prev).sum()),
        "missing": int((~valid_mask(prev)).sum()),
        "source_xyz": digest(prev),
        "grids": {},
    }
    with fresh(folder) as out:
        for m in PINS:
            g = mapped(prev, m).astype(np.float32)
            good = valid_mask(g)
            if not np.array_equal(good, valid_mask(prev)):
                raise ValueError("Changed grid coverage")
            xyz = g[good]
            bounds = {"bbox": [xyz.min(0).tolist(), xyz.max(0).tolist()]}
            path = out / name(m)
            save_grid(
                path,
                g,
                {"format": "tifxyz", "type": "seg", "scale": [0.2, 0.2]},
                bounds,
            )
            report["grids"][m] = {
                **bounds,
                "directory": name(m),
                "xyz": digest(alternative(out, m)),
                "files": {f: sha(path / f) for f in FILES},
            }
        (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        (out / "DATA.md").write_bytes((ROOT.parents[1] / "DATA.md").read_bytes())
    return report


def grids(folder):
    result = {m: alternative(folder, m) for m in PINS}
    with TemporaryDirectory() as tmp:
        result["smooth"] = read_grid(unpack(ZIP, Path(tmp) / GRID_NAME))
    return result


def rectangle(grid, vol, origin, shape):
    """Retain one UV neighbor across block boundaries and along singleton axes."""
    p = np.asarray(origin)
    size = np.asarray(shape)
    extent = np.array(grid.shape[:2]) * 5
    if any(v.shape != (2,) or v.dtype.kind not in "iu" for v in (p, size)) or (
        (p < 0).any()
        or (size < 1).any()
        or (size > extent).any()
        or (p > extent - size).any()
    ):
        raise ValueError("Expected an integer rectangle inside the pooled canvas")
    p, size = p.astype(int), size.astype(int)
    low = np.maximum(0, p - (size == 1))
    high = np.minimum(extent, p + size + (size == 1))
    result = np.zeros((len(DEPTH), *size), np.uint8)
    mask = np.zeros(size, bool)
    for r in range(0, size[0], 128):
        for c in range(0, size[1], 128):
            a = p + [r, c]
            b = np.minimum(a + 128, p + size)
            first, last = np.maximum(a - 1, low), np.minimum(b + 1, high)
            dims = tuple(last - first)
            q, off = patch(grid, first, dims)
            xyz, unit, ok = lattice(q, off, dims)
            sub = tuple(map(slice, a - first, b - first))
            target = np.s_[r : r + 128, c : c + 128]
            keep = ok[sub]
            if keep.any():
                mask[target] = keep
                result[(slice(None), *target)] = sample_xyz(
                    vol, points(xyz[sub], unit[sub], keep), keep
                )
    return result, mask


def native(folder, m, g, reader):
    path = folder / name(m)
    xyz, valid, header = native_grid(reader, path)
    if not (
        np.array_equal(xyz, g)
        and np.array_equal(valid, valid_mask(g))
        and header == {"shape": list(SHAPE), "uuid": path.stem, "scale": [0.2, 0.2]}
    ):
        raise ValueError("Villa readback mismatch")
    records = [
        native_patch(reader, path, g, header, i, rc) for i, rc in enumerate(ORIGINS)
    ]
    return {
        "exact_xyz_and_validity": True,
        "metadata": header,
        "patches": len(records),
        "max_xyz_distance_voxels": max(
            s["xyz_distance_voxels_p50_p95_max"][-1] for s in records
        ),
    }


def verify(folder, reader=None):
    arrays = grids(folder)
    vol = ct.Volume(SAMPLE, REG["new_id"])
    expected = read(ROOT / "validation.json")["arrays"]
    report = {}
    with np.load(ROOT / "validation.npz", allow_pickle=False) as data:
        origins = data["origin_rc"]
        if len(origins) != 17 or digest(origins) != expected["origin_rc"]:
            raise ValueError("Wrong validation origins")
        for m, g in arrays.items():
            cuts = [rectangle(g, vol, p, (128, 128)) for p in origins]
            a, mask = (np.stack(group) for group in zip(*cuts, strict=True))
            if not (
                digest(a) == expected[m]
                and digest(mask) == expected["support"]
                and np.array_equal(a, data[m])
                and np.array_equal(mask, data["support"])
            ):
                raise ValueError("Stack or support mismatch for " + m)
            report[m] = {
                "exact_stacks_and_masks": len(cuts),
                "xyz": digest(g),
                "stacks": digest(a),
                "support": digest(mask),
                "supported_pixels": int(mask.sum()),
            }
            if reader and m in PINS:
                report[m]["villa"] = native(folder, m, g, reader)
    return report


def compare(folder, origin, shape, output):
    arrays = grids(folder)
    vol = ct.Volume(SAMPLE, REG["new_id"])
    report = {
        "origin_rc": list(origin),
        "shape_rc": list(shape),
        "sample": SAMPLE,
        "target": REG["new_id"],
        "depths": DEPTH.tolist(),
        "methods": {},
    }
    with fresh(output) as out:
        common = None
        for m, g in arrays.items():
            stack, ok = rectangle(g, vol, origin, shape)
            common = ok if common is None else common & ok
            report["methods"][m] = {
                "supported_pixels": int(ok.sum()),
                "stacks": digest(stack),
                "support": digest(ok),
            }
            tifffile.imwrite(
                out / (m + ".tif"),
                stack,
                photometric="minisblack",
                metadata={"axes": "ZYX"},
            )
            tifffile.imwrite(out / (m + "-support.tif"), ok.astype("u1") * 255)
        if not common.any():
            raise ValueError("No common support in this rectangle")
        report["common_pixels"] = int(common.sum())
        # Compare only common support and limit scratch space to one plane.
        # TIFFs one pixel wide may be stored as a single page. Use the
        # saved array shape instead of assuming one page per depth.
        smooth = tifffile.memmap(out / "smooth.tif", mode="r")
        for m in PINS:
            other = tifffile.memmap(out / (m + ".tif"), mode="r")
            total = sum(
                int(np.abs(a.astype("i2") - b)[common].sum())
                for a, b in zip(smooth, other, strict=True)
            )
            report["methods"][m]["mean_absolute_delta_from_smooth"] = total / (
                len(DEPTH) * int(common.sum())
            )
            del other
        del smooth
        tifffile.imwrite(out / "common-support.tif", common.astype("u1") * 255)
        (out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="action", required=True)
    for action in ["export", "verify", "compare"]:
        cmd = commands.add_parser(action)
        cmd.add_argument("folder", type=Path)
        cmd.add_argument(
            "--fetch", action="store_true", help="Fetch missing public inputs"
        )
        if action == "verify":
            cmd.add_argument(
                "--reader", type=Path, help="Optional demo-villa CPU bridge"
            )
        if action == "compare":
            cmd.add_argument("row", type=int)
            cmd.add_argument("column", type=int)
            cmd.add_argument("output", type=Path)
            cmd.add_argument(
                "--size",
                nargs=2,
                type=int,
                default=(128, 128),
                metavar=("HEIGHT", "WIDTH"),
            )
    args = ap.parse_args()
    with nullcontext() if args.fetch else replace.object(ct, "fetch", cached):
        if args.action == "export":
            result = export(args.folder)
        elif args.action == "verify":
            result = verify(args.folder, args.reader.resolve() if args.reader else None)
        else:
            result = compare(
                args.folder, (args.row, args.column), args.size, args.output
            )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
