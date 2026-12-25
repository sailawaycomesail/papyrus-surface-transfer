"""Check physical-pitch TIFXYZ copies and sample stored control grids with Villa."""

from __future__ import annotations

import argparse
import json
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
REPORT = RESULTS / "pitch" / "villa.json"
COMMIT = "54e1f07ad8097953035351f4b1db834ee1d59c99"
TARGET = 9.596
FILES = ("x.tif", "y.tif", "z.tif", "meta.json")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def invoke(binary, grid, requests, *, vertices=False):
    """Return the header, optional vertices and boolean mask, then each XYZ map."""
    args = [str(Path(binary).resolve()), str(Path(grid).resolve())]
    if vertices:
        args.append("--read")
    for origin, steps, shape in requests:
        require(len(origin) == len(shape) == 2, "Expected two-dimensional coordinates")
        if steps is None:
            args.extend(["--full", *map(str, origin)])
        else:
            require(len(steps) == 2, "Expected row and column spacing")
            args.extend(["--uv", *map(str, origin), *map(str, steps)])
        args.extend(map(str, shape))
    require(vertices or requests, "No grid or raster requested")
    line, raw = subprocess.check_output(args).split(b"\n", 1)
    meta = json.loads(line)
    require(
        meta["read"] == vertices and len(meta["windows"]) == len(requests),
        "Wrong bridge response",
    )
    pos = 0

    def array(shape, dtype):
        nonlocal pos
        a = np.frombuffer(raw, dtype, count=int(np.prod(shape)), offset=pos).reshape(
            shape
        )
        pos += a.nbytes
        return a

    xyz = valid = None
    h, w = meta["shape_rc"]
    if vertices:
        xyz = array((h, w, 3), "=f4")
        valid = array((h, w), "u1").astype(bool)
    maps = []
    for info, request in zip(meta["windows"], requests, strict=True):
        require(info["shape_rc"] == list(request[2]), "Native raster shape differs")
        maps.append(array((*info["shape_rc"], 3), "=f4"))
    require(pos == len(raw), "Trailing native response data")
    return meta, xyz, valid, maps


def raster(binary, grid_path, origin, steps, shape):
    """Return H×W×3 linear XYZ. All pairs are row first, column second.

    With steps=None, origin gives integer full-resolution pixel indices. With
    explicit steps, origin and steps both use fractional stored-grid coordinates.
    """
    return invoke(binary, grid_path, [(origin, steps, shape)])[3][0]


def full_shape(shape, scale_rc):
    """Villa rounds half up after narrowing the scale to float32."""
    sizes = []
    for n, scale in zip(shape, scale_rc, strict=True):
        q = n * (1.0 / float(np.float32(scale)))
        sizes.append(max(1, int(q) + (q - int(q) >= 0.5)))
    return sizes


def interpolate(a, origin, steps, shape):
    """Independent bilinear reference with Villa's float32 grid addresses."""
    coords = []
    legal = []
    for n, start, step, count in zip(a.shape[:2], origin, steps, shape, strict=True):
        x = (start + step * np.arange(count, dtype=float)).astype("f4").astype(float)
        legal.append((x >= 0) & (x <= n - 1))
        index = np.clip(x, 0, n - 2).astype(int)
        coords.append((index, x - index))
    (r, y), (c, x) = coords
    out = np.zeros((*shape, 3), float)
    valid = legal[0][:, None] & legal[1]
    for j, wy in enumerate([1 - y, y]):
        for i, wx in enumerate([1 - x, x]):
            q = a[r[:, None] + j, c + i]
            valid &= np.isfinite(q).all(-1) & (q >= 0).all(-1)
            out += q * (wy[:, None] * wx)[..., None]
    out[~valid] = np.nan
    return out


def check_map(got, want):
    good = np.isfinite(want).all(-1)
    require(
        np.isfinite(got[good]).all() and np.isnan(got[~good]).all(),
        "Raster hole mismatch",
    )
    err = np.linalg.norm(got[good].astype(float) - want[good], axis=1)
    require(err.max(initial=0) < 0.005, "Unexpected interpolation error")
    return float(err.max(initial=0))


def unpack(z, directory, base, pins=None):
    """Materialize only the four named surface files in a private directory."""
    require(
        Path(directory).name == directory and directory.endswith(".tifxyz"),
        "Invalid surface name",
    )
    dst = base / directory
    dst.mkdir()
    for name in FILES:
        data = z.read(directory + "/" + name)
        if pins is not None:
            require(
                sha256(data).hexdigest() == pins[name], "Surface file digest mismatch"
            )
        (dst / name).write_bytes(data)
    return dst


def pooled(binary):
    """Compare both grid phases with archived XYZ arrays. No CT or scores are read."""
    result = {}
    index = read(RESULTS / "reader/index.json")
    for case, bundle in [
        ("w016", "cross/w016.zip"),
        ("46527", "replica/PHerc0814-46527.zip"),
    ]:
        path = RESULTS / bundle
        require(
            sha256(path.read_bytes()).hexdigest()
            == read(path.parent / "bundle.json")["sha256"],
            "Unexpected pooled grid",
        )
        with TemporaryDirectory() as tmp, ZipFile(path) as z:
            (directory,) = {
                k.split("/")[0] for k in z.namelist() if k.endswith(".tifxyz/meta.json")
            }
            grid = unpack(z, directory, Path(tmp))
            for field in index:
                if field["case"] != case:
                    continue
                key = field["id"]
                with np.load(
                    RESULTS / "reader" / (key + ".npz"), allow_pickle=False
                ) as f:
                    a = f["xyz"]
                require(
                    sha256(a.tobytes()).hexdigest() == field["arrays"]["xyz"],
                    "Reference XYZ changed",
                )
                ref = np.moveaxis(a, 0, -1)
                start = field["origin"]
                shape = field["shape"]
                requests = [
                    (start, None, shape),
                    ([(i + 0.5) / 5 for i in start], [0.2, 0.2], shape),
                ]
                meta, _, _, (base, center) = invoke(binary, grid, requests)
                require(
                    meta["scale_rc"] == [0.2, 0.2], "Expected the original pooled scale"
                )
                valid = np.isfinite(ref).all(-1)
                vc = np.isfinite(center).all(-1)
                vb = np.isfinite(base).all(-1)
                require(
                    not (valid & ~vc).any(), "Missing archived XYZ in native raster"
                )
                entry = {
                    "archived_xyz": int(valid.sum()),
                    "center_extra": int((vc & ~valid).sum()),
                    "zero_phase_missing": int((valid & ~vb).sum()),
                    "zero_phase_extra": int((vb & ~valid).sum()),
                }
                for name, values, ok in [
                    ("zero_phase", base, vb),
                    ("center", center, vc),
                ]:
                    use = valid & ok
                    dist = np.linalg.norm(ref[use].astype(float) - values[use], axis=1)
                    entry[name + "_p50_p95_max_voxels"] = np.percentile(
                        dist, [50, 95, 100]
                    ).tolist()
                require(
                    entry["center_p50_p95_max_voxels"][-1] < 0.005,
                    "Unexpected pooled-grid mismatch",
                )
                result[key] = entry
    require(len(result) == 6, "Incomplete comparison of reader geometry")
    return result


def anchors(valid):
    """Five row-major quantiles of the complete-cell set. Return cell centers."""
    quads = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    ids = np.flatnonzero(quads)
    require(len(ids) > 0, "No complete cells")
    ranks = (np.arange(1, 10, 2) * len(ids)) // 10
    return np.column_stack(np.unravel_index(ids[ranks], quads.shape)) + 0.5


def distances(xyz, axis):
    d = np.diff(xyz, axis=axis).astype(float)
    return np.sqrt(np.sum(d * d, axis=-1))


def medians(xyz, valid):
    """Villa uses the upper-middle edge, even on grids with even edge counts."""
    out = []
    for axis in range(2):
        a = valid.swapaxes(0, axis)
        edge = distances(xyz.swapaxes(0, axis), 0)
        v = edge[a[1:] & a[:-1] & (edge > 0)]
        require(len(v) > 0, "No usable edges")
        k = len(v) // 2
        out.append(float(np.partition(v, k)[k]))
    return out


def probe(binary, folder, xyz, valid, scale_xy, expected_shape, voxel, centers, upper):
    meta = read(folder / "meta.json")
    scale_rc = scale_xy[::-1]
    require(
        meta["scale"] == list(scale_xy) and meta["uuid"] == folder.stem,
        "Unexpected on-disk scale or UUID",
    )
    shape = full_shape(valid.shape, scale_rc)
    require(shape == expected_shape, "Different predicted full shape")
    # The five square windows probe the same stored cells before and after scaling.
    # A sixth probes output padding at the bottom right and is excluded from pitch.
    side = np.minimum(shape, 49)
    positions = np.clip(
        np.floor(centers / scale_rc + 0.5).astype(int) - side // 2, 0, shape - side
    )
    requests = [(v.tolist(), None, side.tolist()) for v in [*positions, shape - side]]
    head, points, mask, maps = invoke(binary, folder, requests, vertices=True)
    require(
        points.dtype == xyz.dtype
        and points.shape == xyz.shape
        and points.tobytes() == xyz.tobytes(),
        "Different native XYZ words",
    )
    require(np.array_equal(valid, mask), "Native validity mismatch")
    require(
        head["shape_rc"] == list(valid.shape)
        and head["full_shape_rc"] == shape
        and head["uuid"] == meta["uuid"],
        "Native dimensions or UUID differ",
    )
    require(
        np.allclose(scale_rc, head["scale_rc"], rtol=2e-15, atol=0),
        "Native scale mismatch",
    )
    require(
        np.allclose(upper, head["median_edge_rc_voxels"], rtol=2e-15, atol=0),
        "Native edge medians differ",
    )
    errors = []
    gaps = 0
    for info, (start, _, sz), a in zip(head["windows"], requests, maps, strict=True):
        origin = np.multiply(start, scale_rc)
        require(
            np.allclose(info["origin_rc"], origin, rtol=2e-15, atol=0)
            and np.allclose(info["step_rc"], scale_rc, rtol=2e-15, atol=0),
            "Native raster phase or step differs",
        )
        ref = interpolate(xyz, origin, scale_rc, sz)
        errors.append(check_map(a, ref))
        gaps += int(np.isnan(a[..., 0]).sum())
    pitches = []
    for axis in (0, 1):
        v = np.concatenate([distances(m, axis).ravel() for m in maps[:-1]])
        keep = v[np.isfinite(v) & (v > 0)]
        require(keep.size, "No positive raster steps")
        pitches.append(float(np.median(keep) * voxel))
    return {
        "scale_xy": scale_xy,
        "full_shape_rc": shape,
        "edge_pitch_xy_um": (np.multiply(upper[::-1], scale_xy) * voxel).tolist(),
        "window_pitch_xy_um": pitches[::-1],
        "raster_pixels": int(sum(a.shape[0] * a.shape[1] for a in maps)),
        "raster_missing": gaps,
        "max_reference_error_voxels": max(errors),
    }


def compare(binary, source, voxel):
    """Create and check a fresh pitch.py copy in the same temporary directory."""
    from pitch import inspect_grid

    dest = source.with_name(source.stem + "-9p596um.tifxyz")
    raw = read(source / "meta.json")
    xyz = np.stack([tifffile.imread(source / n) for n in FILES[:3]], axis=-1)
    require(xyz.dtype == np.float32, "Expected float32 coordinates")
    valid = (np.isfinite(xyz) & (xyz >= 0)).all(-1)
    centers = anchors(valid)
    upper = medians(xyz, valid)
    result = inspect_grid(source, voxel, TARGET, dest)
    require(
        raw == read(source / "meta.json")
        and all(
            (source / n).read_bytes() == (dest / n).read_bytes() for n in FILES[:3]
        ),
        "Coordinate TIFF or source metadata changed",
    )
    require(
        raw["scale"] == result["scale_xy"] and valid.sum() == result["valid_vertices"],
        "Source vertex or scale mismatch",
    )
    before = probe(
        binary,
        source,
        xyz,
        valid,
        result["scale_xy"],
        result["native_shape_rc"],
        voxel,
        centers,
        upper,
    )
    after = probe(
        binary,
        dest,
        xyz,
        valid,
        result["step_xy"],
        result["target_shape_rc"],
        voxel,
        centers,
        upper,
    )
    return {
        "voxel_um": voxel,
        "valid": int(valid.sum()),
        "holes": int((~valid).sum()),
        "original": before,
        "adjusted": after,
    }


def summarize(rows):
    summary = {
        "grids": len(rows),
        "valid": sum(r["valid"] for r in rows),
        "holes": sum(r["holes"] for r in rows),
    }
    original, adjusted = [
        np.array([r[kind]["window_pitch_xy_um"] for r in rows])
        for kind in ("original", "adjusted")
    ]
    summary["window_axes_closer"] = int(
        (np.abs(adjusted - TARGET) < np.abs(original - TARGET)).sum()
    )
    for kind in ("original", "adjusted"):
        models = [r[kind] for r in rows]
        p = np.array([r["window_pitch_xy_um"] for r in models])
        v = np.array([r["edge_pitch_xy_um"] for r in models])
        summary[kind] = {
            "raster_pixels": sum(r["raster_pixels"] for r in models),
            "raster_missing": sum(r["raster_missing"] for r in models),
            "max_reference_error_voxels": max(
                r["max_reference_error_voxels"] for r in models
            ),
            "window_pitch_p05_p50_p95_um": np.percentile(p, [5, 50, 95]).tolist(),
            "window_median_abs_error_um": float(np.median(np.abs(p - TARGET))),
            "window_axes_within_5pct": int((np.abs(p - TARGET) <= 0.05 * TARGET).sum()),
            "edge_max_abs_error_um": float(np.max(np.abs(v - TARGET))),
        }
    return summary


def audit(binary):
    volumes = read(HERE / "volumes.json")
    volumes.update(
        {k: v["volumes"] for k, v in read(RESULTS / "expansion/sources.json").items()}
    )
    root = RESULTS / "selected"
    grids = {}
    for path in sorted(root.glob("*.zip")):
        with ZipFile(path) as z:
            manifest = json.loads(z.read("manifest.json"))
            sample = manifest["sample"]
            require(
                path.name == manifest["archive"]
                and manifest == read(root / f"{sample}.json"),
                "Different archive manifest",
            )
            voxel = volumes[sample][manifest["target"]]["pixel_size_um"]
            for row in manifest["grids"]:
                key = sample + "/" + row["segment"]
                require(key not in grids, "Duplicate surface")
                with TemporaryDirectory() as tmp:
                    folder = unpack(z, row["directory"], Path(tmp), row["sha256"])
                    grids[key] = compare(binary, folder, voxel)
                    require(
                        grids[key]["valid"] == row["retained"],
                        "Unexpected retained count",
                    )
    require(len(grids) == 94, "Incomplete selected grid set")
    return {
        "villa_commit": COMMIT,
        "target_um": TARGET,
        "summary": summarize(list(grids.values())),
        "reader_xyz": pooled(binary),
        "grids": grids,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="Locally compiled pitch-villa")
    commands = parser.add_subparsers(dest="action", required=True)
    run = commands.add_parser(
        "audit", help="Read packaged grids and run the geometry checks"
    )
    run.add_argument("--output", type=Path, default=REPORT)
    run.add_argument("--verify", action="store_true")
    sample = commands.add_parser(
        "raster", help="Save local linear XYZ to a new NumPy file"
    )
    sample.add_argument("grid", type=Path)
    sample.add_argument("origin", nargs=2, metavar=("ROW", "COLUMN"))
    sample.add_argument("shape", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"))
    sample.add_argument("out", type=Path)
    sample.add_argument(
        "--step-rc",
        type=float,
        nargs=2,
        metavar=("DV", "DU"),
        help="Use stored-grid origin and steps instead of integer full-resolution indices",
    )
    args = parser.parse_args()
    if args.action == "raster":
        parse = int if args.step_rc is None else float
        origin = [parse(x) for x in args.origin]
        a = raster(args.binary, args.grid, origin, args.step_rc, args.shape)
        with args.out.open("xb") as f:
            np.save(f, a, allow_pickle=False)
        print(int(np.isfinite(a).all(axis=-1).sum()), "valid XYZ positions")
        return
    result = audit(args.binary)
    if args.verify:
        require(read(args.output) == result, "Native report differs")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), file=f)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
