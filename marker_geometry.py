# SPDX-License-Identifier: MIT
"""Independent PHerc1447 geometry, mask and representative-point cross-check.

Read only the published archive and candidate results. The expected masks, issue
counts, marker positions and intensities do not depend on depth_check or review_points.
"""

import argparse
import io
import itertools
import json
import zipfile
from hashlib import sha256
from pathlib import Path

import numpy as np
import tifffile as tif
from scipy.ndimage import map_coordinates

ARCHIVE = "9e5efd50395956d0c29fd36505e9ac6e895a653ae2013d39dacd01b717924b85"
SHIP = "362bce055f38c091accb03b0547671d6e569dd108176de37d98299b81e5eb546"
STEPS = 20
OFFSETS = (-34, 0, 34)
MISSING = (1, 0, 2)
KIND = {3: "outside", 4: "absent"}


def check(condition, why):
    if not condition:
        raise ValueError(why)


def xyz_hash(a):
    return sha256(a.astype("<f4").tobytes()).hexdigest()


def xyz_from_zip(z, name):
    return np.stack(
        [tif.imread(io.BytesIO(z.read(f"{name}.tifxyz/{c}.tif"))) for c in "xyz"],
        axis=-1,
    ).astype(np.float64)


def read_archive(archive):
    check(
        sha256(Path(archive).read_bytes()).hexdigest() == ARCHIVE, "Unexpected archive"
    )
    with zipfile.ZipFile(archive) as z:
        orig = xyz_from_zip(z, "local")
        delta = xyz_from_zip(z, "example-edit") - orig
        check(xyz_hash(orig) == SHIP, "Unexpected grid")
        check(np.count_nonzero(delta) == 1 and delta[2, 2, 2] == 0.5, "Unexpected edit")
        zarray = json.loads(z.read("ct.zarr/.zarray"))
        shape, side = zarray["shape"], zarray["chunks"]
        vol = json.loads(z.read("ct.zarr/meta.json"))["uuid"]
        check(shape == [144, 112, 144] and side == [64, 64, 64], "CT layout")
        check(
            json.loads(z.read("ct.zarr/.zattrs"))["_ARRAY_DIMENSIONS"] == list("zyx"),
            "Axis declaration",
        )
        padded = np.empty((192, 128, 192), np.uint8)
        for block in itertools.product(range(3), range(2), range(3)):
            key = ".".join(map(str, block))
            raw = np.frombuffer(z.read(f"ct.zarr/{key}"), np.uint8).reshape(side)
            padded[tuple(slice(i * 64, i * 64 + 64) for i in block)] = raw
    return orig, delta, vol, padded[:144, :112, :144]


def grid_and_rays(g):
    # The published 5x5 fixture is complete. Standard finite differences, then
    # linear spline sampling by SciPy, independent of the renderer's two passes.
    def normalize(v):
        return v / np.sqrt(np.einsum("...k,...k->...", v, v))[..., None]

    dr, dc = np.gradient(g, axis=(0, 1))
    normals = normalize(np.cross(dc, dr))
    rc = np.indices((81, 81)) / STEPS

    def dense(v):
        return np.stack([map_coordinates(v[..., a], rc, order=1) for a in range(3)], -1)

    surface = dense(g)
    unit = normalize(dense(normals))
    return surface, np.stack([surface + i * unit for i in OFFSETS])


def truth(g, ct, partial):
    surface, rays = grid_and_rays(g)
    zyx = rays[..., ::-1]
    outside = np.any((zyx < 0) | (zyx > np.array(ct.shape) - 1), axis=-1)
    # In one dimension, positive support intersects [b,b+63] iff b-1 < q < b+64.
    # This avoids looking up floor/ceil corner sets as the renderer does.
    base = np.array(MISSING) * 64
    absent = np.all((zyx > base - 1) & (zyx < base + 64), axis=-1) & ~outside
    flags = np.where(outside, 3, np.where(absent & partial, 4, 2)).astype("u1")
    depth = map_coordinates(
        ct.astype(float), np.moveaxis(zyx, -1, 0), order=1, mode="constant", cval=np.nan
    )
    depth[flags != 2] = np.nan
    return surface, rays, flags, depth


def parts(mask):
    # Four-neighbor flood fill. No call to the labeling or marker code being checked.
    left = set(map(tuple, np.argwhere(mask).tolist()))
    while left:
        seed = min(left)
        left.remove(seed)
        p = [seed]
        for r, c in p:
            for other in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if other in left:
                    p.append(other)
                    left.remove(other)
        yield p


def medoid(p, ok):
    # Minimize exact squared distance to the component centroid, then row and column.
    sr = sum(r for r, _ in p)
    sc = sum(c for _, c in p)
    n = len(p)
    return min(
        (q for q in p if ok[q]),
        default=None,
        key=lambda q: ((q[0] * n - sr) ** 2 + (q[1] * n - sc) ** 2, q),
    )


def expected(surface, rays, flags):
    out = []
    for i, offset in enumerate(OFFSETS):
        for code, kind in KIND.items():
            for p in parts(flags[i] == code):
                q = medoid(p, flags[1] == 2)
                check(q is not None, "The known fixture must have supported anchors")
                out.append(
                    {
                        "offset": offset,
                        "type": kind,
                        "pixels": len(p),
                        "strip_rc": list(q),
                        "control_rc": (np.array(q) / STEPS).tolist(),
                        "surface_xyz": surface[q].tolist(),
                        "stored_xyz": surface[q].astype("<f4").tolist(),
                        "endpoint_xyz": rays[i][q].tolist(),
                    }
                )
    return out


def read_json(k):
    return json.loads(k.read_bytes())


def compare(folder, g, vol, ct, partial):
    surface, rays, flags, depth = truth(g, ct, partial)
    target = expected(surface, rays, flags)
    result = {
        "positions": int(flags.size),
        "checked": int((flags == 2).sum()),
        "outside": int((flags == 3).sum()),
        "absent": int((flags == 4).sum()),
        "issues": target,
    }
    if folder is None:
        return result
    folder = Path(folder)
    actual = tif.imread(folder / "strip" / "status.tif").reshape(flags.shape)
    check(np.array_equal(flags, actual), "Status mismatch")
    actual_depth = tif.imread(folder / "strip" / "depth.tif").reshape(flags.shape)
    check(np.array_equal(np.isnan(actual_depth), flags != 2), "Validity mismatch")
    err = float(np.nanmax(abs(actual_depth - depth)))
    check(err <= 1 / 65536, "CT interpolation disagreement over 1/65536")
    result["max_abs_depth_error"] = err
    meta = read_json(folder / "sites.json")
    markers = read_json(folder / "markers.json")
    check(meta["context"]["input_xyz_sha256"] == xyz_hash(g), "Surface mismatch")
    check(
        markers["coordinates"] == {"volume_uuid": vol, "scale_factor": 1},
        "Coordinate frame mismatch",
    )
    check(
        len(target)
        == meta["issued"]
        == len(markers["collections"])
        == len(meta["issues"]),
        "Marker count",
    )
    check(meta["omitted"] == 0, "Unexpected omission")
    max_xyz = 0.0
    for found, want in zip(meta["issues"], target, strict=True):
        for name in [
            "offset",
            "type",
            "strip_rc",
            "pixels",
            "stored_xyz",
            "control_rc",
        ]:
            check(found[name] == want[name], f"{name} mismatch")
        for name in ["surface_xyz", "endpoint_xyz"]:
            max_xyz = max(
                max_xyz, float(np.max(abs(np.array(found[name]) - want[name])))
            )
        key = str(found["point_id"])
        collection = markers["collections"][key]
        check(collection["uuid"] == found["collection_uuid"], "Collection identifier")
        point = collection["points"][key]
        check(
            point["p"] == want["stored_xyz"] and point.get("wind_a") is None,
            "Native point mismatch",
        )
    check(max_xyz < 1e-10, "Position mismatch")
    result["max_abs_xyz_error"] = max_xyz
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    for mode in ("full", "partial", "edit", "repaired"):
        p.add_argument("--" + mode, type=Path)
    args = p.parse_args()
    grid, delta, vol, ct = read_archive(args.archive)
    data = {}
    for mode in ("full", "partial", "edit", "repaired"):
        folder = getattr(args, mode)
        if mode == "repaired" and not folder:
            continue
        data[mode] = compare(
            folder,
            grid + delta if mode == "edit" else grid,
            vol,
            ct,
            mode in ("partial", "edit"),
        )
        data[mode]["verified_against_generator"] = folder is not None
    check(
        data["full"]["outside"] == 14 and data["partial"]["absent"] == 53,
        "Expected fixed trial counts",
    )
    if args.repaired:
        check(args.full is not None, "Supply the full run for a restoration test")
        for name in (
            "markers.json",
            "sites.json",
            "strip/status.tif",
            "strip/depth.tif",
        ):
            check(
                (args.full / name).read_bytes() == (args.repaired / name).read_bytes(),
                "Restoration mismatch",
            )
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
