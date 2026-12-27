# SPDX-License-Identifier: MIT
"""Sample papyrus at signed physical depths. NumPy only, no network access."""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results/physical"
EXAMPLE = "20250928235954-1"
INDEX = "ace616a262b42eb48af6cd1b832c2ee1836c614259c25b3cec738a5e74904e73"
VOXEL = 9.362
STEPS = np.arange(-10, 11)
DEPTH = (4 * STEPS + 0.5) * 2.399
CREDIT = "Vesuvius Challenge and contributors, CC BY-NC 4.0. Crops, sampling and comparisons by OpenAI Codex."


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def catalog():
    raw = (ROOT / "index.json").read_bytes().replace(b"\r\n", b"\n")
    require(digest(raw) == INDEX, "Changed index.json. Use the matching kit.")
    return json.loads(raw)["sites"]


def example(site=EXAMPLE):
    record = catalog().get(site)
    require(record is not None, "Unknown site. See --list.")
    data = (ROOT / record["file"]).read_bytes()
    require(digest(data) == record["sha256"], "Changed example bytes.")
    with np.load(BytesIO(data), allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def real(a):
    return np.asarray(a).dtype.kind in "fiu"


def reslice(ct, origin_zyx, xyz, normals, *, voxel_um, depth_um):
    """Return float32 [plane,row,col] and its boolean support.

    ct is a ZYX uint8 block from an isotropic volume. Supply global XYZ
    voxel coordinates, signed XYZ unit normals and depths in micrometers.
    Holes and incomplete eight-neighbor footprints are NaN with False.
    Choose a tile that fits memory. The output alone costs 5 bytes/sample.
    """
    ct = np.asarray(ct)
    origin = np.asarray(origin_zyx)
    require(
        ct.dtype == np.uint8 and ct.ndim == 3 and min(ct.shape) >= 2,
        "Expected a 3D uint8 ZYX block.",
    )
    require(
        origin.shape == (3,)
        and origin.dtype.kind in "iu"
        and (origin >= 0).all()
        and (origin <= 2**31).all(),
        "Origin must be three nonnegative voxel indices in ZYX order.",
    )
    require(real(xyz) and real(normals), "Supply real XYZ and signed normals.")
    points = np.asarray(xyz, np.float64)
    normal = np.asarray(normals, np.float64)
    require(
        points.ndim == 3
        and points.shape[-1] == 3
        and min(points.shape) > 0
        and points.shape == normal.shape,
        "XYZ and normals must both be rows × columns × 3.",
    )
    require(
        real(voxel_um)
        and np.ndim(voxel_um) == 0
        and np.isfinite(voxel_um)
        and float(voxel_um) > 0,
        "Use a positive voxel size in micrometers.",
    )
    require(real(depth_um), "Use signed physical depths.")
    depths = np.asarray(depth_um, dtype=np.float64)
    require(
        depths.ndim == 1 and depths.size and np.isfinite(depths).all(),
        "Use a nonempty vector of finite depths.",
    )
    positions = (points >= 0).all(axis=-1) & np.isfinite(points).all(axis=-1)
    usable = positions & np.isfinite(normal).all(axis=-1)
    lengths = np.linalg.norm(normal[usable], axis=-1)
    require(
        (np.abs(lengths - 1) < 1e-5).all(),
        "Normals must have unit length. Use NaN for missing normals.",
    )
    require(usable.any(), "No finite surface positions with normals.")
    images = np.full((len(depths), *usable.shape), np.nan, dtype=np.float32)
    limit = np.asarray(ct.shape[::-1]) - 1
    valid = np.zeros(images.shape, dtype=bool)
    for k, d in enumerate(depths / float(voxel_um)):
        point = points[usable] + normal[usable] * d - origin[::-1]
        valid[k, usable] = ((point >= 0) & (point < limit)).all(axis=1)
        p = point[valid[k, usable]]
        base = np.floor(p).astype(np.intp)
        x, y, z = base.T
        dx, dy, dz = (p - base).T

        def plane(i, x=x, y=y, dx=dx, dy=dy):
            a = (1 - dx) * ct[i, y, x] + dx * ct[i, y, x + 1]
            b = (1 - dx) * ct[i, y + 1, x] + dx * ct[i, y + 1, x + 1]
            return (1 - dy) * a + dy * b

        images[k, valid[k]] = (1 - dz) * plane(z) + dz * plane(z + 1)
    return images, valid


def draw(data, depths=DEPTH, normal=None):
    return reslice(
        data["ct"],
        data["origin_zyx"],
        data["xyz"],
        data["normals"] if normal is None else normal,
        voxel_um=VOXEL,
        depth_um=depths,
    )


def rounded(image):
    return np.rint(np.nan_to_num(image)).astype(np.uint8)


def layers(data):
    """Reconstruct first. The historical reference never enters interpolation."""
    image, valid = draw(data)
    require(valid.any(), "The CT block does not cover the surface.")
    require(
        np.array_equal(rounded(image)[valid], data["layers"][valid]),
        "Reconstruction differs from the supplied reference.",
    )
    return image, valid


def local_normals(xyz):
    """Match bounded_render.geometry on the complete 65-square examples."""
    row, col = np.gradient(xyz, axis=(0, 1))
    n = np.cross(col, row)
    return n / np.linalg.norm(n, axis=2, keepdims=True)


def compare(data):
    """On common support, compare quantized samples to the published array."""
    image, valid = layers(data)
    out = {
        "requested": int(valid.size),
        "supported": int(valid.sum()),
        "exact": int(valid.sum()),
    }

    def stats(indices, variants):
        ref = data["layers"][indices]
        common = np.logical_and.reduce([np.isfinite(x) for x in variants.values()])
        result = {"common": int(common.sum()), "requested": int(common.size)}
        require(common.any(), "No common samples.")
        for method, value in variants.items():
            error = np.abs(rounded(value)[common].astype(np.int16) - ref[common])
            result[method] = {
                "supported": int(np.isfinite(value).sum()),
                "different": int(np.count_nonzero(error)),
                "absolute_error_sum": int(error.sum()),
                "at_least_10": int((error >= 10).sum()),
            }
        return result

    matched = image
    integer = draw(data, STEPS * VOXEL)[0]
    out["signed"] = stats(
        slice(None),
        {"physical": matched, "integer": integer, "opposite": integer[::-1]},
    )
    out["phase"] = stats(
        slice(None),
        {
            "physical": matched,
            "integer": integer,
            "opposite": integer[::-1],
            "zero_center": draw(data, STEPS * 9.596)[0],
        },
    )
    k = slice(6, 15)
    local = draw(data, STEPS[k] * VOXEL, local_normals(data["xyz"]))[0]
    out["local"] = stats(
        k, {"physical": matched[k], "reversed": local[::-1], "as_saved": local}
    )
    return out


def cohort():
    sites = {key: compare(example(key)) for key in catalog()}

    def combine(items):
        if isinstance(items[0], dict):
            return {k: combine([v[k] for v in items]) for k in items[0]}
        return sum(items)

    return {
        "credit": CREDIT,
        "scope": "Reproduction against previously rendered PHerc0814 samples. No fresh region, ink, quality or anatomical inference.",
        "index": INDEX,
        "summary": combine(list(sites.values())),
        "sites": sites,
    }


def save(path, data, site):
    image, valid = layers(data)
    with path.open("xb") as f:
        np.savez(
            f,
            image=image,
            valid=valid,
            depth_um=DEPTH,
            voxel_um=VOXEL,
            origin_zyx=data["origin_zyx"],
            xyz=data["xyz"],
            normals=data["normals"],
            site=site,
            credit=CREDIT,
        )
    return int(valid.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", default=EXAMPLE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true")
    mode.add_argument(
        "--audit", action="store_true", help="Print all paired measurements as JSON."
    )
    mode.add_argument(
        "--compare",
        type=Path,
        help="Check a registered patch or a local 21-plane TIFF/NPY against the selected example.",
    )
    mode.add_argument(
        "--out",
        type=Path,
        help="Create a new floating-point replay with its support mask.",
    )
    mode.add_argument(
        "--viewer", type=Path, help="Write the selected site as an offline HTML viewer."
    )
    args = parser.parse_args()
    if args.list:
        for name, info in catalog().items():
            print(name, *info["origin_rc"])
        return
    if args.audit:
        print(json.dumps(cohort(), indent=2, allow_nan=False))
        return
    data = example(args.site)
    if args.compare is not None:
        from physical_import import compare_stack, load_stack

        stack, info = load_stack(
            args.compare,
            site=args.site,
            origin_rc=catalog()[args.site]["origin_rc"],
            xyz=data["xyz"],
            normals=data["normals"],
            stack_sha256=catalog()[args.site]["aligned_sha256"],
        )
        match = compare_stack(stack, data["layers"])
        print(
            json.dumps(
                {"source": info, "comparison": match, "site": args.site},
                indent=2,
                allow_nan=False,
            )
        )
        if (
            match["status"] != "exact"
            or info["stack_digest_matches"] is False
            or info["full_stack_matches"] is False
        ):
            raise SystemExit(1)
    elif args.out is not None:
        require(args.out.suffix == ".npz", "Choose a new .npz file.")
        print(
            args.site,
            save(args.out, data, args.site),
            "available of",
            data["layers"].size,
        )
    elif args.viewer is not None:
        from physical_view import build

        require(args.viewer.suffix == ".html", "Choose a new .html file.")
        raw = build(args.site)
        with args.viewer.open("xb") as f:
            f.write(raw)
        print(args.site, digest(raw))
    else:
        print(json.dumps(compare(data), indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except FileExistsError:
        raise SystemExit("Output exists. Choose a new name.")
    except (ValueError, OSError) as e:
        raise SystemExit(str(e)) from None
