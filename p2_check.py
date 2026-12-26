"""Check the four designated PHerc0500P2 CT examples offline.

The audit rebuilds geometry and pixels from cached inputs with no project
imports. The published field receipts supply IDs and comparison digests.
"""

import json
import struct
from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import google_crc32c
import numpy as np
import tifffile
from vc_delta3d import Delta3D

BASE = Path(__file__).resolve().parent / "results" / "p2"
PLANSHA = "3bb703c8092bf17fd6d3c17ac8810f06fd41338428c742237665b6543bd83133"
HEADERSHA = "6a3a23d22e403c584ffdd0ed820a4d2a661f5d9776c6fa7865d1a63b63e0c169"
PITCH = {"mid": 4.317, "coarse": 9.362}
STEP = 2.215 * 4
LAYERS = np.arange(-10, 11, dtype=float)
ORDER = ["fine", "mid", "coarse", "point"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return sha256(np.ascontiguousarray(data)).hexdigest()


def pinned(path, expected):
    obj = path.read_bytes()
    require(
        sha256(obj).hexdigest() == expected, f"Unexpected file hash for {path.name}"
    )
    return obj


def vertices(key, plan):
    with ZipFile(BASE / "grids.zip") as z:
        meta = json.loads(z.read("manifest.json"))
        name = meta["geometry"]["targets"][key]["mesh"]
        grid = np.stack(
            [tifffile.imread(BytesIO(z.read(f"{name}/{axis}.tif"))) for axis in "xyz"],
            axis=-1,
        )
        a = json.loads(z.read(name + "/meta.json"))
        require(
            a["scale"] == [0.2, 0.2]
            and digest(grid) == plan["grids"][key]
            and grid.shape == (1238, 694, 3),
            "Incorrect TIFXYZ source or scale",
        )
        return grid.astype(float)


def quad(x):
    return (x[:-1, :-1], x[:-1, 1:], x[1:, :-1], x[1:, 1:])


def correct_orientation(p, n, limit):
    """Check all sixteen quadratics over the full symmetric depth interval."""

    # Recover the quadratic determinant from both extreme depths and zero.
    # For each corner use the cross product of its two incident edge vectors.
    # Its dot product with each ray gives 16 quadratics. Only positive curvature
    # with an interior vertex can beat the smaller endpoint.
    def areas(d):
        tl, tr, bl, br = quad(p + d * n)
        return [
            np.cross(v, h) for v, h in product((bl - tl, br - tr), (tr - tl, br - bl))
        ]

    lower = np.full((len(p) - 1, p.shape[1] - 1), np.inf)
    nominal = lower.copy()
    for v1, v2, v3 in zip(areas(-limit), areas(0.0), areas(limit), strict=True):
        for ray in quad(n):
            l, c, r = (np.sum(v * ray, axis=2) for v in (v1, v2, v3))
            a = (l + r) * 0.5 - c
            b = (r - l) * 0.5
            # Stationary value = c - b*b/(4a).
            z = np.where(
                (a > 0) & (abs(b) < 2 * a),
                c - b * b / (4 * np.where(a > 0, a, 1.0)),
                np.inf,
            )
            lower = np.minimum(lower, np.minimum(z, np.minimum(l, r)))
            nominal = np.minimum(nominal, c)
    return (nominal > 1e-6) & (lower > 1e-6) & (lower > nominal / 10)


def frame(grid, origin, shape, key):
    # Coordinates in the control lattice. Equivalent to averaging four fine centers.
    def axis(start):
        index = (start + np.arange(-2, 130)) * 4
        address = (index + np.mean(np.arange(4) + 0.5)) / 20
        idx = np.floor(address).astype(int)
        return idx, address - idx

    iy, wy = axis(origin[0])
    ix, wx = axis(origin[1])
    require(
        min(iy[0], ix[0]) >= 0
        and iy[-1] + 1 < len(grid)
        and (ix[-1] + 1 < grid.shape[1]),
        "Control query outside the mesh",
    )
    p = np.zeros((132, 132, 3))
    good = np.ones((132, 132), bool)
    for ry in range(2):
        for cx in range(2):
            corner = grid[np.ix_(iy + ry, ix + cx)]
            weight = np.outer((1 - wy, wy)[ry], (1 - wx, wx)[cx])
            good &= (corner >= 0).all(axis=2)
            p += corner * weight[..., None]
    # Central derivatives in the two positive image directions, ordered row then column.
    p[~good] = 0.0
    dr, dc = np.gradient(p, axis=(0, 1))
    cross = np.cross(dr[1:-1, 1:-1], dc[1:-1, 1:-1])
    lengths = np.sqrt(np.sum(cross**2, axis=-1))
    # Each central derivative contains a factor 1/2. The cross product is
    # 1/4 the magnitude of a cross product from unscaled differences.
    eligible = (lengths > 2.5e-7) & good[1:-1, 1:-1]
    for a in (0, 1):
        for s in (-1, 1):
            eligible &= np.roll(good, s, axis=a)[1:-1, 1:-1]
    n = np.zeros_like(cross)
    n[eligible] = cross[eligible] / lengths[eligible, None]
    n[~eligible, 2] = 1.0
    p = p[1:-1, 1:-1]
    limit = (10 + (0.25 if key == "mid" else 0)) * STEP / PITCH[key]
    for sign in (-1, 1):
        xyz = p + sign * limit * n
        eligible &= ((xyz >= 0) & (xyz < np.array(shape[::-1]) - 1)).all(axis=-1)
    ok_quad = correct_orientation(p, n, limit) & np.logical_and.reduce(quad(eligible))
    ok = np.logical_and.reduce(quad(ok_quad))
    require(ok.shape == (128, 128), "Unexpected support shape")
    return p, n, ok, limit


def footprint(p, n, ok, limit, key):
    # Enumerate the full support neighborhood of each retained pixel per 16x16 tile.
    cells = set()
    offsets = (
        np.array(list(product((-1, 0, 1), repeat=2)))
        if key == "mid"
        else np.array([[0, 0]])
    )
    for a, b in product(range(0, 128, 16), repeat=2):
        pos = np.argwhere(ok[a : a + 16, b : b + 16]) + [a + 1, b + 1]
        if not len(pos):
            continue
        ij = (pos[:, None, :] + offsets[None, :, :]).reshape(-1, 2)
        raw = p[ij[:, 0], ij[:, 1]]
        radius = limit * abs(n[ij[:, 0], ij[:, 1]])
        low = np.floor((raw - radius).min(axis=0)).astype(int) // 64
        high = (np.floor((raw + radius).max(axis=0)).astype(int) + 1) // 64
        cells.update(
            product(
                *(range(x, y + 1) for x, y in zip(low[::-1], high[::-1], strict=True))
            )
        )
    return sorted(tuple(map(int, c)) for c in cells)


def load(cache, meta, keys, blanks):
    path = cache / meta["path"] / "0"
    m = json.loads(pinned(path / "zarr.json", meta["sha256"]))
    require(
        m["shape"] == meta["shape"]
        and m["data_type"] == "uint8"
        and m["fill_value"] == 0,
        "Unexpected volume metadata",
    )
    require(
        m["chunk_grid"]["configuration"]["chunk_shape"] == [1024] * 3,
        "Unexpected shard shape",
    )
    cfg = m["codecs"][0]["configuration"]
    require(
        cfg["chunk_shape"] == [64] * 3 and cfg["index_location"] == "end",
        "Expected end-indexed 64-cubes",
    )
    require(cfg["codecs"][1]["name"] == "vc-delta3d", "Wrong CT codec")

    @lru_cache(maxsize=20)
    def index(k):
        data = Path(str(k) + ".-65540").read_bytes()
        if not data:
            return None
        require(
            len(data) == 65540
            and google_crc32c.value(data[:-4])
            == struct.unpack_from("<I", data, 65536)[0],
            "Invalid cached shard index",
        )
        return data

    lower = np.min(keys, axis=0)
    dims = 1 + np.max(keys, axis=0) - lower
    require(np.prod(dims) < 500, "Excessive local CT block")
    # Missing voxel sentinel makes any stencil outside the decoded union fail.
    volume = np.full(tuple(dims * 64), -1, np.int16)
    pins = {}
    for key in keys:
        shard = path / "c" / str(key[0] // 16) / str(key[1] // 16) / str(key[2] // 16)
        idx = index(shard)
        blank = idx is None
        if not blank:
            entry = ((key[0] % 16) * 256 + (key[1] % 16) * 16 + key[2] % 16) * 16
            start, size = struct.unpack_from("<QQ", idx, entry)
            blank = start == 2**64 - 1
        if blank:
            cube = np.zeros((64, 64, 64), np.uint8)
            blanks.append(key)
        else:
            raw = Path(f"{shard}.{start}-{start + size - 1}").read_bytes()
            require(len(raw) == size, "Truncated cached chunk")
            cube = np.frombuffer(Delta3D().decode(raw), np.uint8).reshape(64, 64, 64)
        pins[",".join(map(str, key))] = digest(cube)
        loc = (np.array(key) - lower) * 64
        volume[tuple(slice(z, z + 64) for z in loc)] = cube
    return volume, lower * 64, pins


def tri(volume, xyz, offset):
    require(np.isfinite(xyz).all(), "Nonfinite CT lookup")
    q = xyz[:, ::-1] - offset
    idx = np.floor(q).astype(int)
    require(
        np.all(idx >= 0) and np.all(idx + 1 < volume.shape),
        "Trilinear stencil outside block",
    )
    fr = q - idx
    z, y, x = idx.T

    def plane(depth):
        def row(row_id):
            a, b = (
                volume[z + depth, y + row_id, x],
                volume[z + depth, y + row_id, x + 1],
            )
            require(
                (a >= 0).all() and (b >= 0).all(), "Stencil enters an undecoded cube"
            )
            return a + np.subtract(b, a, dtype=np.float64) * fr[:, 2]

        lo, hi = row(0), row(1)
        return lo + (hi - lo) * fr[:, 1]

    a, b = plane(0), plane(1)
    return (a + (b - a) * fr[:, 0]).astype("f4")


def render(volume, offset, p, n, keep, key, average):
    # Tensor-product midpoint rule. Four lateral positions use weights 9,3,3,1
    # on the already normalized rays. Do not normalize the interpolated direction.
    rr, cc = np.nonzero(keep)
    r, c = rr + 1, cc + 1

    def shift(x, dy, dx):
        if not average:
            return x[r, c]
        return (
            9 * x[r, c] + 3 * x[r + dy, c] + 3 * x[r, c + dx] + x[r + dy, c + dx]
        ) / 16

    values = np.zeros((21, len(r)))
    signs = (-1, 1) if average else (0,)
    for dy, dx in product(signs, repeat=2):
        center, normal = shift(p, dy, dx), shift(n, dy, dx)
        for s in signs:
            for j, d in enumerate(LAYERS):
                v = center + (d + s / 4) * STEP / PITCH[key] * normal
                values[j] += tri(volume, v, offset)
    result = np.zeros((21, *keep.shape), dtype=np.uint8)
    result[:, keep] = np.rint(values / (8 if average else 1)).astype(np.uint8)
    return result


def fine_layer(cache, layers, info):
    for k, h in layers.items():
        header = json.loads(pinned(cache / k, h))
        if k.endswith(".zattrs"):
            require(
                header["slice_step"] == 1
                and header["num_slices"] == 118
                and header["note_axes_order"].startswith("ZYX"),
                "Unexpected layer convention",
            )
            require(
                header["multiscales"][0]["datasets"][2]["coordinateTransformations"][0][
                    "scale"
                ]
                == [2.215, 8.86, 8.86],
                "Different layer scale",
            )
        else:
            require(
                header["shape"] == [118, 6190, 3470]
                and header["chunks"] == [118, 128, 128],
                "Incorrect full layer extent",
            )
            base = k.removesuffix(".zarray")
    y, x = info["origin"]
    require(y % 128 == x % 128 == 0, "Expected a whole level-2 field")
    key = base + f"0/{y // 128}/{x // 128}"
    require(list(info["fine"]) == [key], "Unexpected fine layer key")
    raw = np.frombuffer(pinned(cache / key, info["fine"][key]), np.uint8).reshape(
        118, 128, 128
    )
    return pooled(raw)


def pooled(raw):
    """Use the central 84 fine pages and integer nearest-even rounding."""
    require(
        raw.dtype == np.uint8 and raw.ndim == 3 and len(raw) == 118,
        "Expected 118 uint8 planes",
    )
    # Fine page centers at 0..117 have center 58.5. Keep groups with means
    # 18.5, 22.5, ..., 98.5, from an unshifted symmetric 84-plane window.
    target = np.arange(118) - 58.5
    pages = []
    for z in range(-10, 11):
        pick = np.flatnonzero(abs(target - z * 4) < 2)
        require(
            len(pick) == 4 and np.mean(target[pick]) == z * 4,
            "Fine grouping is not centered",
        )
        v = raw[pick].sum(axis=0, dtype=np.uint16)
        # Integer ties to even, independently of float conversions.
        a, b = v // 4, v % 4
        img = (a + (b > 2) + ((b == 2) & ((a % 2) == 1))).astype(np.uint8)
        pages.append(img)
    return np.stack(pages)


def corr(x, y):
    a = x.astype(np.float64).ravel()
    b = y.astype(np.float64).ravel()
    a -= a.mean()
    b -= b.mean()
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    require(scale > 0, "A designated stack has no contrast")
    return round(float(a @ b / scale), 10)


def quadrature_scale(n, keep):
    """Bound the physical effect of retaining the bilinearly mixed direction."""
    r, c = np.nonzero(keep)
    r += 1
    c += 1
    vectors = []
    for dy, dx in product((-1, 1), repeat=2):
        # Observe the four interpolated directions without re-normalizing them.
        batch = (
            9 * n[r, c] + 3 * n[r + dy, c] + 3 * n[r, c + dx] + n[r + dy, c + dx]
        ) / 16
        vectors.append(np.linalg.norm(batch, axis=-1))
    length = np.concatenate(vectors)
    require(
        np.all(length > 0) and length.max() < 1 + 1e-12,
        "Invalid quarter-step directions",
    )
    return {
        "rays": int(length.size),
        "minimum_norm": round(float(length.min()), 10),
        "maximum_outer_shortening_um": round(float((1 - length.min()) * 90.815), 10),
    }


def check(i, row, meta, grids, fields, cache, study, geometry_only):
    origin = row["origin"]
    entry = {"index": i, "origin": origin, "conditions": {}}
    if not geometry_only:
        info = study["fields"][i]
        require(
            info == read(fields / f"{i:03}.json"),
            f"Different input receipt at field {i}",
        )
        with np.load(fields / f"{i:03}.npz", allow_pickle=False) as data:
            require(set(data.files) == {"ct", "valid"}, "Unexpected stored fields")
            ct = data["ct"]
            valid = data["valid"]
        require(
            ct.shape == (4, 21, 128, 128) and ct.dtype == np.uint8,
            "Incorrect CT format",
        )
        require(
            valid.shape == (4, 128, 128) and valid.dtype == bool,
            "Incorrect usable mask format",
        )
        require(
            info["origin"] == origin
            and info["ct"] == digest(ct)
            and info["valid"] == digest(valid),
            "Field hash or origin mismatch",
        )
        fine = fine_layer(cache, meta["layers"], info)
        fine_mask = (fine[2:-2] != 0).any(axis=0)
        require(
            valid.sum(axis=(1, 2)).tolist() == info["usable"],
            "Different usable-ray counts",
        )
        require(
            np.array_equal(fine, ct[0]) and np.array_equal(fine_mask, valid[0]),
            "Fine reference or mask mismatch",
        )
        entry["fine_bytes"] = fine.size
        entry["fine_valid"] = int(fine_mask.sum())
    for key in ("mid", "coarse"):
        p, n, ok, limit = frame(grids[key], origin, meta[key]["shape"], key)
        addr = footprint(p, n, ok, limit, key)
        require(
            len(addr) == row[key]["n_keys"]
            and digest(np.asarray(addr, dtype="<i4")) == row[key]["keys"],
            f"Incorrect {key} footprint at field {i}",
        )
        require(
            digest(ok) == row[key]["valid"],
            f"Incorrect {key} ray support at field {i}",
        )
        section = {"geometry_ok": int(ok.sum()), "tiles": len(addr)}
        if key == "mid":
            section["quadrature_scale"] = quadrature_scale(n, ok)
        entry["conditions"][key] = section
        if geometry_only:
            continue
        blanks = []
        vol, offset, pins = load(cache, meta[key], addr, blanks)
        require(
            all(study["native"][key][k] == v for k, v in pins.items()),
            f"Changed {key} CT block at field {i}",
        )
        section["blank_tiles"] = len(blanks)
        # Concatenated ASCII SHA-256 strings, ordered by numeric Z, Y and X.
        section["chunk_pins_sha256"] = digest(np.array(list(pins.values()), "S64"))
        for name in ("mid", "point") if key == "mid" else ("coarse",):
            k = ORDER.index(name)
            a = render(vol, offset, p, n, ok, key, name == "mid")
            expected = ok & (a[2:-2] != 0).any(axis=0)
            require(
                np.array_equal(expected, valid[k]),
                f"Incorrect {name} mask at field {i}",
            )
            diff = np.abs(a.astype(np.int16) - ct[k])
            shared = expected & fine_mask
            f = fine[:, shared]
            b = a[:, shared]
            section[name] = {
                "n": int(a.size),
                "valid": int(expected.sum()),
                "changed": int(np.count_nonzero(diff)),
                "max_error": int(diff.max()),
                "forward_reverse_ncc": [corr(f, b), corr(f, b[::-1])],
            }
            require(
                np.array_equal(ct[k], a),
                f"Rendered {name} CT differs at field {i} for {np.count_nonzero(diff)} samples",
            )
            positive, negative = section[name]["forward_reverse_ncc"]
            require(
                positive > negative,
                f"Inverted or ambiguous {name} depth at field {i}",
            )
        if key == "mid":
            section["different_point_and_average"] = int(np.sum(ct[1] != ct[3]))
        del vol
    return entry


def assess(fields=None, cache=None, study_path=None, *, geometry_only=False):
    """Reconstruct the four preselected fields. No network access or class inputs."""
    if not geometry_only:
        require(fields is not None and cache is not None, "Specify fields and cache")
        fields, cache = Path(fields), Path(cache)
    plan = json.loads(pinned(BASE / "plan.json", PLANSHA))
    meta = json.loads(pinned(BASE / "volumes.json", HEADERSHA))
    require(plan["order"] == ORDER and len(plan["examples"]) == 4, "Wrong example plan")
    grids = {key: vertices(key, plan) for key in PITCH}
    study = None
    if not geometry_only:
        study = read(
            Path(study_path) if study_path is not None else BASE / "study.json"
        )
        require(
            study["plan"] == PLANSHA
            and study["order"] == ORDER
            and len(study["fields"]) == len(plan["fields"]),
            "Unexpected CT study",
        )
    cases = []
    for i, r in enumerate(plan["fields"]):
        if r["origin"] not in plan["examples"]:
            continue
        cases.append(check(i, r, meta, grids, fields, cache, study, geometry_only))
    require(len(cases) == 4, "Missing example")
    totals = {}
    if not geometry_only:
        donor = [
            f["conditions"][a][b]
            for f in cases
            for a, b in (("mid", "mid"), ("mid", "point"), ("coarse", "coarse"))
        ]
        totals = {
            "ct_bytes": sum(c["fine_bytes"] for c in cases)
            + sum(m["n"] for m in donor),
            "mask_pixels": len(cases) * 4 * 128 * 128,
            "mismatches": sum(m["changed"] for m in donor),
            "different_mid_and_point": sum(
                q["conditions"]["mid"]["different_point_and_average"] for q in cases
            ),
            "native_samples": sum(
                (8 if b == "mid" else 1) * 21 * f["conditions"][a]["geometry_ok"]
                for f in cases
                for a, b in (("mid", "mid"), ("mid", "point"), ("coarse", "coarse"))
            ),
            "minimum_forward_ncc": min(m["forward_reverse_ncc"][0] for m in donor),
            "maximum_reversed_ncc": max(m["forward_reverse_ncc"][1] for m in donor),
        }
    return {
        "index_base": 0,
        "plan_sha256": PLANSHA,
        "totals": totals,
        "geometry_only": geometry_only,
        "fields": cases,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fields", type=Path, help="Directory of rendered NNN.npz and NNN.json files"
    )
    parser.add_argument("--cache", type=Path, help="Existing CT and layer cache")
    parser.add_argument(
        "--study", type=Path, help="CT study record, default results/p2/study.json"
    )
    parser.add_argument(
        "--geometry-only",
        action="store_true",
        help="Check frames and chunk plans without CT inputs",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--out", type=Path, help="Write a new JSON receipt")
    group.add_argument(
        "--verify",
        action="store_true",
        help="Compare with the published four-field CT receipt",
    )
    args = parser.parse_args()
    if args.geometry_only and args.verify:
        parser.error("Use --verify with the complete CT replay")
    if not args.geometry_only and (args.fields is None or args.cache is None):
        parser.error("Specify --fields and --cache or choose --geometry-only")
    result = assess(
        args.fields, args.cache, args.study, geometry_only=args.geometry_only
    )
    if args.out:
        with args.out.open("x") as f:
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), file=f)
    if args.verify:
        require(result == read(BASE / "check.json"), "Different CT replay")
    print(
        json.dumps(
            result if args.geometry_only else result["totals"],
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
