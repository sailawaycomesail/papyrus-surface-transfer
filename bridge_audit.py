"""Offline source audit of the three PHerc0841 local Villa examples.

Run in a full checkout with the SCROLL_CACHE used to build the crops.
Only the pinned parent grids, study ledgers and original cached sources are read.
"""

import argparse
import json
from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import tifffile

import eight_audit as old
from ct import BASE, CACHE
from eight_audit import checked, digest, require

# The original study did not need every chunk in the rectangular exports.
# These additional pins cover the complete ledger of decoded 64-cubes at each site.
SITES = {
    "A": (
        "20260220213127",
        [640, 3328],
        "a9dce051bf5a008bf79dda352d30f92826abbfe875faca29508e8766a673308e",
    ),
    "B": (
        "20260220214732",
        [640, 2048],
        "a6b08a1643e42376c7c808be0bfe0220e45d51ae8589e711e8c5a7175d4a988b",
    ),
    "C": (
        "20260221022814",
        [256, 2432],
        "2429f0ec8d41e94308553fd44f70ec4919f5dbbaa4688a6c2da0280c97e8e540",
    ),
}


def read(path):
    return json.loads(path.read_bytes())


def reference(raw, stored):
    """Four-plane means. Integer arithmetic handles ties without float rounding."""
    a = np.frombuffer(raw, "u1").reshape(109, 128, 128)
    sums = sum(a[i : i + 84 : 4].astype(np.uint16) for i in range(13, 17))
    half = (sums % 4) == 2
    up = half & (sums % 8 == 6)
    wanted = (sums // 4) + ((sums % 4 > 2) | up)
    require(
        stored.dtype == np.uint8 and np.array_equal(wanted, stored),
        "Different reference pooling",
    )
    return {
        "reference_voxels": stored.size,
        "ties_up": int(up.sum()),
        "ties_down": int(half.sum() - up.sum()),
    }


def check_grid(folder, meta, parent, off):
    """Recover the full-resolution donor coordinates and compare the surrounding controls."""
    origin = np.asarray(meta["field_rc"])
    begin = np.asarray(meta["grid_start_rc"])
    shift = np.asarray(meta["donor_origin_xyz"])
    local = np.asarray(meta["local_rc"])
    require(
        all(
            x.dtype.kind in "iu" and x.shape == (n,)
            for x, n in ((begin, 2), (shift, 3), (local, 2))
        ),
        "Noninteger origin",
    )
    cells = (2 * origin[:, None] + 2 * np.arange(128) + 1) // 10
    # Each enclosing cell needs both endpoints, plus three more controls per side.
    end = cells[:, -1] + 5
    require(
        np.array_equal(begin, cells[:, 0] - 3)
        and np.array_equal(5 * begin + local, origin)
        and np.all(begin >= 0)
        and np.all(end <= parent.shape[:2]),
        "Wrong crop phase or halo",
    )
    region = tuple(map(slice, begin, end))
    source = parent[region]
    require(
        not off[region].any() and np.all(source >= 0), "Hole or outside-fine control"
    )
    require(
        {f.name for f in folder.iterdir()} == {"x.tif", "y.tif", "z.tif", "meta.json"},
        "Unexpected surface members",
    )
    grid = np.stack([tifffile.imread(folder / (k + ".tif")) for k in "xyz"], axis=-1)
    header = read(folder / "meta.json")
    require(
        grid.dtype == np.float32
        and digest(grid) == meta["grid_sha256"]
        and header["scale"] == [0.2, 0.2]
        and header["format"] == "tifxyz"
        and header["type"] == "seg"
        and not header.get("components")
        and header["bbox"] == [grid.min((0, 1)).tolist(), grid.max((0, 1)).tolist()],
        "Invalid local TIFXYZ data or metadata",
    )
    require(
        np.array_equal(grid.astype(float) + shift, source),
        "Non-exact control translation",
    )
    shape = np.asarray(meta["donor_shape_zyx"])
    require(
        shape.dtype.kind in "iu"
        and shape.shape == (3,)
        and np.all((shape > 1) & (shape <= 512))
        and np.array_equal(np.floor(grid.min((0, 1))), [15] * 3)
        and np.array_equal(shape[::-1] - 1 - np.ceil(grid.max((0, 1))), [15] * 3),
        "Wrong donor padding or dimensions",
    )
    # Compare every center, including the previous study's 14-pixel support halo.
    # This is ideal centered bilinear geometry, independent of native float32 rounding.
    expected = old.surface(parent, off, origin)
    y, x = [(np.arange(i - 14, i + 142) + 0.5) / 5 for i in local]
    i, j = np.floor(y).astype(int)[:, None], np.floor(x).astype(int)[None, :]
    v = (y[:, None] - i)[..., None]
    u = (x[None, :] - j)[..., None]
    a = grid.astype(float)
    points = (1 - v) * ((1 - u) * a[i, j] + u * a[i, j + 1]) + v * (
        (1 - u) * a[i + 1, j] + u * a[i + 1, j + 1]
    )
    error = np.linalg.norm(points + shift - expected, axis=-1)
    require(error.max() < 1e-9, "Bilinear halo mismatch")
    return {
        "controls": int(source.size // 3),
        "positions_with_halo": error.size,
        "max_control_error_voxels": 0,
        "max_center_error_voxels": float(error.max()),
        "parent_origin_rc": origin.tolist(),
        "local_origin_rc": local.tolist(),
        "parent_grid_start_rc": begin.tolist(),
        "donor_origin_xyz": shift.tolist(),
    }


def local_bytes(folder, shape):
    """Read the OME array and separately check every unused byte of every edge tile."""
    base = folder / "0"
    (multi,) = read(folder / ".zattrs")["multiscales"]
    require(
        read(folder / ".zgroup") == {"zarr_format": 2}
        and multi["version"] == "0.4"
        and multi["axes"]
        == [{"name": k, "type": "space", "unit": "micrometer"} for k in "zyx"]
        and multi["datasets"]
        == [
            {
                "path": "0",
                "coordinateTransformations": [{"type": "scale", "scale": [9.366] * 3}],
            }
        ]
        and read(base / ".zattrs") == {"_ARRAY_DIMENSIONS": list("zyx")}
        and read(base / ".zarray")
        == {
            "shape": list(shape),
            "chunks": [64] * 3,
            "zarr_format": 2,
            "order": "C",
            "compressor": None,
            "filters": None,
            "dimension_separator": ".",
            "fill_value": 0,
            "dtype": "|u1",
        },
        "Changed OME axes, sampling or storage",
    )
    extent = (np.asarray(shape) + 63) // 64
    files = {".".join(map(str, k)): k for k in np.ndindex(*extent)}
    require(
        {f.name for f in base.iterdir()} == set(files) | {".zattrs", ".zarray"}
        and {f.name for f in folder.iterdir()} == {"0", ".zattrs", ".zgroup"},
        "Different local Zarr members",
    )
    data = np.empty(shape, "u1")
    for key, address in files.items():
        tile = np.frombuffer((base / key).read_bytes(), "u1").reshape((64,) * 3)
        view = data[tuple(slice(k * 64, k * 64 + 64) for k in address)]
        view[:] = tile[tuple(map(slice, view.shape))]
        require(
            np.count_nonzero(tile) == np.count_nonzero(view), "Nonzero Zarr padding"
        )
    return data, len(files)


def compare_source(data, start, pins, volume):
    """Partition each local axis by *global* chunk boundaries, independently of local tiling."""
    groups = []
    for n, first in zip(data.shape, start, strict=True):
        q, r = np.divmod(np.arange(n) + first, 64)
        groups.append([(int(k), np.where(q == k)[0], r[q == k]) for k in np.unique(q)])
    checked_voxels = 0
    seen = set()
    for parts in product(*groups):
        address, dest, src = zip(*parts, strict=True)
        key = ",".join(map(str, address))
        seen.add(key)
        block = old.block(volume, address, pins[key])
        view = data[np.ix_(*dest)]
        require(
            np.array_equal(view, block[np.ix_(*src)]),
            "Different donor voxels at " + key,
        )
        checked_voxels += view.size
    require(
        checked_voxels == data.size and seen == set(pins), "Incomplete source coverage"
    )


def site(folder, key, archive, cache, sources):
    segment, origin, ledger = SITES[key]
    meta = read(folder / "crop.json")
    require(
        meta["site"] == key
        and meta["sample"] == "PHerc0841"
        and meta["donor"] == "20250821151531"
        and meta["fine"] == "20260319124803"
        and meta["source"] == BASE + sources["path"]
        and meta["segment"] == segment
        and meta["field_rc"] == origin
        and meta["shape_rc"] == [128, 128]
        and meta["donor_voxel_um"] == 9.366
        and meta["donor_chunk_side"] == 64,
        "Different site or volume",
    )
    study = json.loads(
        checked(old.ROOT / (segment + "-study.json"), old.STUDIES[segment])
    )
    require(
        any(r["origin"] == origin for r in study["fields"]), "Not an original field"
    )
    info = json.loads(archive.read("manifest.json"))["geometry"]["segments"][segment]
    parent, off = old.load_grid(archive, info)
    result = check_grid(folder / "surface.tifxyz", meta, parent, off)
    layer = sources["layers"][segment]
    hdr = json.loads(checked(cache / layer["path"] / "2/.zarray", layer["sha256"]))
    require(
        hdr["shape"] == [109, *info["canvas_rc"]] and hdr["chunks"] == [109, 128, 128],
        "Wrong layer lattice",
    )
    path = layer["path"] + f"2/0/{origin[0] // 128}/{origin[1] // 128}"
    pin = study["layers"][path]
    require(
        meta["reference_source"] == {BASE + path: pin},
        "Different pooled reference source",
    )
    stored = tifffile.imread(folder / "reference.tif")
    result.update(reference(checked(cache / path, pin), stored))
    require(digest(stored) == meta["reference_sha256"], "Mismatched reference hash")
    data, n = local_bytes(folder / "crop.zarr", meta["donor_shape_zyx"])
    pins = meta["donor_chunk_pins"]
    require(
        sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest() == ledger,
        "Changed source chunk ledger",
    )
    shared = pins.keys() & study["donor"].keys()
    require(
        len(shared) == meta["matching_study_chunks"]
        and all(pins[k] == study["donor"][k] for k in shared),
        "Earlier study pins differ",
    )
    compare_source(
        data, meta["donor_origin_xyz"][::-1], pins, cache / sources["path"] / "0"
    )
    require(digest(data) == meta["donor_sha256"], "Mismatched local CT hash")
    return {
        **result,
        "segment": segment,
        "source_chunks": len(pins),
        "study_chunks": len(shared),
        "local_tiles": n,
        "donor_voxels": data.size,
        "padding_bytes": n * 64**3 - data.size,
        "donor_sha256": digest(data),
        "reference_sha256": digest(stored),
        "ledger_sha256": ledger,
    }


def audit(root, cache=CACHE):
    old.index.cache_clear()
    old.block.cache_clear()
    sources = json.loads(checked(old.ROOT / "volumes.json", old.VOLUMES))
    checked(cache / sources["path"] / "0/zarr.json", sources["sha256"])
    with ZipFile(BytesIO(checked(old.ROOT / "grids.zip", old.GRIDS))) as z:
        sites = {k: site(root / k, k, z, cache, sources) for k in SITES}
    totals = Counter()
    for r in sites.values():
        totals.update(
            {k: v for k, v in r.items() if type(v) is int and not k.startswith("max_")}
        )
    return {
        "sites": sites,
        "totals": dict(totals),
        "parent_grids_sha256": old.GRIDS,
        "parent_volumes_sha256": old.VOLUMES,
        "parent_studies_sha256": old.STUDIES,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "--root", type=Path, required=True, help="directory containing A, B and C"
    )
    p.add_argument(
        "--cache", type=Path, default=CACHE, help="original SCROLL_CACHE root"
    )
    p.add_argument("-o", "--out", type=Path, help="new JSON receipt")
    args = p.parse_args()
    try:
        result = audit(args.root, args.cache)
        if args.out:
            with args.out.open("x") as out:
                print(
                    json.dumps(result, sort_keys=True, indent=2, allow_nan=False),
                    file=out,
                )
        print("Verified", json.dumps(result["totals"], sort_keys=True))
    except (ValueError, KeyError, OSError, BadZipFile) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
