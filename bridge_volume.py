"""Local crop and native output readers for the PHerc0841 Villa example."""

from __future__ import annotations

import json
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import tifffile

COMMIT = "54e1f07ad8097953035351f4b1db834ee1d59c99"
MODES = ("bicubic", "linear")
SELECT = np.arange(1, 82, 4)
DEPTH_UM = (np.arange(21) * 4 - 39.5) * 2.403
DEPTH = DEPTH_UM / 9.366
STEP = 2.403 / 9.366
CASES = {
    "A": ("20260220213127", [640, 3328]),
    "B": ("20260220214732", [640, 2048]),
    "C": ("20260221022814", [256, 2432]),
}


def require(condition, text):
    if not condition:
        raise ValueError(text)


def digest(a):
    return sha256(np.ascontiguousarray(a)).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def load(folder):
    """Only the complete one-level uncompressed u8 OME-Zarr crops in this kit."""
    meta = read(folder / "crop.json")
    site = meta["site"]
    require(
        site in CASES
        and (meta["segment"], meta["field_rc"]) == CASES[site]
        and meta["sample"] == "PHerc0841"
        and meta["donor"] == "20250821151531"
        and meta["donor_voxel_um"] == 9.366
        and meta["shape_rc"] == [128, 128],
        "Unrecognized example",
    )
    group = folder / "crop.zarr"
    base = group / "0"
    h = read(base / ".zarray")
    shape = meta["donor_shape_zyx"]
    require(
        len(shape) == 3 and all(type(n) is int and 1 < n <= 512 for n in shape),
        "Invalid crop dimensions",
    )
    require(
        h
        == {
            "shape": shape,
            "zarr_format": 2,
            "order": "C",
            "chunks": [64] * 3,
            "compressor": None,
            "filters": None,
            "dimension_separator": ".",
            "fill_value": 0,
            "dtype": "|u1",
        },
        "Expected complete uncompressed C-order uint8 crop",
    )
    (multi,) = read(group / ".zattrs")["multiscales"]
    require(
        read(group / ".zgroup") == {"zarr_format": 2}
        and multi["axes"]
        == [{"name": k, "type": "space", "unit": "micrometer"} for k in "zyx"]
        and multi["datasets"]
        == [
            {
                "path": "0",
                "coordinateTransformations": [{"type": "scale", "scale": [9.366] * 3}],
            }
        ]
        and read(base / ".zattrs") == {"_ARRAY_DIMENSIONS": list("zyx")},
        "Bad axis order or spacing",
    )
    vol = np.empty(shape, np.uint8)
    for k in product(*(range((n + 63) // 64) for n in shape)):
        chunk = base / ".".join(map(str, k))
        require(chunk.stat().st_size == 64**3, "Incorrect Zarr chunk length")
        view = vol[tuple(slice(i * 64, (i + 1) * 64) for i in k)]
        view[:] = np.fromfile(chunk, "u1").reshape((64,) * 3)[
            tuple(map(slice, view.shape))
        ]
    ref = tifffile.imread(folder / "reference.tif")
    require(
        ref.shape == (21, 128, 128)
        and ref.dtype == np.uint8
        and digest(ref) == meta["reference_sha256"]
        and digest(vol) == meta["donor_sha256"],
        "Different CT or reference",
    )
    surf = folder / "surface.tifxyz"
    attr = read(surf / "meta.json")
    grid = np.stack([tifffile.imread(surf / (a + ".tif")) for a in "xyz"], axis=-1)
    require(
        grid.dtype == np.float32
        and grid.ndim == 3
        and digest(grid) == meta["grid_sha256"]
        and attr["format"] == "tifxyz"
        and attr["scale"] == [0.2, 0.2]
        and np.isfinite(grid).all()
        and (grid > 0).all()
        and (grid < np.asarray(shape[::-1]) - 1).all()
        and np.array_equal(
            5 * np.asarray(meta["grid_start_rc"]) + meta["local_rc"], meta["field_rc"]
        ),
        "Grid placement changed",
    )
    return meta, vol, ref


def gather(vol, xyz, normal, depths):
    """Trilinear intensities in float64. The volume is ZYX, fields are XYZ."""
    require(
        vol.dtype == np.uint8
        and vol.ndim == 3
        and xyz.ndim == 3
        and xyz.shape[-1] == 3
        and normal.shape == xyz.shape
        and np.isfinite(xyz).all()
        and np.isfinite(normal).all()
        and np.allclose(np.linalg.norm(normal, axis=-1), 1, rtol=0, atol=2e-6),
        "Invalid local CT or rays",
    )
    p = np.asarray(xyz, np.float64)
    n = np.asarray(normal, np.float64)
    z = np.asarray(depths, np.float64)
    require(
        z.ndim == 1 and 0 < len(z) <= 4096 and np.isfinite(z).all(), "Invalid depths"
    )
    out = np.empty((len(z), *p.shape[:2]), np.float64)
    for plane, d in zip(out, z, strict=True):
        q = p + d * n
        require(
            (q >= 0).all() and (q < np.array(vol.shape[::-1]) - 1).all(),
            "Volume stencil outside stored CT",
        )
        ix = np.floor(q).astype(np.intp)
        x, y, k = np.moveaxis(ix, -1, 0)
        dx, dy, dz = np.moveaxis(q - ix, -1, 0)
        layers = []
        for level in (k, k + 1):
            top = vol[level, y, x] * (1 - dx) + vol[level, y, x + 1] * dx
            bottom = vol[level, y + 1, x] * (1 - dx) + vol[level, y + 1, x + 1] * dx
            layers.append(top * (1 - dy) + bottom * dy)
        plane[:] = layers[0] * (1 - dz) + layers[1] * dz
    return out


def rounded(data):
    require(
        np.isfinite(data).all() and data.min() >= -1e-4 and data.max() <= 255.0001,
        "Missing or invalid intensities",
    )
    return np.rint(np.clip(data, 0, 255)).astype(np.uint8)


def correlation(a, b):
    require(
        a.shape == b.shape
        and a.size > 0
        and np.isfinite(a).all()
        and np.isfinite(b).all(),
        "Incompatible CT",
    )
    x = np.asarray(a, np.float64).ravel()
    y = np.asarray(b, np.float64).ravel()
    x = x - x.mean()
    y = y - y.mean()
    mag = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / mag) if mag else None


def native(folder, meta, mode, which):
    require(
        mode in MODES and which in ("flipped", "unflipped", "centered"),
        "Unknown native setting",
    )
    h = read(folder / "meta.json")
    count, step = (21, STEP * 4) if which == "centered" else (82, STEP)
    flip = which != "unflipped"
    offsets = ((np.arange(count) - (count - 1) / 2) * float(np.float32(step))).astype(
        "<f4"
    )
    require(
        h["villa_commit"] == COMMIT
        and h["shape_chw"] == [count, 128, 128]
        and h["volume_shape_zyx"] == meta["donor_shape_zyx"]
        and h["origin_rc"] == meta["local_rc"]
        and h["level"] == 0
        and h["order"] == 1
        and h["flip"] is flip
        and h["interpolation"] == mode
        and h["dtype"] == "<f4"
        and h["step"] == float(np.float32(step))
        and np.array_equal(h["offsets"], offsets)
        and np.array_equal(h["request_offsets"], -offsets if flip else offsets),
        "Wrong native run or slice layout",
    )
    require(
        all(h[k] == 0 for k in ("missing_rays", "missing_samples", "outside_samples")),
        "Incomplete coverage",
    )
    p, n = [
        np.fromfile(folder / (a + ".f32"), "<f4").reshape(128, 128, 3)
        for a in ("xyz", "normal")
    ]
    data = np.fromfile(folder / "slices.f32", "<f4").reshape(count, 128, 128)
    require(
        np.isfinite(p).all() and np.isfinite(n).all() and np.isfinite(data).all(),
        "Native hole",
    )
    return p, n, offsets, data


def collect(folder, sources, mode):
    """Compute exact-depth target and audit every native sample, including skipped layers."""
    meta, vol, ref = load(folder)
    site = meta["site"]
    arrays = {"reference": ref}
    results = {}
    for which in ("flipped", "unflipped", "centered"):
        src = sources / f"{site}-{mode}-{which}"
        p, n, z, raw = native(src, meta, mode, which)
        if which == "flipped":
            xyz = p.astype(np.float64) + meta["donor_origin_xyz"]
            arrays.update(xyz=xyz, normal=n, target=rounded(gather(vol, p, n, DEPTH)))
        require(
            np.array_equal(
                p.astype(np.float64) + meta["donor_origin_xyz"], arrays["xyz"]
            )
            and np.array_equal(-n if which == "unflipped" else n, arrays["normal"]),
            "Inconsistent rays",
        )
        check = gather(vol, p, n, z)
        delta = abs(check - raw)
        pages = rounded(raw)
        error = abs(pages.astype(np.int16) - rounded(check))
        arrays[which] = pages if len(z) == 21 else pages[SELECT]
        results[which] = {
            "samples": raw.size,
            "volume_sha256": digest(pages),
            "max_float_error": float(delta.max()),
            "mean_float_error": float(delta.mean()),
            "changed": int(np.count_nonzero(error)),
            "max_byte_error": int(error.max()),
        }
    for k in ("flipped", "unflipped", "centered", "target"):
        e = abs(arrays[k].astype(np.int16) - arrays["target"])
        results.setdefault(k, {}).update(
            mae_to_target=float(e.mean()),
            max_to_target=int(e.max()),
            changed_to_target=int(np.count_nonzero(e)),
            reference_corr=correlation(arrays[k], ref),
        )
    return arrays, results
