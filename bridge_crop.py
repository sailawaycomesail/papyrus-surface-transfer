"""Export compact, contiguous PHerc0841 donor crops for the native Villa renderer."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import tifffile

from eight_grid import DONOR, DONOR_ZYX, FINE, SAMPLE, SCALE, SEGMENTS
from eight_grid import ROOT as EIGHT
from eight_patch import grid
from eight_render import META, access, layer, load_box, scan
from mesh import save_grid
from nine_render import require

SITES = {
    "A": (SEGMENTS[0], (640, 3328)),
    "B": (SEGMENTS[1], (640, 2048)),
    "C": (SEGMENTS[2], (256, 2432)),
}
HOST = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
SIDE = 128
CHUNK = 64


def pin(data):
    return sha256(data).hexdigest()


def dump(path, data):
    path.write_bytes(
        (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    )


def save_volume(folder, data, voxel_um=9.366):
    """One level of OME-Zarr 0.4, relative to the local crop origin."""
    require(
        data.ndim == 3 and data.dtype == np.uint8 and min(data.shape) > 1,
        "Need nonempty ZYX uint8 data",
    )
    base = folder / "0"
    base.mkdir(parents=True)
    dump(folder / ".zgroup", {"zarr_format": 2})
    dump(
        folder / ".zattrs",
        {
            "multiscales": [
                {
                    "name": "PHerc0841 donor crop"
                    if voxel_um == 9.366
                    else "PHerc0009B donor crop",
                    "version": "0.4",
                    "axes": [
                        {"name": a, "type": "space", "unit": "micrometer"}
                        for a in "zyx"
                    ],
                    "datasets": [
                        {
                            "path": "0",
                            "coordinateTransformations": [
                                {"type": "scale", "scale": [voxel_um] * 3}
                            ],
                        }
                    ],
                }
            ]
        },
    )
    dump(
        base / ".zarray",
        {
            "zarr_format": 2,
            "dtype": "|u1",
            "shape": list(data.shape),
            "chunks": [CHUNK] * 3,
            "compressor": None,
            "filters": None,
            "order": "C",
            "fill_value": 0,
            "dimension_separator": ".",
        },
    )
    dump(base / ".zattrs", {"_ARRAY_DIMENSIONS": list("zyx")})
    for k in product(*(range((s + CHUNK - 1) // CHUNK) for s in data.shape)):
        slices = tuple(slice(i * CHUNK, (i + 1) * CHUNK) for i in k)
        a = data[slices]
        frame = np.zeros((CHUNK,) * 3, np.uint8)
        frame[tuple(slice(s) for s in a.shape)] = a
        (base / ".".join(map(str, k))).write_bytes(frame.tobytes())


def crop_grid(g, outside, origin, donor_shape=DONOR_ZYX):
    require(
        g.ndim == 3 and g.shape[-1] == 3 and g.shape[:2] == outside.shape,
        "Bad control grid",
    )
    rc = np.array(origin)
    require(
        rc.shape == (2,)
        and rc.dtype.kind in "iu"
        and (rc >= 0).all()
        and (rc < 10**7).all(),
        "Invalid origin",
    )
    start = rc // 5 - 3
    stop = (rc + SIDE - 1) // 5 + 5
    require((start >= 0).all() and (stop <= g.shape[:2]).all(), "Unsupported grid halo")
    region = tuple(map(slice, start, stop))
    sub = g[region]
    require(
        np.isfinite(sub).all() and sub.min() >= 0 and not outside[region].any(),
        "Incomplete source or donor grid",
    )
    # Keep complete scan stencils for a ±10.4 voxel stack, plus the control halo.
    lo = np.floor(sub.min(axis=(0, 1))).astype(int) - 15
    hi = np.ceil(sub.max(axis=(0, 1))).astype(int) + 16
    require(
        (lo >= 0).all()
        and (hi <= donor_shape[::-1]).all()
        and ((hi - lo) <= 512).all(),
        "Crop outside donor or too large",
    )
    relative = (sub.astype(np.float64) - lo).astype("<f4")
    require(
        np.array_equal(relative.astype(np.float64) + lo, sub),
        "Vertex translation lost precision",
    )
    return relative, start, lo, hi


def build(site, folder, fetch=False):
    seg, origin = SITES[site]
    s, start, lo, hi = crop_grid(*grid(seg), origin)
    box = [(lo[::-1] // 64).tolist(), ((hi[::-1] - 1) // 64).tolist()]
    with access(fetch):
        ref, source = layer(seg, origin)
        (vol, base), pins = load_box(scan(), box)
    a = vol[tuple(map(slice, lo[::-1] - base, hi[::-1] - base))].copy()
    require(a.shape == tuple((hi - lo)[::-1]), "Incomplete donor crop")
    record = json.loads((EIGHT / (seg + "-study.json")).read_bytes())
    require(source.items() <= record["layers"].items(), "Reference source changed")
    common = pins.keys() & record["donor"].keys()
    require(
        common and all(pins[k] == record["donor"][k] for k in common),
        "Changed donor blocks",
    )
    folder.mkdir(parents=True)
    save_volume(folder / "crop.zarr", a)
    bbox = [s.min(axis=(0, 1)).tolist(), s.max(axis=(0, 1)).tolist()]
    save_grid(
        folder / "surface.tifxyz",
        s,
        {"type": "seg", "format": "tifxyz", "scale": [SCALE, SCALE]},
        {"bbox": bbox},
    )
    tifffile.imwrite(
        folder / "reference.tif", ref, photometric="minisblack", metadata=None
    )
    require(
        np.array_equal(tifffile.imread(folder / "reference.tif"), ref),
        "Reference readback failed",
    )
    meta = {
        "site": site,
        "sample": SAMPLE,
        "donor": DONOR,
        "fine": FINE,
        "segment": seg,
        "field_rc": list(origin),
        "grid_start_rc": start.tolist(),
        "local_rc": (origin - 5 * start).tolist(),
        "shape_rc": [SIDE, SIDE],
        "donor_origin_xyz": lo.tolist(),
        "donor_shape_zyx": list(a.shape),
        "source": HOST + META["path"],
        "donor_voxel_um": 9.366,
        "donor_chunk_side": 64,
        "donor_sha256": pin(a.tobytes()),
        "donor_chunk_pins": pins,
        "matching_study_chunks": len(common),
        "reference_source": {HOST + k: v for k, v in source.items()},
        "reference_sha256": pin(ref.tobytes()),
        "grid_sha256": pin(s.tobytes()),
        "credit": "Vesuvius Challenge and contributors, CC BY-NC 4.0. Regridded and cropped CT derivatives. See DATA.md.",
    }
    dump(folder / "crop.json", meta)
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("site", choices=SITES)
    p.add_argument("directory", type=Path)
    p.add_argument(
        "--fetch", action="store_true", help="Download missing public scan blocks."
    )
    args = p.parse_args()
    m = build(args.site, args.directory, args.fetch)
    print(args.site, m["local_rc"], m["donor_shape_zyx"], m["donor_sha256"])
