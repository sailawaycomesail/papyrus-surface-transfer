"""Map the PHerc0814 46527 control lattice from 2.399 to 9.362 µm.

The two published TIFXYZ grids have the same dimensions and indexing.
The pooled UV canvas retains five pixels per control interval. Its scale
is distinct from the physical scale in the published t2 grid metadata.
"""

import argparse
import hashlib
import json
import operator
from pathlib import Path

import numpy as np

from cross_geometry import Revision2, _array, _Displacement
from ct import CACHE, fetch
from mesh import FILES, load_grid, valid_mask

ROOT = Path(__file__).resolve().parent / "results" / "replica"
SAMPLE = "PHerc0814"
SEG = SAMPLE + "/segments/20260226000000-46527_2um_try2/"
GRID = SEG + "mesh/20260226000000-on-20260309142202-2.399um.tifxyz/"
T2 = SEG + "mesh/20260226000000-on-20250804134230-9.362um-t2.tifxyz/"
LAYERS = SEG + "surface-volumes/2.399um-0.22m-78keV-volume-20260309142202.zarr/"
MOVING = "20260309142202-2.399um-0.2m-78keV-masked.zarr"
FIXED = "20250804134230-9.362um-1.2m-113keV-masked.zarr"
META = SAMPLE + "/volumes/" + MOVING + "/0/.zarray"
TRANSFORM = SAMPLE + "/transforms/20260309142202-to-20250804134230-r2/"
WARP = TRANSFORM + "fit/transform.json"
PAIR = TRANSFORM + "pair.json"
SHAPE = (426, 691)
EXTENT = (2130, 3455)


def _read(key):
    return json.loads((CACHE / key).read_bytes())


class ReplicaRevision2(Revision2):
    """Use the same normalized residuals and batching with the PHerc0814 identity."""

    def __init__(self, transform, batch=8192):
        self.batch = operator.index(batch)
        if self.batch < 1:
            raise ValueError("Nonpositive batch size")
        if transform["fixed_volume"] != FIXED or transform["schema_version"] != "1.3.0":
            raise ValueError("Wrong PHerc0814 calibration")
        d = transform["deformation"]
        if (d.get("model"), d.get("kernel")) != ("thin-plate-spline", "-r"):
            raise ValueError("Unexpected displacement model")
        self.matrix = _array(transform["transformation_matrix"], (3, 4))
        inv = np.linalg.inv(self.matrix[:, :3])
        self._reverse = np.column_stack((inv, -inv @ self.matrix[:, 3]))
        self._forward_field = _Displacement(d)
        self._reverse_field = _Displacement(d["inverse"])


def _check_pins(download):
    pins = json.loads((ROOT / "sources.json").read_text())
    keys = [
        PAIR,
        WARP,
        META,
        LAYERS + ".zattrs",
        LAYERS + "2/.zarray",
        *(folder + f for folder in [GRID, T2] for f in FILES),
    ]
    for key in keys:
        data = fetch(key) if download else (CACHE / key).read_bytes()
        if hashlib.sha256(data).hexdigest() != pins[key]:
            raise ValueError("Changed geometry or metadata " + key)


def original(download=True):
    """Return the original fine grid and moving-to-fixed transform. No raster reads."""
    _check_pins(download)
    pair = _read(PAIR)
    dims = _read(META)["shape"]
    attrs = _read(LAYERS + ".zattrs")
    lev = _read(LAYERS + "2/.zarray")
    g, meta = load_grid(CACHE / GRID)
    if not (
        pair["pair"] == "PHerc0814-20260309142202-to-20250804134230"
        and pair["moving"]["url"].endswith("/" + MOVING + "/")
        and pair["fixed"]["url"].endswith("/" + FIXED + "/")
        and pair["coarse_side"] == "fixed"
        and pair["sampling"]["fine_shape"] == dims
        and (g[valid_mask(g)] < np.array(dims)[::-1]).all()
        and g.shape == (*SHAPE, 3)
        and meta["scale"] == [0.05, 0.05]
        and attrs["canvas_size"] == [4 * EXTENT[1], 4 * EXTENT[0]]
        and attrs["multiscales"][0]["metadata"]["downsampling_method"] == "mean"
        and lev["shape"] == [109, *EXTENT]
        and lev["chunks"] == [109, 128, 128]
        and lev["compressor"] is None
        and lev["dtype"] == "|u1"
        and lev["order"] == "C"
        and lev["dimension_separator"] == "/"
        and np.array_equal(np.asarray(SHAPE) * 5, EXTENT)
    ):
        raise ValueError(
            "Unexpected 46527 calibration direction, UV lattice or layer metadata"
        )
    return g, ReplicaRevision2(_read(WARP))


def diagnostic(fine, t2, reg):
    ok = valid_mask(fine)
    if fine.shape != t2.shape or not np.array_equal(ok, valid_mask(t2)) or not ok.any():
        raise ValueError("Unequal grids or missing-vertex masks")
    xyz = fine[ok]
    mapped = reg(xyz)
    if not np.array_equal(mapped.astype(np.float32), t2[ok]):
        raise ValueError("Calibrated vertices differ from the published t2 mesh")

    def errors(a, b):
        return (
            np.percentile(np.linalg.norm(a - b, axis=-1), [50, 95, 100])
            .round(9)
            .tolist()
        )

    return {
        "shape_rc": list(ok.shape),
        "valid_vertices": int(ok.sum()),
        "missing_vertices": int((~ok).sum()),
        "exact_validity": True,
        "exact_float32_t2_xyz": True,
        "t2_before_rounding_coarse_voxels_p50_p95_max": errors(mapped, t2[ok]),
        "round_trip_fine_voxels_p50_p95_max": errors(reg.inverse(mapped), xyz),
    }


def native_checks(reader, t2, meta):
    from cross_native import patch
    from demo import native_grid

    grid, valid, header = native_grid(reader, CACHE / T2)
    if not (
        np.array_equal(t2, grid)
        and np.array_equal(valid, valid_mask(t2))
        and header
        == {"shape": list(SHAPE), "uuid": meta["uuid"], "scale": meta["scale"]}
    ):
        raise ValueError("Native readback mismatch")
    # Nine complete regions spanning the surface, with all five within-cell phases.
    origins = [
        (104, 102),
        (46, 331),
        (60, 591),
        (196, 71),
        (196, 331),
        (161, 567),
        (341, 71),
        (311, 316),
        (259, 485),
    ]
    return [
        patch(reader, CACHE / T2, t2, header, i, rc) for i, rc in enumerate(origins)
    ]


def check(download=False, pipeline=None, reader=None):
    fine, reg = original(download)
    t2, meta = load_grid(CACHE / T2)
    if not (
        t2[valid_mask(t2)] < np.array(_read(PAIR)["sampling"]["coarse_shape"])[::-1]
    ).all():
        raise ValueError("Grid outside fixed volume")
    result = diagnostic(fine, t2, reg)
    result.update(
        canvas_rc=list(EXTENT), t2_scale=meta["scale"], pooled_scale=[0.2, 0.2]
    )
    if pipeline is not None:
        from cross_geometry_check import compare_villa

        result["max_abs_component_difference_from_villa"] = compare_villa(
            pipeline, _read(WARP), reg, fine[valid_mask(fine)]
        )
    if reader is not None:
        result["native_t2_patches"] = native_checks(reader, t2, meta)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Populate missing pinned geometry in SCROLL_CACHE",
    )
    parser.add_argument(
        "--villa-pipeline",
        type=Path,
        help="Trusted local Villa foundation/volume-registration/pipeline",
    )
    parser.add_argument(
        "--reader", type=Path, help="Local demo-villa CPU bridge from DEMO.md"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            check(args.fetch, args.villa_pipeline, args.reader),
            indent=2,
            allow_nan=False,
        )
    )
