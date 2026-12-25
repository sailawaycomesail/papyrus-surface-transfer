"""Check the PHerc0139 lattice against a second published TIFXYZ.

The coarse-grid filter is an empirical diagnostic suggested by the two
surfaces. Agreement checks coordinate conventions. Both surfaces can share
the same underlying registration, so this cannot measure CT accuracy.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from cross_geometry import Revision2
from cross_surface import GRID, ROOT, WARP
from ct import CACHE, fetch
from mesh import FILES, load_grid, valid_mask

T2 = "PHerc0139/segments/20250108000004-w029_2025010827/mesh/20250108000004-on-20250728140407-9.362um-t2.tifxyz/"
T2_PINS = {
    "meta.json": "8fe672808b86ba3c81521c9e9adc44cdbb4ee7a34d35e3e4f73c3dab09e47ba3",
    "x.tif": "ca9cd0c61d4b95e88e7e681cd31a0e1da263de4364b615885cf8b60edbc294d8",
    "y.tif": "dba73c4e5fff8f3b682aa549aa7ed926b8fedc4c2b339bec32194a5e6de848cf",
    "z.tif": "11e9e26980816cd27d569e72e71518f606fb27b00ec6eb93e9924d38bba34207",
}
VILLA_SHA256 = "3c6360bd97f85e4ccf3504fc0880ceee9613056a32b4469ed85b880a4bc87b4b"


def inputs(download=False):
    sources = json.loads((ROOT / "sources.json").read_text())
    pins = {k: sources[k] for k in [WARP, *(GRID + n for n in FILES)]}
    pins.update({T2 + k: v for k, v in T2_PINS.items()})
    for k, digest in pins.items():
        data = fetch(k) if download else (CACHE / k).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Different input " + k)
    return (
        load_grid(CACHE / GRID)[0],
        load_grid(CACHE / T2)[0],
        json.loads((CACHE / WARP).read_text()),
    )


def diagnostic(fine, coarse, reg):
    h, w = coarse.shape[:2]
    if fine.shape != (h * 4, w * 4, 3):
        raise ValueError("Expected a fourfold lattice ratio")
    ok = valid_mask(fine)
    ref = valid_mask(coarse)
    complete = ok.reshape(h, 4, w, 4).all((1, 3))
    use = complete & ref
    if not use.any():
        raise ValueError("No complete reference cells")
    blocks = fine.reshape(h, 4, w, 4, 3).transpose(0, 2, 1, 3, 4)[use]
    # Empirical separable interpolation to the coarse control location, then
    # apply the published nonlinear calibration in moving-volume coordinates.
    taps = np.array([-0.25, 0.75, 0.75, -0.25])
    xyz = np.einsum("nijc,i,j->nc", blocks, taps, taps)
    error = np.linalg.norm(reg(xyz) - coarse[use], axis=1)
    if not np.isfinite(error).all():
        raise ValueError("Non-finite geometry difference")
    return {
        "fine_valid": int(ok.sum()),
        "fine_missing": int((~ok).sum()),
        "t2_valid": int(ref.sum()),
        "t2_missing": int((~ref).sum()),
        "t2_valid_without_complete_fine_block": int((ref & ~complete).sum()),
        "t2_missing_with_complete_fine_block": int((~ref & complete).sum()),
        "compared": len(error),
        "inferred_separable_weights": taps.tolist(),
        "difference_coarse_voxels_p50_p95_max": np.percentile(error, [50, 95, 100])
        .round(8)
        .tolist(),
    }


def compare_villa(pipeline, record, reg, points):
    """Optionally check against a trusted local checkout of Villa at 54e1f07."""
    source = pipeline / "volreg" / "cores" / "deformable.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() != VILLA_SHA256:
        raise ValueError("Unexpected Villa calibration implementation")
    sys.path.insert(0, str(pipeline.resolve()))
    from volreg.cores import deformable

    if Path(deformable.__file__).resolve() != source.resolve():
        raise ValueError("Loaded a different calibration implementation")
    original = deformable.correction_from_json(
        record["transformation_matrix"], record["deformation"]
    )
    worst = 0.0
    for start in range(0, len(points), 8192):
        p = points[start : start + 8192]
        delta = float(np.abs(reg(p) - original.apply(p)).max())
        if not np.isfinite(delta):
            raise ValueError("Non-finite calibration comparison")
        worst = max(worst, delta)
    if not np.isfinite(worst) or worst > 1e-8:
        raise ValueError("Calibration mismatch against Villa")
    return worst


def check(download=False, pipeline=None):
    fine, t2, record = inputs(download)
    reg = Revision2(record)
    result = diagnostic(fine, t2, reg)
    if (
        result["compared"] != 106357
        or result["difference_coarse_voxels_p50_p95_max"][-1] > 0.002
    ):
        raise ValueError("Unexpected agreement with t2")
    if pipeline is not None:
        result["max_abs_component_difference_from_villa"] = compare_villa(
            pipeline, record, reg, fine[valid_mask(fine)]
        )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--fetch", action="store_true", help="Populate missing geometry in SCROLL_CACHE"
    )
    ap.add_argument(
        "--villa-pipeline",
        type=Path,
        help="Optional trusted local Villa foundation/volume-registration/pipeline directory",
    )
    args = ap.parse_args()
    print(json.dumps(check(args.fetch, args.villa_pipeline), indent=2))
