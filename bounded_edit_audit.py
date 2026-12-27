# SPDX-License-Identifier: MIT
"""Check four smooth local edits against original PHerc0343P CT with CPU Villa.

python bounded_edit_audit.py --cache SLABS --reference ORIGINALS
The inputs match bounded_audit.py. This replay does not modify any source.
"""

import argparse
import importlib.metadata
import json
from pathlib import Path

import bounded_audit as ba
import bounded_ct as bc
import bounded_render as br
import numpy as np
import range_recovery as rr

EDITS = ((1, 12), (-2, 8), (4, 20), (-4, 24))
CENTER = (4, 32, 32)


def displacement(base, height, radius):
    """Move along the unedited normal. Missing normals never move a point."""
    xyz = base["xyz"].copy()
    normal = base["normals"]
    row, col = np.indices((65, 65), dtype=np.float64) - 32
    weight = np.maximum(0.0, 1.0 - (row * row + col * col) / (radius * radius)) ** 2
    moved = (weight > 0) & np.isfinite(normal).all(axis=-1)
    xyz[moved] += height * weight[moved, None] * normal[moved]
    return xyz, int(moved.sum())


def measure(cube, base, original, crop, native, height, radius):
    xyz, moved = displacement(base, height, radius)
    patch = br.render(cube, xyz)
    valid = patch["valid"]
    before = base["valid"]
    common = valid & before
    delta = np.abs(patch["image"][common] - base["image"][common])
    # At zero offset, the displaced center must meet the old normal ray.
    rr.require(
        patch["image"][CENTER] == base["image"][4 + height, 32, 32], "Wrong center."
    )
    start = patch["origin_zyx"][::-1] % 128
    recovered = ba.stock(cube.data, 64, patch, np.zeros(3))
    control = ba.stock(crop, 64, patch, np.zeros(3))
    full = ba.stock(native, 128, patch, start)
    values = patch["image"][valid]
    local, reference = recovered[valid], full[valid]
    rr.require(
        local.tobytes() == control[valid].tobytes(), "Same-frame stock mismatch."
    )
    stock_error = np.abs(local - reference)
    to_local = np.abs(values - local)
    to_native = np.abs(values - reference)
    rr.require(
        max(stock_error.max(), to_local.max(), to_native.max()) < 0.005,
        "Changed interpolation.",
    )
    gain = valid & ~before
    loss = before & ~valid
    rr.require(
        valid.sum() == before.sum() + gain.sum() - loss.sum(), "Mask count mismatch."
    )
    return {
        "moved_vertices": moved,
        "supported": int(valid.sum()),
        "unsupported": int((~valid).sum()),
        "gained": int(gain.sum()),
        "lost": int(loss.sum()),
        "common": int(common.sum()),
        "numpy_changed": int((delta != 0).sum()),
        "numpy_changed_ge_one": int((delta >= 1).sum()),
        "stock_crop_changed": int((recovered[common] != original[common]).sum()),
        "same_frame_exact": int(local.size),
        "translated_exact": int((local == reference).sum()),
        "max_abs_stock_shift": float(stock_error.max()),
        "max_abs_numpy_to_stock_crop": float(to_local.max()),
        "max_abs_numpy_to_stock_native": float(to_native.max()),
        "numpy_center": float(patch["image"][CENTER]),
        "stock_crop_center": float(recovered[CENTER]),
        "stock_native_center": float(full[CENTER]),
        "support_sha256": rr.sha(valid.astype("u1").tobytes()),
        "stock_crop_sha256": rr.sha(local.astype("<f4").tobytes()),
        "stock_native_sha256": rr.sha(reference.astype("<f4").tobytes()),
    }


def summarize(rows):
    counts = (
        "moved_vertices",
        "supported",
        "unsupported",
        "gained",
        "lost",
        "common",
        "numpy_changed",
        "numpy_changed_ge_one",
        "stock_crop_changed",
        "same_frame_exact",
        "translated_exact",
    )
    peaks = (
        "max_abs_stock_shift",
        "max_abs_numpy_to_stock_crop",
        "max_abs_numpy_to_stock_native",
    )
    return {
        "patches": len(rows),
        **{k: sum(r[k] for r in rows) for k in counts},
        **{k: max(r[k] for r in rows) for k in peaks},
    }


def audit(cache, reference, meshes):
    baseline = ba.receipt()
    ba.verify_meshes(meshes, br.mesh())
    pins = {
        rr.key(c["q"]): c["reference_sha256"] for s in rr.plan() for c in s["cases"]
    }
    cases = {}
    for key, row in baseline["cases"].items():
        native = rr.local(reference / rr.PREFIX / key, rr.N, pins[key])
        cube = bc.recover(cache, key)
        base = br.render(cube)
        window = tuple(slice(int(i), int(i) + 64) for i in base["origin_zyx"] % 128)
        crop = (
            np.frombuffer(native, dtype=np.uint8).reshape((128,) * 3)[window].tobytes()
        )
        rr.require(crop == cube.data, "Wrong original octant.")
        original = ba.stock(cube.data, 64, base, np.zeros(3))
        rr.require(
            rr.sha(base["valid"].astype("u1").tobytes()) == row["support_sha256"],
            "Base mask changed.",
        )
        rr.require(
            rr.sha(original[base["valid"]].astype("<f4").tobytes())
            == row["stock_crop_sha256"],
            "Base stock digest changed. Check reader build and platform.",
        )
        cases[key] = {
            "numpy_center_before": float(base["image"][CENTER]),
            "stock_crop_center_before": float(original[CENTER]),
            "edits": [
                measure(cube, base, original, crop, native, h, r) for h, r in EDITS
            ],
        }
    return {
        "credit": bc.CREDIT,
        "scope": "PHerc0343P 20250521134555. Four synthetic center edits per original training patch, with repeated measurements. No new locations, held-out labels or ink claims.",
        "method": "Shift in native XYZ along each original unit normal by height * max(0, 1 - squared_distance / radius^2)^2. Center at dense row and column 32. Skip nonfinite normals, recompute normals, then sample the same nine offsets. Edit order follows by_edit.",
        "counts": "Gains and losses count layer samples relative to the unedited support. Changed counts compare float32 values only where both masks are true. Same-frame and translated compare stock render_points against independent native 64 and native 128 frames respectively. Hash order follows the base audit.",
        "baseline_sha256": ba.RECEIPT_PIN,
        "runtime": {
            "reference_villa_commit": ba.VILLA,
            "vc_reader": importlib.metadata.version("vc_reader"),
            "numpy": np.__version__,
            "threads": 1,
        },
        "summary": summarize([r for c in cases.values() for r in c["edits"]]),
        "by_edit": [
            {
                "height": h,
                "radius": r,
                **summarize([c["edits"][i] for c in cases.values()]),
            }
            for i, (h, r) in enumerate(EDITS)
        ],
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument(
        "--meshes", type=Path, default=rr.ROOT / "results/local/source/PHerc0343P"
    )
    args = parser.parse_args()
    try:
        result = audit(args.cache, args.reference, args.meshes)
    except (ImportError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
