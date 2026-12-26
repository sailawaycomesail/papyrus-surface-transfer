# SPDX-License-Identifier: MIT
"""Pinned geometry and a conservative return for a PHerc0343P 5-by-5 field. No CT I/O."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import field_return as field
import fine_back
import fine_crop
import fine_projection as fine
import fine_reader
import local_source as src
import local_v2
import numpy as np
import region_grids
import shift_profile
import shift_return
import tifffile
from field_return import require
from local_source import checked, digest
from scipy.spatial import ConvexHull
from shift_measure import transfer
from shift_return import motion_norm as peak

ROOT = Path(__file__).resolve().parent / "results" / "fieldmap"
LEDGER = "033f2efa9aa8d77ce9d14fe2a2f27760213a7b74859f812143c42fd4bffc83cb"
PINS = json.loads(checked(ROOT / "return_sources.json", LEDGER))
SEGMENTS = tuple(sorted(PINS["grid"]))
SAMPLE = fine.SAMPLE
COARSE = [0.05, 0.05]
FINE = [0.012818287037037036] * 2
DIMS = {
    "fine": list(fine_reader.SHAPE[::-1]),
    **{
        side: list(src.scan(SAMPLE, key)["header"]["shape"][::-1])
        for side, key in [("historical", "old"), ("december", "new")]
    },
}
VOLUME = {"fine": fine.FINE, "historical": fine.HISTORICAL, "december": fine.DECEMBER}
METHODS = ("axial", "profile")


def support(a, role, shape):
    require(
        a.shape == (*shape, 3) and a.dtype == np.dtype("<f4") and np.isfinite(a).all(),
        "Wrong XYZ shape or type",
    )
    ok = (a >= 0).all(-1)
    require(
        ok.any() and np.all(a[~ok] == -1) and np.all(a[ok] < DIMS[role]),
        "Invalid XYZ or hole",
    )
    return ok


def extent(a):
    good = a[(a >= 0).all(-1)]
    return [good.min(0).tolist(), good.max(0).tolist()]


def read_source(parts, shape, scale):
    axes = []
    for key in "xyz":
        with tifffile.TiffFile(BytesIO(parts(key + ".tif"))) as f:
            page = f.pages[0]
            require(
                len(f.pages) == 1
                and page.shape == shape
                and page.dtype == np.float32
                and page.tags.valueof("Orientation", 1) == 1,
                "Unsupported XYZ plane",
            )
            axes.append(page.asarray(maxworkers=1))
    a = np.stack(axes, -1)
    meta = json.loads(parts("meta.json"))
    require(
        meta["format"] == "tifxyz"
        and meta["type"] == "seg"
        and meta["scale"] == scale
        and meta["bbox"] == extent(a),
        "Wrong XYZ frame or bounds",
    )
    return a, meta


def square(shape, rc, k):
    require(
        isinstance(rc, (list, tuple))
        and len(rc) == 2
        and all(
            type(i) is int and k <= i < m - k for i, m in zip(rc, shape, strict=True)
        ),
        "Incomplete or invalid center",
    )
    r, c = rc
    return np.s_[r - k : r + k + 1, c - k : c + k + 1]


@lru_cache(maxsize=1)
def coverage():
    source, _ = shift_profile.training(SAMPLE)
    return ConvexHull(source).equations, local_v2.sizes()


@dataclass(frozen=True)
class Geometry:
    segment: str
    t: dict
    fine_hull: np.ndarray
    original: dict

    @property
    def shape(self):
        return self.original["fine"].shape[:2]

    def legal(self, historical):
        """Test in original historical coordinates, at every surrounding control."""
        p = np.asarray(historical, dtype=float).reshape(-1, 3)
        require(
            np.isfinite(p).all() and np.all(p >= 0) and np.all(p < DIMS["historical"]),
            "Outside historical extent",
        )
        h, v = coverage()
        for hull, name in ((self.fine_hull, "fine"), (h, "December")):
            require(
                np.all(p @ hull[:, :3].T + hull[:, 3] <= 1e-8),
                "Outside " + name + " fit hull",
            )
        q = tuple((p[:, ::-1] // 128).astype(int).T)
        require(np.all(v[q] == 128**3), "Outside listed historical support")

    def validate(self, rc):
        box = square(self.shape, rc, 4)
        for a in self.original.values():
            require(np.all(a[box] >= 0), "Incomplete 9-by-9 surround")
            field.check_faces(self.original["historical"][box], a[box])
        self.legal(self.original["historical"][box])
        return box

    def envelope(self, rc):
        self.validate(rc)
        patch = self.original["fine"][square(self.shape, rc, 2)]
        lo, hi = fine_crop.envelope([patch] * 3)
        shape = np.subtract(hi, lo)
        require(
            np.max(shape) <= 640 and np.prod(shape) <= 64 * 1024**2,
            "Crop exceeds field limits",
        )
        return lo[::-1], shape.tolist()


def geometry(root, segment):
    """Reconstruct and authenticate the four parent grids from the installed checkout."""
    require(isinstance(segment, str) and segment in SEGMENTS, "Unknown segment")
    path = fine.check_path(Path(root) / "r2-transform.json")
    # Check the transform file on each call, even when the reconstructed grids are cached.
    return _geometry(fine.pinned(path), segment)


@lru_cache(maxsize=2)
def _geometry(raw, segment):
    require(digest(raw) == PINS["transform"]["sha256"], "Unexpected r2 fit")
    t = json.loads(raw)
    require(
        t["fixed_volume"].startswith(fine.FINE + "-")
        and t["deformation"]["kernel"] == "-r",
        "Unsupported r2 fit",
    )
    for side, role in [("old", "historical"), ("new", "december")]:
        require(src.scan(SAMPLE, side)["id"] == VOLUME[role], "Unrecognized volume")
    entry = PINS["grid"][segment]
    old = src.grid(SAMPLE, segment)
    shape = tuple(entry["shape_rc"])
    valid = support(old, "historical", shape)
    require(int(valid.sum()) == entry["valid"], "Historical support changed")
    # Match the original controls, including the float32 rounding and all holes.
    parent = np.full_like(old, -1)
    parent[valid] = fine.forward(old[valid], t)
    require(
        np.array_equal(valid, support(parent, "fine", shape)), "Fine support changed"
    )
    flags = region_grids.classify(old, *coverage())
    clipped, _ = region_grids.topology(flags)
    data = {"historical": old, "fine": parent}
    for method in METHODS:
        result = np.full_like(old, -1)
        result[clipped] = transfer(SAMPLE, method, old[clipped].astype(float))
        require(
            np.array_equal(clipped, support(result, "december", shape)),
            "Wrong December mask",
        )
        data[method] = result
    for role, a in data.items():
        require(
            digest(a.tobytes()) == entry["xyz_sha256"][role],
            f"{segment} {role} coordinates differ from source",
        )
        a.flags.writeable = False
    return Geometry(
        segment, t, ConvexHull(t["deformation"]["control_points"]).equations, data
    )


def verify_original(g, folder):
    """Optionally compare against a locally saved original t2 folder."""
    entry = PINS["grid"][g.segment]

    def read(name):
        path = fine.check_path(Path(folder) / name)
        require(
            path.is_file() and path.stat().st_size <= 1024**2,
            "Expected an original t2 file",
        )
        return checked(path, entry["sha256"][name])

    native, _ = read_source(read, g.shape, FINE)
    require(
        native.tobytes() == g.original["fine"].tobytes(),
        "Original t2 disagrees with projection",
    )


def check_update(before, after, changed, box, role):
    """All control triples outside the moved set, including all holes, stay byte-exact."""
    shape = before.shape[:2]
    require(
        np.array_equal(support(before, role, shape), support(after, role, shape)),
        "Changed support in " + role,
    )
    require(
        np.array_equal(changed, np.any(before != after, axis=-1)),
        "Motion lost or extra change in " + role,
    )
    require(
        before[~changed].tobytes() == after[~changed].tobytes(),
        "Untouched control bytes changed",
    )
    require(
        peak(after[changed].astype(float) - before[changed]) <= field.LIMIT,
        "Excessive stored motion",
    )
    field.check_faces(before[box], after[box])


def precise_historical(x, d, t):
    """Distinguish historical convergence from the residual in finer scan voxels."""
    pos, bound = fine_back.solve(x, d, t)
    inv, _ = fine_back.linear_part(t)
    base = fine.forward(x, t)
    # The released solver certifies its step in historical voxels. Keep a
    # second independent limit in fine voxels using the same contraction.
    for _ in range(4):
        residual = fine.forward(pos, t) - base - d
        step = residual @ inv.T
        if peak(residual) <= 1.1e-9 and peak(step) <= (1 - bound) * 1e-9:
            return pos, bound
        pos = pos - step
    raise ValueError("Insufficient fine inverse precision")


def project(g, rc, edited, method):
    require(method in METHODS, "Unsupported method")
    box = g.validate(rc)
    parent = g.original["fine"]
    old = g.original["historical"]
    dec = g.original[method]
    support(edited, "fine", g.shape)
    changed = (edited != parent).any(-1)
    require(
        changed.sum() == changed[square(g.shape, rc, 2)].sum(),
        "Edit outside the selected 5-by-5 field",
    )
    check_update(parent, edited, changed, box, "fine")
    x = old[changed].astype(float)
    d = edited[changed].astype(float) - parent[changed]
    pos, bound = precise_historical(x, d, g.t)
    g.legal(pos)
    inv_error = peak(fine.forward(pos, g.t) - fine.forward(x, g.t) - d)
    require(
        inv_error <= 1.1e-9 and peak(pos - x) <= field.LIMIT,
        "Inconsistent historical inverse",
    )
    history = old.copy()
    history[changed] = pos
    check_update(old, history, changed, box, "historical")
    field.check_faces(history[box], edited[box])

    def cycle(h):
        g.legal(h[box])
        restored = parent.copy()
        restored[changed] = fine.forward(h[changed], g.t)
        check_update(parent, restored, changed, box, "fine")
        field.check_faces(h[box], restored[box])
        maximum = peak(restored[changed].astype(float) - edited[changed])
        require(maximum <= fine_back.TOLERANCE, "Excessive fine cycle error")
        return maximum

    error = cycle(history)
    moved = dec.copy()
    moved[changed] = transfer(SAMPLE, method, history[changed].astype(float))
    check_update(dec, moved, changed, box, "december")
    field.check_faces(history[box], moved[box])
    r, c = rc
    info = {
        "sample": SAMPLE,
        "segment": g.segment,
        "method": method,
        "target": fine.DECEMBER,
        "local_shape_rc": [7, 7],
        "grid_origin_rc": [r - 3, c - 3],
    }
    back, checks = shift_return.place(info, dec, moved)
    check_update(old, back, changed, box, "historical")
    undo = shift_return.reverse_motion(
        SAMPLE, method, x, moved[changed].astype(float) - dec[changed]
    )
    g.legal(undo)
    require(
        back[changed].tobytes() == undo.astype("<f4").tobytes(),
        "Nonrepeatable December inverse",
    )
    dec_error = cycle(back)
    stats = {
        "contraction_bound": bound,
        "max_inverse_residual_fine_voxels": inv_error,
        "max_historical_cycle_fine_voxels": error,
        "max_december_cycle_fine_voxels": dec_error,
        "tolerance_fine_voxels": fine_back.TOLERANCE,
        "max_forward_error_december_voxels": checks["max_forward_error_voxels"],
        "december_contraction_bound": checks["motion_slope_bound"],
        "returned_historical_sha256": digest(back.tobytes()),
        "cells_checked_per_grid": 64,
    }
    return {"historical": history, "december": moved, "fine": edited}, stats


def main():
    cli = argparse.ArgumentParser(
        description="Rebuild and verify all eight PHerc0343P parent sets without CT or network."
    )
    cli.add_argument("--verify", action="store_true", required=True)
    cli.add_argument(
        "--originals",
        type=Path,
        help="Optional directory of original t2 folders named by segment ID",
    )
    args = cli.parse_args()
    try:
        counts = {}
        for segment in SEGMENTS:
            g = geometry(ROOT, segment)
            if args.originals is not None:
                verify_original(g, args.originals / segment)
            counts[segment] = int((g.original["fine"][..., 0] >= 0).sum())
    except (OSError, ValueError, TypeError, KeyError) as exc:
        cli.error(str(exc))
    print(
        json.dumps(
            {
                "fine_controls": counts,
                "total": sum(counts.values()),
                "original_files_checked": args.originals is not None,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
