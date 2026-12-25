"""Offline reconstruction of reader geometry and all 21 CT samples per ray.

Only the raw CT chunk decoder is shared with the renderer. No model, viewer,
annotation, SciPy interpolation or production surface sampling functions run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import lru_cache
from io import BytesIO
from itertools import product
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import tifffile

import ct

RESULTS = Path(ct.__file__).resolve().parent / "results"
# Original study receipts and the edge export's [context_rc, chunks_zyx].
REPORT_SHA = "2310e19f321d811470efd218b90f958d1eec941ac8fbeab316b00a94cfc148a2"
EDGE_SHA = "c784b295a84df0f23d07eb0e7d1f1c5e9eabe76918d6cda11d51c1176db48675"
SCANS = {
    "w016": ("cross/w016.zip", "PHerc0139", "20261223220525"),
    "46527": ("replica/PHerc0814-46527.zip", "PHerc0814", "20261223201937"),
}
# Average of source layers 13 + 4k through 16 + 4k relative to reference layer 54.
DEPTH = (8 * np.arange(21) - 79) * 2399 / (2 * 9362)


def read(path):
    return json.loads(path.read_bytes())


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def cached(key, byte_range=None, *, sparse=False):
    """Read the frozen byte ranges only. A missing file is never a zero chunk."""
    path = ct.CACHE / (key if byte_range is None else key + "." + byte_range)
    if not path.is_file():
        raise FileNotFoundError("Missing CT cache entry: " + path.name)
    return path.read_bytes()


@lru_cache(maxsize=2)
def grid(case):
    path = RESULTS / SCANS[case][0]
    pins = read(path.parent / "grid.json")
    with ZipFile(path) as z:
        (folder,) = [k[:-9] for k in z.namelist() if k.endswith(".tifxyz/meta.json")]
        scale = json.loads(z.read(folder + "meta.json"))["scale"]
        g = np.stack(
            [
                tifffile.imread(BytesIO(z.read(folder + axis + ".tif")))
                for axis in "xyz"
            ],
            axis=-1,
        )
    if scale != [0.2, 0.2] or sha(g) != pins["december_xyz"]:
        raise ValueError("Wrong December control grid")
    return g


def frames(g, origin, shape):
    """Use exact tenths of a control interval and an uninterrupted one-pixel halo."""
    rows, cols = [
        2 * np.arange(p - 1, p + n + 1) + 1 for p, n in zip(origin, shape, strict=True)
    ]
    i, v = np.divmod(rows[:, None], 10)
    j, u = np.divmod(cols[None, :], 10)
    good = (i >= 0) & (i + 1 < g.shape[0]) & (j >= 0) & (j + 1 < g.shape[1])
    i = np.clip(i, 0, g.shape[0] - 2)
    j = np.clip(j, 0, g.shape[1] - 2)
    a, b, c, d = (
        g[i + r, j + s].astype(float) for r, s in ((0, 0), (0, 1), (1, 0), (1, 1))
    )
    for q in (a, b, c, d):
        good &= np.all(np.isfinite(q) & (q >= 0), axis=-1)
    for delta in (b - a, c - a, d - b, d - c):
        good &= (delta * delta).sum(-1) <= 64
    u = u[..., None]
    v = v[..., None]
    pos = ((a * (10 - u) + b * u) * (10 - v) + (c * (10 - u) + d * u) * v) / 100
    xyz = pos[1:-1, 1:-1]
    ok = good[1:-1, 1:-1].copy()

    def tangent(lo, hi):
        left, right = good[lo], good[hi]
        ok[:] &= left | right
        start = np.where(left[..., None], pos[lo], xyz)
        end = np.where(right[..., None], pos[hi], xyz)
        return (end - start) / np.where((left & right)[..., None], 2, 1)

    dr = tangent(np.s_[:-2, 1:-1], np.s_[2:, 1:-1])
    dc = tangent(np.s_[1:-1, :-2], np.s_[1:-1, 2:])
    cross = np.cross(dr, dc)
    size = np.sqrt((cross**2).sum(-1))
    ok &= np.isfinite(size) & (size >= 1e-5)
    normal = np.divide(
        cross, size[..., None], where=ok[..., None], out=np.zeros_like(cross)
    )
    xyz[~ok] = np.nan
    return xyz, normal, ok


def trilinear(data, points):
    """Evaluate a ZYX uint8 cube at arbitrary local XYZ points in float64."""
    x, y, z = np.moveaxis(points, -1, 0)
    if (
        not np.isfinite(points).all()
        or (points < 0).any()
        or (points > np.array(data.shape[::-1]) - 1).any()
    ):
        raise ValueError("Ray outside CT box")

    def parts(q, n):
        lower = np.floor(q).astype(np.intp)
        return lower, np.minimum(lower + 1, n - 1), q - lower

    i, k, dx = parts(x, data.shape[2])
    j, l, dy = parts(y, data.shape[1])
    h, m, dz = parts(z, data.shape[0])

    def xy(level):
        row0 = (1 - dx) * data[level, j, i] + dx * data[level, j, k]
        row1 = (1 - dx) * data[level, l, i] + dx * data[level, l, k]
        return (1 - dy) * row0 + dy * row1

    return (1 - dz) * xy(h) + dz * xy(m)


def block(vol, endpoints, allowed, seen):
    """Prove the read set is inside the historical footprint before any chunk I/O."""
    zyx = endpoints.reshape(-1, 3)[:, ::-1]
    lo = np.floor(zyx.min(0)).astype(int)
    hi = np.ceil(zyx.max(0)).astype(int)
    if (lo < 0).any() or (hi >= vol.shape).any():
        raise ValueError("Outside CT")
    keys = set(
        product(*(range(x // 64, y // 64 + 1) for x, y in zip(lo, hi, strict=True)))
    )
    if not keys <= allowed:
        raise ValueError("Unrecorded CT chunk")
    seen.update(keys)
    return vol.box(lo, tuple(hi - lo + 1)), lo[::-1]


def spans(origin, shape, context):
    """Intersect the ROI with the 64-pixel read boxes of the original context."""
    offsets = np.asarray(origin) - np.array(context[:2])
    if np.any(offsets < 0) or np.any(offsets + shape > context[2:]):
        raise ValueError("Field outside recorded context")
    axes = [
        [slice(max(0, i), min(i + 64, n)) for i in range(-(offset % 64), n, 64)]
        for offset, n in zip(offsets, shape, strict=True)
    ]
    return product(*axes)


def quantize(values):
    return np.rint(values.astype(np.float32)).astype(np.uint8)


def verify_field(row, data, ledger, vol, g):
    origin, shape = row["origin"], row["shape"]
    observed, stored, support = (data[name] for name in ("stack", "xyz", "support"))
    if not (
        observed.shape == (21, *shape)
        and observed.dtype == np.uint8
        and stored.shape == (3, *shape)
        and stored.dtype == np.float32
        and support.shape == tuple(shape)
        and support.dtype == np.uint8
        and (support <= 1).all()
    ):
        raise ValueError("Unexpected reader array type or shape")
    xyz, normal, ok = frames(g, origin, shape)
    if not (
        np.array_equal(ok, support.astype(bool))
        and np.isfinite(stored[:, ok]).all()
        and np.isnan(stored[:, ~ok]).all()
        and not observed[:, ~ok].any()
    ):
        raise ValueError("Geometry, missing XYZ or missing CT fill differs")
    if not ok.any():
        raise ValueError("No supported geometry")
    # A rounded control interpolation can pick either neighbor at an exact
    # midpoint. Record those cases separately from any non-tie discrepancies.
    actual = stored[:, ok].T
    precise = xyz[ok]
    delta = np.abs(actual - precise)
    xyz32 = precise.astype("f4")
    ulp = delta / np.spacing(xyz32)
    different = xyz32 != actual
    adjacent = np.nextafter(xyz32, actual) == actual
    midpoint = (xyz32.astype(float) + actual.astype(float)) / 2
    ties = different & adjacent & (midpoint == precise)
    allowed = set(map(tuple, ledger["chunks_zyx"]))
    used = set()
    err = np.zeros(21, dtype=np.int64)
    max_diff = 0
    reverse = phase = rounding = 0
    for sl in spans(origin, shape, ledger["context_rc"]):
        mask = ok[sl]
        if not mask.any():
            continue
        p = xyz[sl][mask]
        n = normal[sl][mask]
        rays = p[None] + n[None] * DEPTH[:, None, None]
        raw, base = block(vol, rays[[0, -1]], allowed, used)
        values = trilinear(raw, rays - base)
        sample = quantize(values)
        expected = observed[(slice(None), *sl)][:, mask]
        err += np.count_nonzero(sample != expected, axis=1)
        max_diff = max(max_diff, int(np.abs(sample.astype(int) - expected).max()))
        rounding += int(np.count_nonzero(np.rint(values) != sample))
        # The first 20 opposite offsets and the surface all lie within this box.
        flipped = p[None] - n[None] * DEPTH[:20, None, None]
        reverse += int(
            np.count_nonzero(quantize(trilinear(raw, flipped - base)) != expected[:20])
        )
        phase += int(
            np.count_nonzero(quantize(trilinear(raw, p - base)) != expected[10])
        )
    return {
        "id": row["id"],
        "rays": int(ok.sum()),
        "masked": int((~ok).sum()),
        "chunks_read": len(used),
        "chunks_allowed": len(allowed),
        "xyz_max_abs_voxels": float(delta.max()),
        "xyz_max_ulp": float(ulp.max()),
        "xyz_midpoint_ties_rounded_other_way": int(ties.sum()),
        "xyz_other_differences": int((different & ~ties).sum()),
        "ct_values": int(ok.sum() * 21),
        "ct_mismatches": int(err.sum()),
        "max_byte_difference": max_diff,
        "different_without_float32_cast": rounding,
        "different_with_reversed_normal_first_20": reverse,
        "different_at_zero_offset_vs_layer_10": phase,
    }


def audit(reader):
    fields = {r["id"]: r for r in read(RESULTS / "continuous/index.json")}
    fields["46527-edge"] = {
        "case": "46527",
        "origin_rc": [1920, 640],
        "shape_rc": [128, 128],
    }
    reports = RESULTS / "continuous/reports.json"
    if hashlib.sha256(reports.read_bytes()).hexdigest() != REPORT_SHA:
        raise ValueError("Unexpected study receipts")
    previous = read(reports)
    entries = read(reader / "index.json")
    if len(entries) != len(fields) or {r["id"] for r in entries} != set(fields):
        raise ValueError("Wrong six-field roster")
    result = []
    with patch.object(ct, "fetch", cached):
        for row in entries:
            key = row["id"]
            source = fields[key]
            case = source["case"]
            _, sample, volume = SCANS[case]
            if (
                row["sample"],
                row["volume"],
                row["case"],
                row["origin"],
                row["shape"],
            ) != (sample, volume, case, source["origin_rc"], source["shape_rc"]):
                raise ValueError("Changed parent coordinates")
            if key == "46527-edge":
                raw = json.dumps(
                    [row["context_rc"], row["chunks_zyx"]], separators=(",", ":")
                ).encode()
                if hashlib.sha256(raw).hexdigest() != EDGE_SHA:
                    raise ValueError("Changed edge chunk list")
                ledger = row
            else:
                ledger = previous[key]["inputs"]
            if ledger["context_rc"] != row["context_rc"]:
                raise ValueError("Changed context")
            path = reader / (key + ".npz")
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("Changed reader archive")
            with np.load(path, allow_pickle=False) as z:
                a = {k: z[k] for k in ("stack", "xyz", "support")}
            if (
                any(sha(v) != row["arrays"][k] for k, v in a.items())
                or sha(a["stack"][10]) != row["plane10_sha256"]
            ):
                raise ValueError("Wrong archived values")
            result.append(
                verify_field(row, a, ledger, ct.Volume(sample, volume), grid(case))
            )
    sums = {
        k: sum(row[k] for row in result)
        for k in (
            "rays",
            "masked",
            "ct_values",
            "ct_mismatches",
            "xyz_midpoint_ties_rounded_other_way",
            "xyz_other_differences",
            "different_without_float32_cast",
            "different_with_reversed_normal_first_20",
            "different_at_zero_offset_vs_layer_10",
        )
    }
    sums["xyz_max_abs_voxels"] = max(r["xyz_max_abs_voxels"] for r in result)
    sums["xyz_max_ulp"] = max(r["xyz_max_ulp"] for r in result)
    return {"totals": sums, "fields": result}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reader", type=Path, default=RESULTS / "reader")
    p.add_argument(
        "--verify",
        action="store_true",
        help="Compare against oracle.json beside the reader archives",
    )
    args = p.parse_args()
    report = audit(args.reader)
    print(json.dumps(report, indent=2, allow_nan=False))
    sums = report["totals"]
    if (
        sums["ct_mismatches"]
        or sums["xyz_other_differences"]
        or sums["xyz_max_ulp"] > 0.5
    ):
        raise ValueError("Reconstructed CT or geometry differs beyond midpoint ties")
    if args.verify and report != read(args.reader / "oracle.json"):
        raise ValueError("Oracle receipt differs")


if __name__ == "__main__":
    main()
