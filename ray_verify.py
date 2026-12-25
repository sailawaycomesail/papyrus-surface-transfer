"""Replay every December field using the released lattices, without CT or labels."""

from __future__ import annotations

import argparse
import json
import math
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
from scipy.signal import convolve2d

import ray_fields
import ray_guard
from inspect_surface import OPEN, grids
from ray_check import audit

ROOT = Path(__file__).resolve().parent / "results" / "rays"
FREEZE = "b87868930de3fba6f4083536ec00c331e71e2ca3e1095d833ae74052325efc6b"
METHODS = ("native", "wide", "smooth", "guard")
SIDE = 128
PAD = 14
INNER = np.s_[10:-10, 10:-10]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def interpolate(grid, codes, site, step):
    """Evaluate all four bilinear weights directly, including the full halo."""
    origin = site["origin_rc"]
    r, c = (
        np.arange(-PAD, SIDE + PAD, dtype=float)[:, None] + np.asarray(origin) + 0.5
    ).T * np.array(step)[:, None]
    i, j = np.floor(r).astype(int), np.floor(c).astype(int)
    box = [[int(i.min()), int(j.min())], [int(i.max() + 1), int(j.max() + 1)]]
    require(box == site["vertices_rc"], "Different control box")
    (a, b), (u, v) = box
    require(
        0 <= a < u < len(grid)
        and 0 <= b < v < grid.shape[1]
        and (codes[a:u, b:v] == OPEN).all(),
        "Unsupported analytic field",
    )
    source = grid[a : u + 1, b : v + 1]
    require((source >= 0).all() and np.isfinite(source).all(), "Missing control vertex")
    result = np.zeros((len(r), len(c), 3))
    for di, dj in product([0, 1], repeat=2):
        w = np.abs(1 - di - (r - i))
        z = np.abs(1 - dj - (c - j))
        result += grid[i[:, None] + di, j + dj] * w[:, None, None] * z[None, :, None]
    return result


def unit(a):
    length = np.sqrt(np.sum(a * a, axis=-1, keepdims=True))
    require((length > 0).all(), "Degenerate direction")
    return a / length


def directions(x, radius):
    """Central differences with row, then column tangents."""
    y = np.arange(4, len(x) - 4)
    a = x[y + radius, 4:-4] - x[y - radius, 4:-4]
    b = x[4:-4, y + radius] - x[4:-4, y - radius]
    return unit(
        np.roll(a, -1, axis=-1) * np.roll(b, 1, axis=-1)
        - np.roll(a, 1, axis=-1) * np.roll(b, -1, axis=-1)
    )


def blur(n):
    """Direct separable convolution with the fixed 13-tap kernel."""
    weights = np.exp(-(np.arange(-6, 7, dtype=float) ** 2) / 8)
    w = weights / weights.sum()
    for axis in range(2):
        a = np.moveaxis(n, axis, 0)
        box = np.pad(a, ((6, 6), (0, 0), (0, 0)), mode="edge")
        n = np.moveaxis(sum(k * box[i : i + len(a)] for i, k in enumerate(w)), 0, axis)
    return n


def correction(n, mean, accepted, reach):
    """Place a taper at each risky quad and take the largest allowed chord step."""
    if accepted.all():
        return n.copy()
    # Min distance to the four corners of one cell at integer vertex addresses.
    distance = np.maximum(0, np.abs(np.arange(-8, 10) - 0.5) - 0.5)
    d = np.hypot(distance[:, None], distance)
    bell = np.where(d < 9, np.cos(d * np.pi / 18) ** 2, 0)
    canvas = np.zeros(tuple(k + 16 for k in n.shape[:2]))
    for r, c in np.argwhere(~accepted):
        box = canvas[r : r + 18, c : c + 18]
        np.maximum(box, bell, out=box)
    taper = canvas[8:-8, 8:-8]
    active = (taper > 0) & (np.sum(mean * n, axis=-1) > 1e-8)
    weight = taper[active, None]
    start = n[active]
    target = unit(start * (1 - weight) + unit(mean[active]) * weight)
    limited = np.linalg.norm(target - start, axis=-1) * reach > 1
    if limited.any():
        initial = start[limited]
        end = target[limited]
        # An independent closed-form angle gives the fraction along the normalized
        # chord. Round down to the 24-bit dyadic grid of the production search.
        cost = np.clip(np.sum(initial * end, axis=-1), -1, 1)
        theta = np.arccos(cost)
        alpha = 2 * np.arcsin(0.5 / reach)
        fraction = np.sin(alpha) / (np.sin(alpha) + np.sin(theta - alpha))
        q = np.floor(fraction * 2**24)[:, None] / 2**24
        target[limited] = unit(initial * (1 - q) + end * q)
    result = n.copy()
    result[active] = target
    return result


def classify(check, baseline):
    """Apply the stated margins to unpadded results from the independent checker."""
    worst = np.maximum(check.surface, baseline)
    return (
        (check.surface > 1e-6)
        & (baseline > 1e-6)
        & (check.lower > 1e-6)
        & (check.lower > 0.1 * worst)
    )


def masks(flags):
    """A vertex must receive four votes, including from the ring outside the crop."""
    votes = convolve2d(flags.astype(np.int8), np.ones((2, 2), np.int8), mode="full")
    return flags[INNER], votes[INNER] == 4


def witnesses(p, n, depths, rejected):
    """Directly test all recorded corners in rejected quads by matrix determinants."""
    result = np.zeros_like(rejected)
    if not rejected.any():
        return result
    i, j = np.nonzero(rejected)
    hit = np.zeros(i.shape, bool)
    for r, c in product(range(2), repeat=2):
        row = p[i + 1, j + c] - p[i, j + c]
        col = p[i + r, j + 1] - p[i + r, j]
        da = n[i + 1, j + c] - n[i, j + c]
        db = n[i + r, j + 1] - n[i + r, j]
        ray = n[i + r, j + c]
        for t in depths:
            matrix = np.stack([row + t * da, col + t * db, ray], axis=-1)
            hit |= np.linalg.det(matrix) <= 0
    result[i, j] = hit
    return result


def digest(x):
    return sha256(np.ascontiguousarray(x)).hexdigest()


def close(stats, label, actual, want, limit):
    error = (
        float(np.abs(actual - want).max())
        if isinstance(actual, np.ndarray)
        else abs(float(actual - want))
    )
    require(error <= limit, f"Different {label} ({error})")
    stats[label] = max(stats.get(label, 0.0), error)


def compare_field(grid, codes, spec, site, measured, errors):
    step, voxel = spec["step_rc"], spec["voxel_um"]
    x = interpolate(grid, codes, site, step)
    d = (np.arange(-10, 11) + 0.125) * 9.596 / voxel
    reach = max(abs(d))
    p = x[4:-4, 4:-4]
    n = directions(x, 1)
    mean = blur(n)
    options = {"native": n, "wide": directions(x, 4), "smooth": unit(mean)}
    # Only this comparison side uses the production interpolation and ray builder.
    reference = ray_fields.surface(grid, codes, site["origin_rc"], step)
    close(errors, "halo_xyz", x, reference, 1e-9)
    close(errors, "depth", d, ray_fields.depths(voxel), 1e-12)
    generated = dict(ray_fields.frames(reference, ray_fields.depths(voxel)))
    require(set(generated) == set(measured) == set(METHODS), "Method roster differs")
    counts = {}
    native_surface = None
    for key in METHODS:
        v = options[key]
        check = audit(p, v, d)
        original = native_surface if key == "guard" else check.surface
        flags = classify(check, original)
        if key == "native":
            native_surface = check.surface
            options["guard"] = correction(n, mean, flags, reach)
        # Check the direction and magnitude of the production roundoff allowance.
        lower, surface = ray_guard.bounds(p, v, d[0], d[-1])
        for kind, raw, safe in [
            ("lower", check.lower, lower),
            ("surface", check.surface, surface),
        ]:
            require((safe <= raw).all(), f"Optimistic {kind} bound")
            close(errors, kind, raw, safe, 1e-9)
        accepted, valid = masks(flags)
        if key == "native":
            accepted0, valid0 = accepted, valid
        got_p, got_n, got_q, got_v = generated[key]
        close(errors, "xyz", p[INNER], got_p, 1e-9)
        close(errors, "direction", v[INNER], got_n, 1e-9)
        require(
            np.array_equal(accepted, got_q) and np.array_equal(valid, got_v),
            "Different retained cells or pixels",
        )
        bad = check.minimum[INNER] <= 0
        sampled = witnesses(p[INNER], v[INNER], d, ~accepted)
        require(
            np.array_equal(sampled, check.sampled[INNER])
            and not (bad & accepted).any(),
            "Different sampled determinant or unsafe acceptance",
        )
        move = np.linalg.norm(v[INNER] - n[INNER], axis=-1) * reach
        require(key != "guard" or move.max() <= 1 + 1e-12, "Movement cap exceeded")
        recorded = measured[key]
        fields = {
            "sampled": int(sampled.sum()),
            "reversed": int(bad.sum()),
            "rejected": int((~accepted).sum()),
            "masked": int((~valid).sum()),
            "changed": int((move > 1e-10).sum()),
            "new_masked": int((valid0 & ~valid).sum()),
            "restored": int((~valid0 & valid).sum()),
            "new_rejected": int((accepted0 & ~accepted).sum()),
            "masks": {
                "quads": digest(accepted),
                "valid": digest(valid),
                "nonpositive": digest(bad),
            },
        }
        for label, value in fields.items():
            require(
                recorded[label] == value,
                f"{key} {label} differs ({recorded[label]} vs {value})",
            )
        for label, value, tolerance in [
            ("peak", float(move.max()), 1e-8),
            ("square_sum", float(np.square(move).sum()), 1e-7),
            ("minimum", float(check.minimum[INNER].min()), 1e-8),
        ]:
            close(errors, label, value, recorded[label], tolerance)
        # Track how many valid decisions would change if exterior quads were ignored.
        inside = np.pad(accepted.astype(int), 1, constant_values=1)
        crop_only = convolve2d(inside, np.ones((2, 2), int), mode="valid") == 4
        require(not (valid & ~crop_only).any(), "Inconsistent border support")
        counts[key] = int((crop_only & ~valid).sum())
    return counts


def summary(group):
    pixels = len(group) * SIDE**2
    result = {}
    for method in METHODS:
        a = [field[method] for field in group]
        total = {
            label: sum(z[label] for z in a)
            for label in (
                "sampled",
                "reversed",
                "rejected",
                "masked",
                "changed",
                "new_masked",
                "restored",
                "new_rejected",
            )
        }
        for label in ("reversed", "rejected", "masked"):
            total["sites_" + label] = sum(z[label] > 0 for z in a)
        total["peak"] = max((z["peak"] for z in a), default=None)
        total["rms"] = (
            round(math.sqrt(math.fsum(z["square_sum"] for z in a) / pixels), 9)
            if pixels
            else None
        )
        result[method] = total
    return {
        "methods": result,
        "fields": len(group),
        "pixels": pixels,
        "quads": len(group) * (SIDE - 1) ** 2,
    }


def roster():
    """Check frozen inputs and closed control rectangles, including development exclusions."""
    frozen = (ROOT / "freeze.json").read_bytes()
    require(sha256(frozen).hexdigest() == FREEZE, "Changed freeze manifest")
    for name, pin in json.loads(frozen).items():
        require(
            sha256((ROOT.parent.parent / name).read_bytes()).hexdigest() == pin,
            "Changed input " + name,
        )
    plan = json.loads((ROOT / "plan.json").read_bytes())
    pitch = ROOT.parent / "pitch"
    prior = json.loads((pitch / "plan.json").read_bytes())["segments"]
    scales = json.loads((pitch / "villa.json").read_bytes())["grids"]
    require(set(scales) == set(plan["grids"]), "Different grid roster")
    for name, row in plan["grids"].items():
        require(
            row["step_rc"] == scales[name]["adjusted"]["scale_xy"][::-1]
            and row["voxel_um"] == scales[name]["voxel_um"],
            "Different physical units",
        )
        sample, key = name.split("/")
        past = []
        if sample == "PHerc0814" and key in prior:
            past.extend(s["cells_rc"] for s in prior[key]["sites"])
            past.append(plan["fine"][key]["vertices_rc"])
        for site in row["sites"]:
            lo, hi = np.asarray(site["vertices_rc"])
            require(
                all(
                    (np.asarray(b) < lo).any() or (np.asarray(a) > hi).any()
                    for a, b in past
                ),
                "Overlapping control rectangles on " + name,
            )
            past.append(site["vertices_rc"])
    return plan["grids"]


def verify(fields_path):
    plan = roster()
    report = json.loads(fields_path.read_bytes())
    errors = {}
    sites, samples, seen = {}, {}, set()
    edge = dict.fromkeys(METHODS, 0)
    for info, grid, _, codes in grids():
        sample = info["sample"]
        name = sample + "/" + info["segment"]
        spec = plan[name]
        require(
            name not in seen and spec["target"] == info["target"],
            "Duplicate surface or wrong scan",
        )
        seen.add(name)
        rows = samples.setdefault(sample, [])
        for index, site in enumerate(spec["sites"], 1):
            label = f"{name}-{index}"
            rec = report["sites"][label]
            try:
                counts = compare_field(grid, codes, spec, site, rec, errors)
            except ValueError as error:
                raise ValueError(f"{label} {error}") from error
            sites[label] = rec
            rows.append(rec)
            for key, count in counts.items():
                edge[key] += count
    require(
        set(plan) == seen and set(report["sites"]) == set(sites), "Field roster differs"
    )
    require(
        {k: summary(v) for k, v in samples.items()} == report["samples"],
        "Per-scroll summaries differ",
    )
    overall = summary(list(sites.values()))
    require(overall == report["overall"], "Pooled summary differs")
    return {
        "freeze_sha256": FREEZE,
        "fields_sha256": sha256(fields_path.read_bytes()).hexdigest(),
        "grids_with_fields": sum(bool(r["sites"]) for r in plan.values()),
        "scans": len(samples),
        "grids": len(seen),
        "fields": len(sites),
        "methods": list(METHODS),
        "quads_per_method": overall["quads"],
        "rays_per_method": overall["pixels"],
        "halo_only_rejections": edge,
        "max_absolute_difference": errors,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fields", type=Path, default=ROOT / "fields.json")
    cli.add_argument("--out", type=Path, help="Also write the receipt to a new file")
    args = cli.parse_args()
    text = json.dumps(verify(args.fields), indent=2, sort_keys=True, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8") as stream:
            print(text, file=stream)
    print(text)
