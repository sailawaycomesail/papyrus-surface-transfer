# SPDX-License-Identifier: MIT
"""Resample the two frozen sets of local CT pairs. No fit to the displayed pixels."""

from __future__ import annotations

import base64
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

import local_source as source
from locator_view import lines, surface
from shift_profile import apply_profile

ROOT = Path(__file__).resolve().parent / "results" / "slices"
PLAN_PIN = "4b3ea568152aaf4e26728b13ad29f8b13ac622d47c48247d614f087f5732ddf7"
SURFACE_PIN = "b634d93ff8a065359030c93737143b3ebd122e1a5c1c629b9b496a956b6cb91f"
METHODS = ("identity", "axial", "affine")
PLACEMENTS = ("source", *METHODS, "profile")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def plan():
    data = json.loads(source.checked(ROOT / "plan.json", PLAN_PIN))
    need(
        source.digest(data["rule_text"].encode()) == data["rule"],
        "Changed selection rule",
    )
    return data


def transform(matrix, xyz):
    a = np.asarray(matrix, dtype=float)
    need(
        a.shape == (4, 4)
        and np.isfinite(a).all()
        and np.array_equal(a[-1], [0, 0, 0, 1]),
        "Invalid affine",
    )
    return np.asarray(xyz, dtype=float) @ a[:3, :3].T + a[:3, 3]


def interpolate(block, xyz):
    """ZYX storage and XYZ query vectors. Require support for all eight corners."""
    coordinates = xyz[..., ::-1]
    need(
        np.all((coordinates >= 0) & (coordinates < np.asarray(block.shape) - 1)),
        "View exceeds the pinned CT bounds",
    )
    return map_coordinates(
        block,
        np.moveaxis(coordinates, -1, 0),
        order=1,
        prefilter=False,
        output="float64",
    )


def planes():
    """Three 33 by 33 views through the origin. First named axis is horizontal."""
    y, x = np.mgrid[-16:17, -16:17]
    z = np.zeros_like(x)
    return np.stack([np.stack(v, axis=-1) for v in ((x, y, z), (x, z, y), (z, x, y))])


def sections(a, b, ijk, center, fit):
    """Old scan, identical coordinates, fitted Z and affine on one source lattice."""
    need(
        a.shape == (64, 64, 64) and b.shape == (192, 64, 64), "Wrong CT pair dimensions"
    )
    absolute = center + planes().reshape(-1, 3)
    origin = np.asarray(ijk)[::-1] * 64
    offset = absolute - origin
    need(np.all((offset >= 0) & (offset < 64)), "Source slice out of bounds")
    values = [a[tuple(offset[:, ::-1].T)].astype(float)]
    for method in METHODS:
        relative = transform(fit[method + "_xyz"], absolute) - origin + [0, 0, 64]
        values.append(interpolate(b, relative))
    raw = np.stack(values).reshape(4, 3, 33, 33)
    need(
        np.ptp(raw[:, :, 16, 16], axis=1).max() < 1e-10,
        "Cross-sections do not intersect",
    )
    return np.rint(raw).clip(0, 255).astype(np.uint8)


def performance(t):
    need(t["geometry"]["common"] == t["texture"]["common"], "Inconsistent denominators")
    return {
        "n": t["sites"],
        "count": t["geometry"]["common"],
        "error": [t["geometry"]["summary"].get(k, {}).get("median") for k in METHODS],
        "corr": [t["texture"]["summary"].get(k, {}).get("median") for k in METHODS],
    }


def held_out(cache, *, fetch=False):
    """Display the exact reserved sites, including the missing historical block."""
    from local_ct import inputs

    tests, training = source.load("testing"), source.load("training")
    out = {}
    for sample, study in source.load("roster")["samples"].items():
        reader = inputs(sample, "test", cache, fetch=fetch)
        results = tests[sample]["summary"]
        rows = []
        for index, r in enumerate(tests[sample]["rows"]):
            m = r["match"]
            row = m["row"]
            a, b = reader.pair(index)
            need(
                source.digest(a.tobytes()) == m["src_sha256"]
                and source.digest(b.tobytes()) == m["dest_sha256"],
                "Unexpected test block",
            )
            center = np.rint(r["xyz"]).astype(int)
            pixels = sections(a, b, row["ijk"], center, training[sample]["fit"])
            low, high = np.percentile(pixels, [1, 99]).round().astype(int)
            if high <= low:
                low, high = 0, 255
            rows.append(
                {
                    "id": index + 1,
                    "segment": row["segment"],
                    "rc": row["rc"],
                    "shard": r["shard"],
                    "position": center.tolist(),
                    "error": [r["error"][k] for k in METHODS],
                    "corr": [r["correlation"][k] for k in METHODS],
                    "state": r["texture_status"]["affine"],
                    "width": [int(low), int(high)],
                    "bb": base64.b64encode(pixels.tobytes()).decode("ascii"),
                }
            )
        reader.verify_reads()
        need(len(rows) == 64, "Wrong reserved roster")
        out[sample] = {
            "source": study["old"],
            "target": study["new"],
            "rows": rows,
            "all": performance(results["overall"]),
            "shards": {s: performance(rec) for s, rec in results["by_shard"].items()},
        }
    return out


def encode(pixels, window):
    lo, hi = window
    values = (
        np.rint((pixels.astype(float) - lo) * 255 / (hi - lo))
        .clip(0, 255)
        .astype(np.uint8)
    )
    buf = BytesIO()
    Image.fromarray(values).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def stretch(xs):
    lo, hi = np.percentile(np.concatenate([x.ravel() for x in xs]), [1, 99])
    return [float(lo), float(hi)] if hi > lo else [0, 255]


def verify_plane(vertices, xyz, segments, z):
    """Map the rounded UV crossings back to their local XYZ positions."""
    need(np.array_equal(xyz[::20, ::20], vertices), "Surface misses its own controls")
    for edge in segments:
        for u, v, x, y in edge:
            i, j = min(7, int(u)), min(7, int(v))
            du, dv = u - i, v - j
            q = (
                (1 - max(du, dv)) * vertices[j, i]
                + max(du - dv, 0) * vertices[j, i + 1]
                + max(dv - du, 0) * vertices[j + 1, i]
                + min(du, dv) * vertices[j + 1, i + 1]
            )
            need(np.max(np.abs(q - [x, y, z])) < 0.01, "UV and XY traces disagree")
    need(
        segments or not vertices[..., 2].min() < z < vertices[..., 2].max(),
        "Missing contour",
    )


def placements(sample, segment, row, fit):
    r, c = row["rc"]
    original = source.grid(sample, segment)[r - 4 : r + 5, c - 4 : c + 5].astype(float)
    need(
        original.shape == (9, 9, 3)
        and (original >= 0).all()
        and np.array_equal(original[4, 4], row["xyz"]),
        "Changed controls",
    )
    return [
        original,
        original,
        transform(fit["axial_xyz"], original),
        transform(fit["affine_xyz"], original).astype("f4").astype(float),
        apply_profile(sample, original).astype("f4").astype(float),
    ]


def render(row, volumes, positions):
    """Use a common December XY plane fixed by the original affine, even for profile."""
    origin = np.asarray(row["zyx_start"])[::-1]
    zh = [int(np.rint(positions[k][4, 4, 2])) for k in (0, 3)]
    values, contours = [], []
    for k, grid in enumerate(positions):
        coords = grid - origin
        dense = surface(coords, step=20)
        side = int(k > 0)
        values.append(interpolate(volumes[side], dense))
        z = zh[side] - origin[2]
        need(0 <= z < len(volumes[side]), "XY plane outside CT")
        iso = lines(coords, z)
        verify_plane(coords, dense, iso, z)
        contours.append(iso)
    cuts = [block[z - origin[2]] for block, z in zip(volumes, zh, strict=True)]
    fwin, xwin = stretch(values), stretch(cuts)
    scores = [
        float(np.corrcoef(values[0].ravel(), value.ravel())[0, 1])
        if min(np.ptp(values[0]), np.ptp(value)) > 0
        else None
        for value in values
    ]
    mm = [
        float(
            np.median(
                np.sum(np.linalg.norm(np.diff(positions[0], axis=k), axis=-1), axis=k)
            )
            * 8.64
            / 1000
        )
        for k in (0, 1)
    ]
    return {
        "flat_window": fwin,
        "xy_window": xwin,
        "region": row["shard"],
        "center": row["rc"],
        "zh": zh,
        "corr": scores,
        "n_lines": [len(a) for a in contours],
        "height_width_mm": mm,
        "shape": list(cuts[0].shape),
        "xy_origin": origin[:2].tolist(),
        "lines": contours,
        "flat": [encode(u, fwin) for u in values],
        "cuts": [encode(u, xwin) for u in cuts],
        "controls": [p.tolist() for p in positions],
    }


def region(row, training):
    """Guard all reads *before* opening the volume."""
    start = np.asarray(row["zyx_start"])
    shape = np.asarray(row["zyx_shape"])
    key = tuple(row["shard"])
    used = {
        tuple(np.asarray(training["rows"][i]["row"]["ijk"]) // 16)
        for i in training["fit"]["kept_indices"]
    }
    need(
        np.all(start % 64 == 0)
        and np.all(shape % 64 == 0)
        and np.all(shape > 0)
        and tuple(start // 1024) == tuple((start + shape - 1) // 1024) == key
        and key in used,
        "Box outside fitted region",
    )
    return tuple(map(int, start)), tuple(map(int, shape))


def surfaces(cache, *, fetch=False):
    """Nine descriptive training boxes. The profile reuses the original local CT."""
    from local_ct import volume

    schedule = plan()
    pins = json.loads(source.checked(ROOT / "surface_bytes.json", SURFACE_PIN))
    reads = set()
    training = source.load("training")
    scans = source.load("scans")
    out = {}
    for sample, segments in schedule["samples"].items():
        scanners = [
            volume(sample, label, cache, fetch=fetch, pins=pins)
            for label in ("old", "new")
        ]
        for segment, record in segments.items():
            row = record["selected"]
            start, shape = region(row, training[sample])
            positions = placements(sample, segment, row, training[sample]["fit"])
            volumes = []
            for label, scanner in zip(("old", "new"), scanners, strict=True):
                proof = schedule["blocks"][f"{sample}-{segment}-{label}"]
                block = scanner.box(start, shape)
                need(
                    block.shape == shape
                    and block.dtype == np.uint8
                    and source.digest(block.tobytes()) == proof["sha256"],
                    "Unexpected training block",
                )
                volumes.append(block)
            item = render(row, volumes, positions)
            # Avoid recording platform-dependent last bits of reductions.
            for key in ("corr", "flat_window", "xy_window", "height_width_mm"):
                item[key] = [round(x, 10) if x is not None else None for x in item[key]]
            item["scans"] = [scans[sample][k]["id"] for k in ("old", "new")]
            out[sample + "/" + segment] = item
        reads.update(
            key for v in scanners for key, d in v.reads.items() if d != "absent"
        )
    need(reads == set(pins), "Incomplete surface byte ledger")
    need(len(out) == 9, "Wrong number of training surfaces")
    return out
