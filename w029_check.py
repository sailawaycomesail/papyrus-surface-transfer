# SPDX-License-Identifier: MIT
"""Independent float64 replay of w029's nine aligned probability blends.

Run python w029_check.py FOLDER with windows.npz and maps.npz in FOLDER.
This checks placement and aggregation from restored per-view probabilities.
It does not run the model or test the upstream alignment of those views.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MODES = (
    "single",
    "pair",
    "mirror",
    "rotations",
    "diagonal",
    "weave",
    "reverse",
    "cycle",
    "full",
)
LIMIT = 2e-6


def _coordinates(coords, step):
    """Keep the array order, but reject aliases and off-lattice coordinates."""
    if np.ma.isMaskedArray(coords):
        raise ValueError("Masked coordinates")
    points = []
    for point in coords:
        if not (
            isinstance(point, (tuple, list, np.ndarray))
            and not np.ma.isMaskedArray(point)
            and np.ndim(point) == 1
            and len(point) == 2
            and all(
                isinstance(v, (int, np.integer))
                and not isinstance(v, (bool, np.bool_))
                and int(v) >= 0
                and int(v) % step == 0
                for v in point
            )
        ):
            raise ValueError(f"Expected integer coordinates on the {step} lattice")
        points.append(tuple(map(int, point)))
    if not points or len(set(points)) != len(points):
        raise ValueError("Expected nonempty, unique coordinates")
    return points


def _complete(fields):
    """At this pitch a square fits iff all four corners have a parent field."""
    occupied = {(r // 128, c // 128) for r, c in fields}
    return {
        (y, x)
        for r, c in fields
        for y in (r, r + 64)
        for x in (c, c + 64)
        if all(
            (i // 128, j // 128) in occupied for i in (y, y + 127) for j in (x, x + 127)
        )
    }


def _planes(p, y, x):
    """Combine registered views independently of the detector's scheduler."""
    # In ID order the rotations are 0, 180, 90, 270 degrees, followed by
    # the same four rotations of the reflected input.
    p = p.astype(np.float64)
    pair = p[0] + p[1]
    mirror = (pair + p[4] + p[5]) / 4
    across = (p[2] + p[3] + p[6] + p[7]) / 4
    even = (y + x) % 128 == 0
    cycle_id = (y % 128) // 64 + 2 * ((x % 128) // 64)
    return {
        "single": p[0],
        "pair": pair / 2,
        "mirror": mirror,
        "rotations": p[:4].mean(axis=0),
        "diagonal": (pair + p[6] + p[7]) / 4,
        "weave": mirror if even else across,
        "reverse": across if even else mirror,
        "cycle": p[cycle_id],
        "full": p.mean(axis=0),
    }


def _field(r, c, index, probabilities, taper):
    """Clip intersecting windows against this field by absolute XY extent."""
    denominator = np.zeros((128, 128), np.float64)
    coverage = np.zeros((128, 128), np.uint8)
    total = {name: np.zeros_like(denominator) for name in MODES}
    for y in (r - 64, r, r + 64):
        for x in (c - 64, c, c + 64):
            if (y, x) not in index:
                continue
            top, bottom = max(y, r), min(y, r) + 128
            left, right = max(x, c), min(x, c) + 128
            src = np.s_[top - y : bottom - y, left - x : right - x]
            dst = np.s_[top - r : bottom - r, left - c : right - c]
            raw = probabilities[index[y, x]][(slice(None), *src)]
            weight = taper[src]
            coverage[dst] += 1
            denominator[dst] += weight
            for name, p in _planes(raw, y, x).items():
                total[name][dst] += p * weight
    if not np.all((coverage >= 1) & (coverage <= 4)):
        raise ValueError("Incomplete or repeated coverage")
    for a in total.values():
        a /= denominator
    return total, coverage


def _array(a, shape, dtype, name):
    if (
        not isinstance(a, np.ndarray)
        or np.ma.isMaskedArray(a)
        or a.shape != shape
        or a.dtype != dtype
    ):
        raise ValueError(f"Unexpected shape or dtype for {name}")


def check(origins, valid, keys, probabilities, taper, maps, count):
    """Verify all fields of one segment and return the maximum error per mode.

    Origins index disjoint 128-square fields. Keys index complete stride-64
    windows with eight restored float32 probability planes each. Coverage is
    measured before masking. Scores outside the bool mask must be exactly zero.
    Reject absolute errors over 2e-6, including the complementary-phase identity.
    """
    fields = _coordinates(origins, 128)
    windows = _coordinates(keys, 64)
    if set(windows) != _complete(fields):
        raise ValueError("Expected exactly the complete stride-64 windows")
    shape = (len(fields), 128, 128)
    _array(valid, shape, np.bool_, "valid")
    _array(count, shape, np.uint8, "count")
    _array(taper, (128, 128), np.float32, "taper")
    _array(probabilities, (len(windows), 8, 128, 128), np.float32, "probabilities")
    if not np.all(np.isfinite(taper) & (taper > 0)):
        raise ValueError("Expected a finite positive taper")
    if not (probabilities.min() >= 0 and probabilities.max() <= 1):
        raise ValueError("Expected finite probabilities in [0, 1]")
    if not isinstance(maps, dict) or set(maps) != set(MODES):
        raise ValueError("Expected exactly nine score maps")
    for name, a in maps.items():
        _array(a, shape, np.float32, name)
        if not (a.min() >= 0 and a.max() <= 1) or np.any(a[~valid] != 0):
            raise ValueError(f"Invalid or unmasked score in {name}")

    index = {origin: i for i, origin in enumerate(windows)}
    errors = dict.fromkeys(MODES, 0.0)
    for i, (r, c) in enumerate(fields):
        reference, coverage = _field(r, c, index, probabilities, taper)
        if not np.array_equal(count[i], coverage):
            raise ValueError(f"Raw coverage differs at field {(r, c)}")
        for name, expected in reference.items():
            expected[~valid[i]] = 0
            delta = float(np.max(np.abs(expected - maps[name][i])))
            if delta > LIMIT:
                raise ValueError(f"{name} error {delta} at field {(r, c)}")
            errors[name] = max(errors[name], delta)
        mean = (maps["weave"][i].astype(np.float64) + maps["reverse"][i]) / 2
        if np.max(np.abs(mean - maps["full"][i])) > LIMIT:
            raise ValueError(f"Complementary phases differ from full at {(r, c)}")
    return errors


def replay(folder):
    """Load only the two numerical archives. No model, labels or network."""
    folder = Path(folder)
    names = ("origins", "valid", "keys", "probabilities", "taper")
    with (
        np.load(folder / "windows.npz", allow_pickle=False) as inputs,
        np.load(folder / "maps.npz", allow_pickle=False) as outputs,
    ):
        if sorted(inputs.files) != sorted(names) or sorted(outputs.files) != sorted(
            (*MODES, "count")
        ):
            raise ValueError("Unexpected replay archive members")
        return check(
            *(inputs[key] for key in names),
            {mode: outputs[mode] for mode in MODES},
            outputs["count"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(
        json.dumps(replay(parser.parse_args().folder), sort_keys=True, allow_nan=False)
    )
