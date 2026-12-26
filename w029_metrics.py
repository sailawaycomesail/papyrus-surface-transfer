# SPDX-License-Identifier: MIT
"""Paired, common-support ranking and boundary checks for PHerc1667 w029.

All scores enter as float32 arrays in the original field coordinates. Higher
means a stronger response. No threshold is tuned and no score is imputed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from eight_metrics import _components
from ink_metrics import binary_metrics
from p2_rank import rank

from cycle_seams import _index, jumps, summarize
from sweep_views import MODES

TOLERANCE = 2e-14
COMPARISONS = {"weave_vs_mirror": "weave", "full_vs_mirror": "full"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _validate(origins, labels, mask, safe, maps, count):
    """Validate common spatial support before ranking any method."""
    _require(not np.ma.isMaskedArray(origins), "Masked origins")
    coords = list(_index(origins))
    _require(
        all(max(pair) <= 2**31 - 128 for pair in coords),
        "Global coordinates exceed the component index range",
    )
    shape = (len(coords), 128, 128)

    def check(x, dtype):
        _require(
            isinstance(x, np.ndarray)
            and not np.ma.isMaskedArray(x)
            and x.dtype == dtype
            and x.shape == shape,
            f"Expected {np.dtype(dtype)} array shaped {shape}",
        )

    for x in (labels, mask, safe):
        check(x, bool)
    check(count, np.uint8)
    _require(not np.any(safe & ~mask), "Safe support is not a subset of the mask")
    _require(count.min() >= 1 and count.max() <= 4, "Expected 1 to 4 windows")
    _require(isinstance(maps, Mapping) and set(maps) == set(MODES), "Mode set mismatch")
    for mode in MODES:
        check(maps[mode], np.float32)
        _require(np.isfinite(maps[mode][mask]).all(), "Nonfinite response on support")
    return np.asarray(coords, dtype=np.int64)


def _row(y, values, audit):
    """Threshold blocks and separate class ranks must agree, including ties."""
    truth = y.astype(np.int8)
    n = len(y)
    p = int(np.count_nonzero(y))
    status = "no_supervision" if not n else "single_class" if p in (0, n) else "ok"
    row = {"n": n, "positives": p, "status": status}
    for name in MODES:
        x = values[name]
        scores = rank(y, x)
        check = binary_metrics(truth, x)
        _require(
            check["n_supervised"] == n
            and check["n_positive"] == p
            and check["status"] == status,
            "Independent metric support differs",
        )
        for key, a in scores.items():
            b = check[key]
            if status == "ok":
                _require(a is not None and b is not None, "Missing mixed-class metric")
                error = abs(a - b)
                _require(error <= TOLERANCE, "Independent " + key + " differs")
                audit["numeric_ranks"] += 1
                audit["max_abs_rank_error"] = max(audit["max_abs_rank_error"], error)
            else:
                _require(a is None and b is None, "Unexpected one-class rank")
                audit["null_ranks"] += 1
        row[name] = scores
    row["delta_ap"] = {
        k: row[mode]["ap"] - row["mirror"]["ap"] if status == "ok" else None
        for k, mode in COMPARISONS.items()
    }
    return row


def _within(rows, key):
    values = [r["delta_ap"][key] for r in rows if r["status"] == "ok"]
    return {
        "mixed": len(values),
        "wins": sum(x > 0 for x in values),
        "ties": sum(x == 0 for x in values),
        "losses": sum(x < 0 for x in values),
        "mean_delta_ap": math.fsum(values) / len(values) if values else None,
    }


def evaluate(origins, labels, mask, safe, maps, count):
    """Compute pooled weave minus mirror AP and predeclared diagnostics.

    Origins are global (row, column) coordinates on the 128 lattice. Supply
    Boolean labels, the final eligible mask and its spatially buffered subset
    in [field,128,128] order. The caller builds both masks before evaluation.
    Each mode uses exactly those pixels. Only mixed fields enter the unweighted
    mean change and win counts. Equal AP is an exact tie. Empty and one-class
    panels have null AP and AUROC. Seams use the full eligibility mask.
    """
    rc = _validate(origins, labels, mask, safe, maps, count)
    audit = {
        "absolute_tolerance": TOLERANCE,
        "numeric_ranks": 0,
        "null_ranks": 0,
        "max_abs_rank_error": 0.0,
    }
    # Flatten only eligible pixels, preserving the order used by _components.
    y = labels[mask]
    arrays = {name: maps[name][mask] for name in MODES}
    components, first = _components(mask, rc)
    contexts = count[mask]

    def panel(selection):
        data = {name: x[selection] for name, x in arrays.items()}
        return _row(y[selection], data, audit)

    out = {
        "pooled": panel(slice(None)),
        "safe": panel(safe[mask]),
        "count4": panel(contexts == 4),
        "count_lt4": panel(contexts < 4),
        "regions": [
            {"id": i + 1, "first_rc": start, **panel(components == i)}
            for i, start in enumerate(first)
        ],
    }
    fields = []
    start = 0
    for origin, size in zip(rc.tolist(), mask.sum((1, 2)).tolist(), strict=True):
        end = start + size
        fields.append({"origin": origin, **panel(slice(start, end))})
        start = end
    for rows in (fields, out["regions"], [out["count4"], out["count_lt4"]]):
        for k in ("n", "positives"):
            _require(sum(r[k] for r in rows) == out["pooled"][k], "Partition mismatch")
    out["primary"] = out["pooled"]["delta_ap"]["weave_vs_mirror"]
    out["fields"] = fields
    out["within"] = {k: _within(fields, k) for k in COMPARISONS}
    out["seams"] = {name: summarize([jumps(rc, mask, maps[name])]) for name in MODES}
    out["audit"] = audit
    return out
