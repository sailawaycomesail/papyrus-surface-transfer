"""Paired PHerc0009B ranking comparisons on fixed, disjoint 128-square fields."""

from __future__ import annotations

from collections.abc import Mapping
from math import fsum

import numpy as np

from ink_metrics import binary_metrics

METHODS = (
    "reference",
    "previous",
    "unchanged",
    "axial",
    "native",
    "wide",
    "smooth",
    "guard",
)
PAIR = ("native", "guard")
CONTRASTS = (
    ("guard", "native"),
    ("guard", "unchanged"),
    ("guard", "axial"),
    ("native", "unchanged"),
    ("native", "axial"),
    ("wide", "native"),
    ("smooth", "native"),
    ("guard", "wide"),
    ("guard", "smooth"),
    ("axial", "unchanged"),
    ("unchanged", "previous"),
    ("guard", "previous"),
    ("guard", "reference"),
    ("guard", "raw"),
    ("native", "raw"),
)
OFFSETS = {
    "center": (0, 0),
    "row_minus8": (-8, 0),
    "row_plus8": (8, 0),
    "col_minus8": (0, -8),
    "col_plus8": (0, 8),
}
METRICS = ("ap", "auroc")
SIDE = 128


def _array(a, shape, dtype, name):
    if np.ma.isMaskedArray(a):
        raise ValueError(f"Use an explicit boolean mask for {name}")
    x = np.asarray(a)
    if x.shape != shape or x.dtype.newbyteorder("=") != np.dtype(dtype):
        raise ValueError(f"{name} must be {np.dtype(dtype)} with shape {shape}")
    return x


def _inputs(scores, valid, labels, mask, origins):
    for data in (scores, valid):
        if not isinstance(data, Mapping) or set(data) != set(METHODS):
            raise ValueError("Both mappings must have exactly the eight study methods")
    rc = np.asarray(origins)
    if (
        np.ma.isMaskedArray(origins)
        or rc.ndim != 2
        or rc.shape[1] != 2
        or not len(rc)
        or rc.dtype.kind not in "iu"
        or (rc < 0).any()
    ):
        raise ValueError("Expected nonnegative integer origins of shape [N,2], N > 0")
    origins = rc.tolist()
    for i, (r, c) in enumerate(origins):
        if any(abs(r - a) < SIDE and abs(c - b) < SIDE for a, b in origins[:i]):
            raise ValueError("Overlapping fields would count a global pixel twice")
    shape = (len(origins), SIDE, SIDE)
    labels = _array(labels, shape, bool, "labels")
    mask = _array(mask, shape, bool, "mask")
    scores = {m: _array(scores[m], shape, np.float32, m) for m in METHODS}
    valid = {m: _array(valid[m], shape, bool, f"valid[{m}]") for m in METHODS}
    for m in METHODS:
        x = scores[m][valid[m]]
        if not np.all((x >= 0) & (x <= 1)):
            raise ValueError(
                f"{m} requires finite probabilities in [0,1] wherever valid"
            )
    return scores, valid, labels, mask, origins


def _counts(y):
    return _totals(int(y.size), int(np.count_nonzero(y)))


def _totals(n, p):
    return {
        "n_supervised": n,
        "n_positive": p,
        "n_negative": n - p,
        "prevalence": p / n if n else None,
    }


def _coverage(labels, mask, valid):
    counts = _counts(labels[mask])
    by_support = {}
    for name, support in valid.items():
        available = _counts(labels[mask & support])
        by_support[name] = {
            **available,
            "n_valid": int(np.count_nonzero(support)),
            "n_omitted": counts["n_supervised"] - available["n_supervised"],
            "n_positive_omitted": counts["n_positive"] - available["n_positive"],
        }
    return {"n_pixels": int(mask.size), **counts, "by_support": by_support}


def _minus(a, b):
    return {
        k: a[k] - b[k] if a[k] is not None and b[k] is not None else None
        for k in METRICS
    }


def _results(methods):
    return {
        "methods": methods,
        "differences": {
            f"{m}_minus_{base}": _minus(methods[m], methods[base])
            for m, base in CONTRASTS
            if m in methods and base in methods
        },
    }


def _status(counts):
    if not counts["n_supervised"]:
        return "no_supervision"
    if not counts["n_positive"] or not counts["n_negative"]:
        return "single_class"
    return "ok"


def _row(scores, labels, keep):
    y = labels[keep].astype(np.int8)
    counts = _counts(y)
    status = _status(counts)
    methods = {}
    for m, score in scores.items():
        r = binary_metrics(y, score[keep])
        if r["status"] != status:
            raise ValueError("Metric and common support disagree")
        methods[m] = {k: r[k] for k in METRICS}
    return {**counts, "status": status, **_results(methods)}


def _deletions(x, y, fields):
    """Rank the retained pixels without sorting the entire pool N times.

    Only thresholds with positives can change recall or contribute positive-
    negative pairs. Count negatives strictly below and at or below each, then
    subtract the omitted field's contribution at exactly those thresholds.
    """
    thresholds, positive = np.unique(x[y], return_counts=True)
    positive = positive.astype(np.int64, copy=False)
    negative = np.sort(x[~y])
    lower = negative.searchsorted(thresholds, side="left")
    upper = negative.searchsorted(thresholds, side="right")
    n_positive = int(np.count_nonzero(y))
    start = 0
    for row in fields:
        stop = start + row["n_supervised"]
        a, b = x[start:stop], y[start:stop]
        start = stop
        p = n_positive - row["n_positive"]
        q = len(negative) - row["n_negative"]
        if not p or not q:
            yield dict.fromkeys(METRICS)
            continue
        removed = np.sort(a[~b])
        below = lower - removed.searchsorted(thresholds, side="left")
        at_most = upper - removed.searchsorted(thresholds, side="right")
        mass = positive - np.bincount(
            thresholds.searchsorted(a[b]), minlength=len(positive)
        )
        tp = np.cumsum(mass[::-1], dtype=np.int64)[::-1]
        # An entirely deleted top threshold has zero mass and may have no hits.
        precision = tp / np.maximum(1, tp + q - below)
        yield {
            "ap": fsum(mass * precision) / p,
            "auroc": float(
                np.sum(mass * (below + at_most), dtype=np.int64) / (2 * p * q)
            ),
        }


def _influence(scores, labels, keep, fields):
    y = labels[keep]
    n_positive = int(np.count_nonzero(y))
    by_method = {m: list(_deletions(s[keep], y, fields)) for m, s in scores.items()}
    rows = []
    for i, row in enumerate(fields):
        counts = _totals(len(y) - row["n_supervised"], n_positive - row["n_positive"])
        rows.append(
            {
                "omitted_rc": row["origin_rc"],
                **counts,
                "status": _status(counts),
                **_results({m: r[i] for m, r in by_method.items()}),
            }
        )
    return rows


def _panel(scores, labels, keep, origins, *, influence=True):
    fields = [
        {
            "origin_rc": rc,
            **_row({m: x[i] for m, x in scores.items()}, labels[i], keep[i]),
        }
        for i, rc in enumerate(origins)
    ]
    mixed = [r["methods"] for r in fields if r["status"] == "ok"]
    means = {
        m: {
            k: fsum(r[m][k] for r in mixed) / len(mixed) if mixed else None
            for k in METRICS
        }
        for m in scores
    }
    panel = {
        "pooled": _row(scores, labels, keep),
        "fields": fields,
        "macro": {
            "n_fields": len(fields),
            "n_mixed_fields": len(mixed),
            **_results(means),
        },
    }
    if influence:
        panel["leave_one_out"] = _influence(scores, labels, keep, fields)
    return panel


def _shift(scores, labels, mask, common, origins):
    # Keep truth fixed. Shift only the sampled score within each field.
    def crop(x, dr=0, dc=0):
        return x[:, 8 + dr : SIDE - 8 + dr, 8 + dc : SIDE - 8 + dc]

    keep = crop(mask).copy()
    for delta in OFFSETS.values():
        keep &= crop(common, *delta)
    panels = {}
    for name, delta in OFFSETS.items():
        views = {m: crop(x, *delta) for m, x in scores.items()}
        panels[name] = {
            "offset_rc": list(delta),
            **_panel(views, crop(labels), keep, origins, influence=False),
        }
    baseline = panels["center"]["pooled"]["methods"]
    for name, row in panels.items():
        if name != "center":
            row["pooled_minus_center"] = {
                m: _minus(row["pooled"]["methods"][m], baseline[m]) for m in scores
            }
    return panels


def evaluate(scores, valid, labels, mask, origins):
    """Return JSON-ready paired metrics without changing inputs.

    Each method supplies float32 probabilities and boolean validity [N,128,128].
    Labels and supervision mask are boolean arrays of that shape. Origins are
    disjoint global (row, column) starts in a single canvas. See NINE_METRICS.md.
    """
    scores, valid, labels, mask, origins = _inputs(scores, valid, labels, mask, origins)
    common = np.logical_and.reduce([valid[m] for m in METHODS])
    pair = valid["native"] & valid["guard"]
    supports = {**valid, "common": common, "native_guard": pair}
    return {
        "coverage": {
            "pooled": _coverage(labels, mask, supports),
            "fields": [
                {
                    "origin_rc": rc,
                    **_coverage(
                        labels[i], mask[i], {m: x[i] for m, x in supports.items()}
                    ),
                }
                for i, rc in enumerate(origins)
            ],
        },
        "common": _panel(scores, labels, mask & common, origins),
        "native_guard": _panel(
            {m: scores[m] for m in PAIR}, labels, mask & pair, origins
        ),
        "shift": _shift(scores, labels, mask, common, origins),
    }


def _raw_coverage(labels, mask, finite, regions):
    def eligible(keep):
        return {
            **_counts(labels[keep]),
            "n_omitted_nonfinite": int(np.count_nonzero(keep & ~finite)),
            "n_positive_omitted_nonfinite": int(
                np.count_nonzero(keep & ~finite & labels)
            ),
        }

    return {
        "n_pixels": int(mask.size),
        "n_nonfinite_raw": int(np.count_nonzero(~finite)),
        **eligible(mask),
        "by_region": {m: eligible(mask & region) for m, region in regions.items()},
    }


def ablation(raw_scores, scores, valid, labels, mask, origins):
    """Compare the unmasked registered native render with the masked pipelines.

    Raw probabilities have no geometry gate. Count every nonfinite raw value,
    excluding it from all raw comparisons. All other inputs follow evaluate().
    """
    scores, valid, labels, mask, origins = _inputs(scores, valid, labels, mask, origins)
    raw = _array(raw_scores, mask.shape, np.float32, "raw_scores")
    finite = np.isfinite(raw)
    if np.any(finite & ((raw < 0) | (raw > 1))):
        raise ValueError("Finite raw probabilities must be in [0,1]")
    regions = {
        "raw_all": np.ones_like(mask),
        "guard_rejected": ~valid["guard"],
        "guard_accepted": valid["guard"],
        "guard_restored": valid["guard"] & ~valid["native"],
        "common": np.logical_and.reduce([valid[m] for m in METHODS]),
        "triple": valid["native"] & valid["guard"],
    }
    result = {
        "coverage": {
            "pooled": _raw_coverage(labels, mask, finite, regions),
            "fields": [
                {
                    "origin_rc": rc,
                    **_raw_coverage(
                        labels[i],
                        mask[i],
                        finite[i],
                        {m: x[i] for m, x in regions.items()},
                    ),
                }
                for i, rc in enumerate(origins)
            ],
        }
    }
    for name, region in regions.items():
        methods = {"raw": raw}
        if name not in {"raw_all", "guard_rejected"}:
            methods["guard"] = scores["guard"]
        if name in {"triple", "common"}:
            methods["native"] = scores["native"]
        result[name] = _panel(
            methods, labels, mask & region & finite, origins, influence=False
        )
    return result
