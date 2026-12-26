# SPDX-License-Identifier: MIT
"""Matched, displaced and paired summaries for the PHerc0343P fine comparison."""

from __future__ import annotations

from statistics import median

import numpy as np

PLACEMENTS = ("source", "identity", "axial", "affine", "profile")
SIGNALS = ("blurred", "raw")
PLANES = ("depth_-6", "depth_-3", "depth_0", "depth_+3", "depth_+6")


def corr(a, b):
    """Pearson correlation at one offset, undefined for a constant field."""
    if a.shape != b.shape or a.shape not in ((12, 12), (20, 20)):
        raise ValueError("Expected equal 20 × 20 or 12 × 12 fields")
    a, b = a.astype(float).ravel(), b.astype(float).ravel()
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite CT")
    if a.max() == a.min() or b.max() == b.min():
        return None
    a -= a.mean()
    b -= b.mean()
    denom = np.sqrt((a @ a) * (b @ b))
    return None if denom == 0 else float((a @ b) / denom)


def metric(x, y):
    """Same depth, shifts along the normal, and in-plane shifts of the fine image."""
    if x.shape != y.shape or x.shape != (5, 20, 20):
        raise ValueError("Expected two five-plane cells")
    matched = [corr(a, b) for a, b in zip(x, y, strict=True)]
    entry = dict(zip(PLANES, matched, strict=True))
    entry["mean_five"] = None if None in matched else float(np.mean(matched))
    entry["wrong_-6"] = corr(x[2], y[0])
    entry["wrong_+6"] = corr(x[2], y[4])
    for dr, dc in ((0, 0), (-4, 0), (4, 0), (0, -4), (0, 4)):
        entry[f"center12_r{dr:+}_c{dc:+}"] = corr(
            x[2, 4:16, 4:16], y[2, 4 + dr : 16 + dr, 4 + dc : 16 + dc]
        )
    return entry


def summary(arr):
    values = [v for v in arr if v is not None]
    return {"n": len(values), "median": median(values) if values else None}


def compare(rows):
    """Preserve undefined pairs and all signed differences in input order."""
    if not rows:
        raise ValueError("No cells")
    report = {}
    for key in rows[0]["arms"]["source"]:
        values = {k: [r["arms"][k][key] for r in rows] for k in PLACEMENTS}
        pairs = [
            None if a is None or p is None else p - a
            for a, p in zip(values["affine"], values["profile"], strict=True)
        ]
        result = {k: summary(v) for k, v in values.items()}
        result["profile_minus_affine"] = {
            **summary(pairs),
            "differences": pairs,
            "wins": sum(p > 0 for p in pairs if p is not None),
            "ties": pairs.count(0),
            "losses": sum(p < 0 for p in pairs if p is not None),
        }
        report[key] = result
    return report


def spatial_bands(pairs):
    """Summaries in 8 equal bands. No pooling with the nine-site pilot."""
    if len(pairs) != 96:
        raise ValueError("Expected 96 spatial cells")
    groups = [pairs[i : i + 12] for i in range(0, len(pairs), 12)]
    omitted = [
        summary(pairs[:i] + pairs[i + 12 :])["median"] for i in range(0, len(pairs), 12)
    ]
    ok = [x for x in omitted if x is not None]
    values = [x for x in pairs if x is not None]
    return {
        "over": sum(x > 0.01 for x in values),
        "under": sum(x < -0.01 for x in values),
        "within": sum(abs(x) <= 0.01 for x in values),
        "missing": pairs.count(None),
        "by_band": [summary(g)["median"] for g in groups],
        "omit_one_band": omitted,
        "omit_one_range": [min(ok), max(ok)] if ok else None,
    }


def scores(rows):
    """Rebuild the complete tables shown in the review directly from the ledger."""
    out = {}
    for signal in SIGNALS:
        patches = [
            {
                "id": r["id"],
                "cell_rc": r["cell_rc"],
                "arms": r["expected"][signal],
                "stencils_with_any_zero_by_depth": r["zero_stencils"],
                "zeros_by_depth": {k: r["zeros"][k] for k in (*PLACEMENTS, signal)},
            }
            for r in rows
        ]
        out[signal] = {"patches": patches, "summary": compare(patches)}
    return out


def tables(spec):
    out = {}
    for name, rows in spec["samples"].items():
        group = {}
        for signal, result in scores(rows).items():
            summary_rows = result["summary"]
            row = {
                "summary": summary_rows,
                "stencils_including_zeros": sum(sum(r["zero_stencils"]) for r in rows),
                "samples_equal_zero": sum(
                    sum(r["zeros"][arm]) for r in rows for arm in (*PLACEMENTS, signal)
                ),
            }
            if name == "spatial":
                row.update(
                    spatial_bands(
                        summary_rows["depth_0"]["profile_minus_affine"]["differences"]
                    )
                )
            group[signal] = row
        out[name] = group
    return out
