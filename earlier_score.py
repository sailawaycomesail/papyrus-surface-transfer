"""Count annotated centers per native output cell. Keep annotation arrays private."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from earlier_grid import CASES, ROOT, STEP, VIEWS, block_index
from earlier_plan import layer, masks
from earlier_predict import digest
from ink_metrics import binary_metrics
from ink_split import lock_or_compare, read

MIN_CENTERS = 88


def counts(case, cache, plan):
    val, train = masks(case, cache)
    ink = layer(case, cache, "inklabels")
    rows = plan["eligible"]
    result = np.zeros((len(rows), 4, 4, 2), dtype=np.int64)
    for group, rc in [("validation", val), ("separate", train)]:
        lookup = {
            tuple(r["block"]): i for i, r in enumerate(rows) if r["group"] == group
        }
        cells = block_index(rc, STEP)
        # Integer packing for the lookup only. Each UV point contributes once.
        nr, nc = (cells // 4).max(0) + 1
        where = np.full((nr, nc), -1, dtype=int)
        for ij, i in lookup.items():
            where[ij] = i
        index = where[tuple((cells // 4).T)]
        keep = index >= 0
        if keep.sum() != plan["counts"][group]["ok_pixels"]:
            raise ValueError("Annotation denominator changed")
        labels = np.zeros(len(rc), dtype=np.int8)
        # Sparse 128-square array, no allocation for the full image.
        blocks = rc // 128
        for ij, tile in ink.items():
            select = (blocks[:, 0] == ij[0]) & (blocks[:, 1] == ij[1])
            labels[select] = tile[tuple((rc[select] % 128).T)]
        rr, cc = (cells[keep] % 4).T
        np.add.at(result, (index[keep], rr, cc, labels[keep]), 1)
    if not result.sum((1, 2, 3)).all():
        raise ValueError("Empty planned block")
    return result


def ranked(labels, score):
    """Tie-aware AP and pair-count AUROC on nonnegative counts [background, ink]."""
    labels = np.asarray(labels)
    score = np.asarray(score)
    if (
        labels.shape != score.shape + (2,)
        or not np.isfinite(score).all()
        or labels.dtype.kind not in "iu"
        or (labels < 0).any()
    ):
        raise ValueError("Expected two counts and a finite score per cell")
    bins = labels.reshape(-1, 2)
    active = bins.sum(1) > 0
    b = bins[active]
    s = score.ravel()[active]
    n, p = map(int, b.sum(0))
    row = {
        "pixels": n + p,
        "ink": p,
        "cells": int(active.sum()),
        "ap": None,
        "auroc": None,
    }
    if p == 0 or n == 0:
        return row
    order = np.argsort(-s, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(s[order])) + 1]
    neg, pos = np.add.reduceat(b[order], starts, axis=0).T
    fp, tp = np.cumsum(neg), np.cumsum(pos)
    row["ap"] = float(np.sum(pos * (tp / (fp + tp))) / p)
    row["auroc"] = int(np.sum(pos * (2 * (n - fp) + neg))) / (2 * p * n)
    return row


def checked(labels, score):
    row = ranked(labels, score)
    # Independent check against literal expansion on annotated pixel centers.
    weights = labels.reshape(-1, 2)
    y = np.repeat(np.tile(np.array([0, 1], np.int8), len(weights)), weights.ravel())
    s = np.repeat(score.ravel(), weights.sum(1))
    other = binary_metrics(y, s)
    for k in ("ap", "auroc"):
        if row[k] != other[k] and not np.isclose(row[k], other[k], rtol=0, atol=1e-12):
            raise ValueError("Expanded metrics differ")
    return row


def summarize(labels, score):
    full = checked(labels, score)
    coverage = labels.sum(-1)
    clear = (coverage >= MIN_CENTERS) & (labels[..., 0] != labels[..., 1])
    majority = labels[..., 1] > labels[..., 0]
    votes = np.stack([clear & ~majority, clear & majority], axis=-1).astype(np.int64)
    per = [ranked(y, s) for y, s in zip(labels, score, strict=True)]
    auc = [r["auroc"] for r in per if r["auroc"] is not None]
    shifted = checked(labels, np.roll(score, (2, 2), axis=(1, 2)))
    return {
        "original": full,
        "shifted": shifted,
        "majority": checked(votes, score),
        "mixed_blocks": len(auc),
        "mean_block_auc": float(np.mean(auc)) if auc else None,
    }


def compare(labels, a, b):
    def delta(y, x, z):
        v = ranked(y, x)["ap"]
        w = ranked(y, z)["ap"]
        return None if v is None or w is None else v - w

    diffs = [delta(y, x, z) for y, x, z in zip(labels, a, b, strict=True)]
    drops = []
    for i in range(len(a)):
        keep = np.arange(len(a)) != i
        drops.append(delta(labels[keep], a[keep], b[keep]))

    def stats(values):
        d = np.array([v for v in values if v is not None])
        return {
            "higher": int((d > 1e-12).sum()),
            "lower": int((d < -1e-12).sum()),
            "ties": int((np.abs(d) <= 1e-12).sum()),
            "undefined": len(values) - len(d),
            "min_median_max": np.percentile(d, [0, 50, 100]).tolist()
            if len(d)
            else None,
        }

    return {
        "pooled": delta(labels, a, b),
        "per_block": stats(diffs),
        "omit_one": stats(drops),
    }


def report(labels, scores, rows):
    data = {}
    for group in ("validation", "separate"):
        use = np.array([r["group"] == group for r in rows])
        a = labels[use]
        methods = {m: scores[m][use] for m in VIEWS}
        data[group] = {
            "blocks": int(use.sum()),
            "views": {m: summarize(a, v) for m, v in methods.items()},
            "smooth_difference": {
                m: compare(a, methods["smooth"], methods[m])
                for m in ("unchanged", "axial", "affine")
            },
        }
    return data


def evaluate(case, cache):
    plan = read(ROOT / (case + "-plan.json"))
    labels = counts(case, cache, plan)
    with np.load(ROOT / (case + "-scores.npz"), allow_pickle=False) as f:
        scores = dict(f)
    if {k: digest(v) for k, v in scores.items()} != read(
        ROOT / (case + "-scores.json")
    ) or scores["block"].tolist() != [r["block"] for r in plan["eligible"]]:
        raise ValueError("Scores or positions changed")
    results = report(labels, scores, plan["eligible"])
    lock_or_compare(ROOT / (case + "-metrics.json"), results)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=CASES)
    p.add_argument("cache", type=Path)
    args = p.parse_args()
    print(json.dumps(evaluate(args.case, args.cache), indent=2, allow_nan=False))
