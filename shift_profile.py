# SPDX-License-Identifier: MIT
"""Smooth XYZ corrections to the two fixed, local affine registrations."""

from __future__ import annotations

from functools import lru_cache
from itertools import product

import numpy as np
from local_source import load
from scipy.spatial.distance import cdist

# Vertical length in level-zero voxels, ridge penalty, relative horizontal precision.
PARAMETERS = {"PHerc0343": (256, 0.05, 0.0625), "PHerc0343P": (192, 0.25, 0.0625)}


def training(sample):
    """Only the earlier training correspondences retained by its robust affine fit."""
    if sample not in PARAMETERS:
        raise ValueError("No local fit for this scan")
    record = load("training")[sample]
    rows = [record["rows"][i] for i in record["fit"]["kept_indices"]]
    if not all(r["reliable"] and r["row"]["split"] == "train" for r in rows):
        raise ValueError("Unexpected landmark in the training set")
    return tuple(
        np.asarray([r[k] for r in rows], float) for k in ("old_xyz", "new_xyz")
    )


def kernel(q, x, scale, weight):
    return np.exp(
        -0.5 * cdist(q, x, "sqeuclidean", w=np.array([weight, weight, 1.0])) / scale**2
    )


def fit(x, y, params):
    length, penalty, weight = params
    design = np.column_stack((x, np.ones(len(x))))
    matrix, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank != 4:
        raise ValueError("Insufficient spatial coverage")
    if not length:
        return matrix, None
    gram = kernel(x, x, length, weight)
    return matrix, np.linalg.solve(gram + penalty * np.eye(len(x)), y - design @ matrix)


def predict(x, model, params, q):
    matrix, weights = model
    base = np.column_stack((q, np.ones(len(q)))) @ matrix
    if weights is not None:
        length, _, weight = params
        base += kernel(q, x, length, weight) @ weights
    return base


@lru_cache(maxsize=2)
def _model(sample):
    x, y = training(sample)
    params = PARAMETERS[sample]
    return x, fit(x, y, params), params


def apply_profile(sample, xyz):
    """Map valid, absolute level-zero XYZ. Only evaluated near the listed surfaces."""
    a = np.asarray(xyz, dtype=float)
    if not a.ndim or a.shape[-1] != 3 or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Supply only valid source XYZ coordinates")
    x, model, params = _model(sample)
    points = a.reshape(-1, 3)
    result = np.empty_like(points)
    for start in range(0, len(points), 4096):
        section = slice(start, start + 4096)
        result[section] = predict(x, model, params, points[section])
    return result.reshape(a.shape)


def candidates():
    yield (0, 0.05, 0)
    yield from product(
        (64, 96, 128, 192, 256, 384), (0.05, 0.25, 1.0), (0, 0.0625, 1.0)
    )


def score(sample):
    """Development scores, conditional on the original training inlier set."""
    x, y = training(sample)
    groups = [
        x[:, 2],
        np.unique(x // 1024, axis=0, return_inverse=True)[1],
        x[:, 2] // 256,
    ]
    results = []
    for params in candidates():
        scores = []
        for group in groups:
            pred = np.empty_like(x)
            for label in np.unique(group):
                test = group == label
                model = fit(x[~test], y[~test], params)
                pred[test] = predict(x[~test], model, params, x[test])
            errors = np.linalg.norm(pred - y, axis=1)
            scores.append(
                [
                    float(np.median(errors)),
                    float(np.quantile(errors, 0.95)),
                    float(np.mean(errors)),
                ]
            )
        results.append(
            {
                "parameters": list(params),
                "by_fold_type": scores,
                "loss": float(np.mean(scores)),
            }
        )
    results.sort(key=lambda r: r["loss"])
    if tuple(results[0]["parameters"]) != PARAMETERS[sample]:
        raise ValueError("Training selection changed")
    return results


if __name__ == "__main__":
    import json

    print(json.dumps({s: score(s) for s in PARAMETERS}, indent=2, allow_nan=False))
