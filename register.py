"""Fit and validate sparse 3-D registrations for paired Vesuvius rescans."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from coarse import PAIRS, initial_shift, preview
from ct import Volume
from scipy import ndimage, signal

OUT = Path(__file__).resolve().parent / "results"
N_HEIGHTS = 21
MIN_NCC = 0.60
MAX_TRAIN_RESIDUAL = 1.5


def landmarks(preview):
    """Select four spatially diverse bright 64-cubes from each source height."""
    occupied = (preview > 60).mean(axis=(1, 2)) > 0.04
    runs = np.flatnonzero(np.diff(np.r_[False, occupied, False])).reshape(-1, 2)
    lo, hi = max(runs, key=lambda r: r[1] - r[0])
    pad = max(4, (hi - lo) * 0.035)
    heights = np.linspace((lo + pad) / 2, (hi - pad) / 2, N_HEIGHTS).round().astype(int)
    for k, z in enumerate(heights):
        # A 2x2x2 group at level 5 maps to one level 0 chunk.
        plane = preview[2 * z : 2 * z + 2].mean(axis=0)
        h, w = np.array(plane.shape) // 2
        cells = plane[: 2 * h, : 2 * w].reshape(h, 2, w, 2).mean(axis=(1, 3))
        coords = np.argwhere(cells >= max(45, np.percentile(cells, 99.2) * 0.72))
        if len(coords) < 4:
            raise ValueError(f"Too few bright cells at {z}")
        # Greedy farthest-point sampling starts with the most central cell.
        chosen = [
            coords[np.argmin(np.linalg.norm(coords - coords.mean(axis=0), axis=1))]
        ]
        for _ in range(3):
            distances = np.min(np.linalg.norm(coords[:, None] - chosen, axis=2), axis=1)
            chosen.append(coords[np.argmax(distances)])
        for y, x in chosen:
            yield ("test" if k % 4 == 2 else "train"), tuple(map(int, (z, y, x)))


def highpass(block):
    arr = np.asarray(block, np.float32)
    return ndimage.gaussian_filter(arr, 0.75) - ndimage.gaussian_filter(arr, 4)


def window_mean(block, width):
    means = ndimage.uniform_filter(block, size=width, output=np.float64)
    return means[
        tuple(slice(width // 2, size - width + width // 2 + 1) for size in block.shape)
    ]


def ncc(search, template):
    """Valid normalized correlation with a separate mean and norm in each window."""
    t = template - template.mean()
    width = t.shape[0]
    var = window_mean(search * search, width) - window_mean(search, width) ** 2
    denom = np.sqrt(np.maximum(var, 1e-8)) * t.std() * t.size
    return signal.correlate(search, t, mode="valid", method="fft") / np.maximum(
        denom, 1e-6
    )


def subvoxel(c, p):
    """Peak of a 3-D quadratic fitted by centered finite differences."""
    r = c[tuple(slice(i - 1, i + 2) for i in p)]
    axes = np.eye(3, dtype=int)

    def v(offset):
        return r[tuple(1 + offset)]

    g = np.array([(v(i) - v(-i)) / 2 for i in axes])
    h = np.diag([v(i) + v(-i) - 2 * v(0 * axes[0]) for i in axes])
    for i in range(3):
        for j in range(i):
            u, w = axes[i], axes[j]
            h[i, j] = h[j, i] = (v(u + w) + v(-u - w) - v(u - w) - v(w - u)) / 4
    if np.linalg.eigvalsh(h).max() < -1e-8:
        delta = np.linalg.solve(h, -g)
        if np.abs(delta).max() <= 1:
            return delta
    return np.zeros(3)


def match(old, new, shift_chunks, item):
    split, idx = item
    a = old.chunk(idx)
    origin = np.asarray(idx) * 64
    target_start = origin + np.array([(shift_chunks - 1) * 64, 0, 0])
    b = new.box(target_start, (192, 64, 64))
    t = highpass(a)[12:52, 12:52, 12:52]
    c = ncc(highpass(b), t)
    p = np.asarray(np.unravel_index(c.argmax(), c.shape))
    boundary = bool(np.any((p == 0) | (p == np.array(c.shape) - 1)))
    offset = np.zeros(3) if boundary else subvoxel(c, p)
    score = float(c[tuple(p)])
    return {
        "split": split,
        "old_xyz": (origin + 31.5)[::-1].tolist(),
        "new_xyz": (target_start + p + offset + 19.5)[::-1].tolist(),
        "peak_ncc": score,
        "boundary_peak": boundary,
        "reliable": bool(not boundary and score >= MIN_NCC),
    }


def fit_affine(x, y, train):
    """Robustly fit training data only. Never trim evaluation points by residual."""
    keep = train.copy()
    for _ in range(15):
        if np.linalg.matrix_rank(x[keep]) != 4:
            raise ValueError("Insufficient independent training samples")
        reg = np.linalg.lstsq(x[keep], y[keep], rcond=None)[0]
        errors = np.linalg.norm(x @ reg - y, axis=1)
        threshold = max(MAX_TRAIN_RESIDUAL, np.median(errors[keep]) * 3)
        pruned = keep & (errors <= threshold)
        if np.array_equal(pruned, keep):
            return reg, keep
        keep = pruned
    raise ValueError("Trimming did not converge")


def stats(x):
    return {
        "n": len(x),
        "median": float(np.median(x)),
        "p95": float(np.percentile(x, 95)),
        "maximum": float(np.max(x)),
        "rms": float(np.sqrt(np.mean(x * x))),
    }


def process(sample):
    old_id, new_id = PAIRS[sample]
    old, new = (Volume(sample, i) for i in PAIRS[sample])
    source, dest = (preview(sample, i) for i in PAIRS[sample])
    selection = list(landmarks(source))
    # Only use training heights for initializing the search window.
    train_z = sorted({idx[0] * 2 for split, idx in selection if split == "train"})
    shift = initial_shift(source, dest, train_z)
    print(sample, "coarse dz", shift, flush=True)
    points = []
    with ThreadPoolExecutor(3) as pool:
        for p in pool.map(
            partial(match, old, new, int(np.rint(shift / 64))), selection
        ):
            points.append(p)
            if len(points) % 4 == 0:
                print(
                    sample,
                    len(points),
                    p["old_xyz"][-1],
                    np.round([q["peak_ncc"] for q in points[-4:]], 2),
                    np.round(np.subtract(p["new_xyz"], p["old_xyz"]), 2),
                    flush=True,
                )
    x = np.column_stack(([p["old_xyz"] for p in points], np.ones(len(points))))
    y = np.array([p["new_xyz"] for p in points])
    train = np.array([p["split"] == "train" and p["reliable"] for p in points])
    test = np.array([p["split"] == "test" and p["reliable"] for p in points])
    reg, keep = fit_affine(x, y, train)
    identity_err = np.linalg.norm(y - x[:, :3], axis=1)
    translation = np.median(y[train] - x[train, :3], axis=0)
    translation_err = np.linalg.norm(y - x[:, :3] - translation, axis=1)
    err = np.linalg.norm(y - x @ reg, axis=1)
    for p, used, e in zip(points, keep, err):
        p.update(used_for_fit=bool(used), residual_voxels=float(e))
    report = {
        "sample": sample,
        "old_id": old_id,
        "new_id": new_id,
        "convention": "old to new, level 0 voxel XYZ, multiply [x,y,z,1] column",
        "source_shape_zyx": old.shape,
        "target_shape_zyx": new.shape,
        "coarse_shift_z": shift,
        "matrix": reg.T.tolist(),
        "training_median_translation_xyz": translation.tolist(),
        "train_reliable": int(train.sum()),
        "train_used": int(keep.sum()),
        "test_total": sum(p["split"] == "test" for p in points),
        "test_reliable": int(test.sum()),
        "train_affine": stats(err[keep]),
        "test_identity": stats(identity_err[test]),
        "test_translation": stats(translation_err[test]),
        "test_affine": stats(err[test]),
        "points": points,
    }
    print(
        sample,
        json.dumps({k: v for k, v in report.items() if k != "points"}),
        flush=True,
    )
    OUT.mkdir(exist_ok=True)
    (OUT / f"{sample}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "samples", nargs="*", help="Sample names. Default is all three."
    )
    opts = parser.parse_args()
    for sample in opts.samples or PAIRS:
        process(sample)
