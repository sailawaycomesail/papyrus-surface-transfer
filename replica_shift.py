"""Exploratory localization check using every circular shift within complete tiles.

The primary AP comparison stands separately. This rank contrast gives each
two-class tile equal weight. Only cross-tile aggregate summaries are saved.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from cross_predict import VIEWS
from ink_split import lock_or_compare, read
from replica_score import ROOT, load


def ranks(tile):
    if not np.isfinite(tile).all() or tile.ndim != 2:
        raise ValueError("Require finite 2D logits")
    return (
        rankdata(tile.astype(np.float64), method="average").reshape(tile.shape) - 0.5
    ) / tile.size


def contrasts(truth, score):
    """Difference in class means of within-tile fractional ranks after rolling scores."""
    if truth.shape != score.shape or not np.isin(truth, [-1, 0, 1]).all():
        raise ValueError("Unexpected labels or score size")
    a, b = truth == 1, truth == 0
    if not a.any() or not b.any():
        raise ValueError("Both classes required")
    weight = a / a.sum() - b / b.sum()
    values = ranks(score)
    z = np.fft.ifft2(np.fft.fft2(weight) * np.fft.fft2(values).conj()).real
    for u, v in ((0, 0), (1, -3), (score.shape[0] // 2, score.shape[1] // 2)):
        direct = (weight * np.roll(values, (u, v), axis=(0, 1))).sum()
        if abs(direct - z[u, v]) > 1e-12:
            raise ValueError("FFT and rolled contrasts differ")
    return z


def summary(y, scores, full):
    use = full & (y == 1).any((1, 2)) & (y == 0).any((1, 2))
    if not use.any():
        raise ValueError("No eligible mixed tile")
    report = {"tiles": int(use.sum()), "pixels": int((y[use] >= 0).sum()), "views": {}}
    for m in VIEWS:
        z = np.mean(
            [contrasts(t, s) for t, s in zip(y[use], scores[m][use], strict=True)],
            axis=0,
        )
        # Round before counting ties. Zero-translation agreement is never optimized.
        z = np.round(z, 10)
        observed = float(z[0, 0])
        other = z.ravel()[1:]
        report["views"][m] = {
            "zero_shift": observed,
            "other_shifts": int(other.size),
            "at_least_as_high": int((other >= observed).sum()),
            "other_p05_median_p95": np.quantile(other, [0.05, 0.5, 0.95])
            .round(10)
            .tolist(),
            "shift_64_both_axes": float(z[64, 64]),
        }
    return report


def run(w016, case46527):
    result = {}
    for case, folder, path in [
        ("w016", ROOT.parent / "cross", w016),
        ("46527", ROOT, case46527),
    ]:
        labels = load(
            path,
            read(folder / "mask-hashes.json")
            if case == "w016"
            else read(folder / "counts.json")["array_sha256"],
        )
        scores = load(folder / "scores.npz", read(folder / "scores.json"))
        y = labels["truth"]
        if not np.array_equal(labels["origin_rc"], scores["origin_rc"]):
            raise ValueError("Label and detector positions differ")
        full = np.ones(len(y), bool)
        if case == "46527":
            data = load(
                folder / "validation.npz", read(folder / "validation.json")["arrays"]
            )
            if not np.array_equal(data["origin_rc"], scores["origin_rc"]):
                raise ValueError("Support and detector positions differ")
            full = data["support"].all((1, 2))
            result["unsupported_shifted_centers"] = int(
                ((y >= 0) & ~np.roll(data["support"], (64, 64), axis=(1, 2))).sum()
            )
        result[case] = summary(y, scores, full)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("w016", type=Path)
    p.add_argument("pherc0814", type=Path)
    args = p.parse_args()
    data = run(args.w016, args.pherc0814)
    lock_or_compare(ROOT / "shifts.json", data)
    print(json.dumps(data, indent=2, allow_nan=False))
