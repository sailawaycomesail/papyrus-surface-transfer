"""Check grid artifacts, sensitivity to window placement and retained variation."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from ink_metrics import binary_metrics


def filtered(score):
    """Control that explicitly smooths the non-overlapping map across boundaries."""
    valid = np.isfinite(score)

    def blur(a):
        return gaussian_filter(a.astype("f8"), sigma=3, mode="reflect", truncate=4)

    result = np.full(score.shape, np.nan, "f4")
    result[valid] = blur(np.where(valid, score, 0))[valid] / blur(valid)[valid]
    return result


def transitions(a, origin, period=128, phase=0):
    """Compare jumps at old tile edges to the two parallel lines 16 pixels away."""
    if not np.isfinite(a).all():
        raise ValueError("This comparison requires complete maps")
    edges = []
    for axis in (0, 1):
        im = np.swapaxes(np.asarray(a, dtype=float), 0, axis)
        for i in range(17, len(im) - 16):
            if (origin[axis] + i - phase) % period:
                continue
            jumps = [np.abs(im[j] - im[j - 1]).mean() for j in (i - 16, i, i + 16)]
            edges.append(
                {
                    "axis": axis,
                    "position": int(origin[axis] + i),
                    "profiles": int(im.shape[1]),
                    "jump": float(jumps[1]),
                    "nearby": float((jumps[0] + jumps[2]) / 2),
                }
            )
    if not edges:
        return None
    mean = {
        k: float(
            np.average(
                [row[k] for row in edges], weights=[row["profiles"] for row in edges]
            )
        )
        for k in ("jump", "nearby")
    }
    return {
        **mean,
        "ratio": mean["jump"] / mean["nearby"] if mean["nearby"] else None,
        "lines": edges,
    }


def contrast(a, origin):
    """Eight-pixel changes inside each 128-square, at least 16 pixels from its edges."""
    delta = []
    for axis in (0, 1):
        im = np.swapaxes(a.astype(float), 0, axis)
        r = (np.arange(len(im) - 8) + origin[axis]) % 128
        c = (np.arange(im.shape[1]) + origin[1 - axis]) % 128
        select = ((r >= 16) & (r < 104))[:, None] & ((c >= 16) & (c < 112))[None, :]
        delta.append(np.abs(im[8:] - im[:-8])[select])
    return float(np.concatenate(delta).mean())


def engineering(m, origin):
    report = {"ct": transitions(m["ct"], origin), "pixels": int(m["support"].size)}
    if not m["support"].all():
        raise ValueError("A selected region has incomplete predictions")
    for name in ("isolated", "uniform", "blended", "blur"):
        if name == "blur":
            x = filtered(m["isolated"])
            y = filtered(m["isolated_offset"])
        else:
            x = m[name]
            y = m[name + "_offset"]
        diff = np.abs(x.astype(float) - y)
        old = transitions(x, origin)
        new = transitions(x, origin, 128, 64)
        report[name] = {
            "at_128": old,
            "at_64_only": new,
            "contrast_8px": contrast(x, origin),
            "std": float(np.std(x, dtype=float)),
            "shift_mean_absolute": float(diff.mean()),
            "shift_p95_absolute": float(np.percentile(diff, 95)),
        }
    return report


def average_precision(y, x):
    pooled = binary_metrics(y, x)
    by_window = [binary_metrics(a, b) for a, b in zip(y, x, strict=True)]
    mixed = [p["auroc"] for p in by_window if p["auroc"] is not None]
    return {
        "pooled": pooled,
        "mixed_tiles": len(mixed),
        "mean_tile_auroc": float(np.mean(mixed)) if mixed else None,
    }


def annotated(truth, scores):
    """Previously examined material. Every supervised point must remain scored."""
    i, j = np.indices((128, 128))
    edge = np.minimum.reduce([i, j, 127 - i, 127 - j]) < 8
    use = {
        "all": truth,
        "border": np.where(edge, truth, -1),
        "interior": np.where(~edge, truth, -1),
    }
    result = {}
    for name, y in use.items():
        result[name] = {}
        for k, a in scores.items():
            entry = average_precision(y, a)
            if entry["pooled"]["n_missing"]:
                raise ValueError("Missing annotated scores")
            result[name][k] = entry
    return result
