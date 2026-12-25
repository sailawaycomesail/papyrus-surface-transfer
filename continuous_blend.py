"""Schedule windows in parent coordinates and combine probabilities on a subregion."""

from itertools import product

import numpy as np

SIDE = 128


def pair(a, minimum=0):
    v = np.asarray(a)
    if v.shape != (2,) or v.dtype.kind not in "iu" or np.any(v < minimum):
        raise ValueError("Expected two integer coordinates within bounds")
    return tuple(map(int, v))


def windows(canvas, origin, shape, stride=64, phase=0):
    """Keep whole parent patches intersecting the half-open requested rectangle.

    The optional 32-pixel phase is solely for an interior sensitivity test.
    """
    canvas, origin, shape = pair(canvas, SIDE), pair(origin), pair(shape, 1)
    if stride not in (64, 128) or phase not in (0, 32):
        raise ValueError("Invalid stride or phase")
    coords = []
    for n, start, count in zip(canvas, origin, shape, strict=True):
        if start + count > n or start < phase:
            raise ValueError("Requested area extends past the canvas or phase")
        last = n - SIDE
        pos = list(range(phase, last + 1, stride))
        if not pos or pos[-1] != last:
            pos.append(last)
        coords.append([x for x in pos if x < start + count and x + SIDE > start])
    return list(product(*coords))


def rectangle(origins):
    p = np.asarray(origins)
    if p.ndim != 2 or p.shape[1] != 2 or not len(p) or p.dtype.kind not in "iu":
        raise ValueError("Missing window coordinates")
    lo = p.min(0)
    return tuple(map(int, lo)), tuple(map(int, p.max(0) + SIDE - lo))


def region(view, origin, shape):
    """Slices relative to an enclosing rectangle with top left point view."""
    r, c = (i - v for i, v in zip(origin, view, strict=True))
    h, w = shape
    if min(r, c) < 0:
        raise ValueError("Rectangle begins outside context")
    return np.s_[r : r + h, c : c + w]


def encode(score):
    """Villa-compatible uint8 display values. Always retain the support mask."""
    if np.isinf(score).any():
        raise ValueError("Infinite scores")
    return (np.nan_to_num(score, nan=0.0).clip(0, 1) * np.float32(255)).astype(np.uint8)


def merge(origin, mask, origins, probabilities, taper, *, isolated_phase=None):
    """Float32 weighted accumulation, plus cross-window disagreement at each pixel."""
    top = pair(origin)
    if mask.ndim != 2 or mask.dtype != np.bool_ or not mask.size:
        raise ValueError("Expected an output-sized 2D boolean mask")
    p = np.asarray(probabilities)
    xy = [pair(q) for q in origins]
    if (
        xy != sorted(set(xy))
        or p.shape != (len(xy), SIDE, SIDE)
        or p.dtype != np.float32
        or taper.shape != (SIDE, SIDE)
        or taper.dtype != np.float32
        or not np.isfinite(taper).all()
        or taper.min() <= 0
    ):
        raise ValueError(
            "Expected ordered, distinct origins, raw probability maps and positive taper"
        )
    shape = mask.shape
    numerator = np.zeros(shape, "f4")
    weight = np.zeros_like(numerator)
    count = np.zeros(shape, "u1")
    center = np.zeros(shape, "f8")
    moment = np.zeros_like(center)
    total = np.zeros_like(center)
    for (r, c), tile in zip(xy, p, strict=True):
        a, b = max(r, top[0]), max(c, top[1])
        h = min(r + SIDE, top[0] + shape[0]) - a
        w = min(c + SIDE, top[1] + shape[1]) - b
        if min(h, w) <= 0:
            raise ValueError("Window outside request")
        if np.isnan(tile).all():
            continue
        if not np.isfinite(tile).all() or tile.min() < 0 or tile.max() > 1:
            raise ValueError("Invalid probability tile")
        src = region((r, c), (a, b), (h, w))
        dst = region(top, (a, b), (h, w))
        weights = taper[src] * mask[dst]
        if isolated_phase is not None:
            # An off-stride last tile supplies only its previously uncovered suffix.
            # The comparison thus retains one prediction per pixel, also at edges.
            for axis, start in enumerate((r, c)):
                offset = (start - isolated_phase) % SIDE
                if offset:
                    cut = SIDE - offset - src[axis].start
                    if cut > 0:
                        weights.swapaxes(0, axis)[:cut] = 0
        values = tile[src]
        numerator[dst] += values * weights
        weight[dst] += weights
        count[dst] += weights > 0
        # Weighted online variance in float64. It never enters the score.
        total[dst] += weights
        delta = values - center[dst]
        ratio = np.divide(
            weights, total[dst], out=np.zeros_like(delta), where=total[dst] > 0
        )
        center[dst] += ratio * delta
        moment[dst] += weights * delta * (values - center[dst])
    ok = weight > 1e-6
    score = np.full(shape, np.nan, "f4")
    np.divide(numerator, weight, out=score, where=ok)
    np.clip(score, 0, 1, out=score)
    spread = np.full(shape, np.nan, "f4")
    spread[ok] = np.sqrt(np.maximum(0, moment[ok] / total[ok]))
    return {
        "numerator": numerator,
        "weight": weight,
        "uint8": encode(score),
        "score": score,
        "spread": spread,
        "count": count,
    }
