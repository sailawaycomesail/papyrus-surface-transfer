"""Independent orientation check for a bilinear lattice of straight rays.

The geometry routines accept any finite directions, without renormalizing.
Positive orientation uses increasing row, then column, then signed depth.
"""

from __future__ import annotations

from itertools import product
from typing import NamedTuple

import numpy as np


class Check(NamedTuple):
    lower: np.ndarray
    surface: np.ndarray
    minimum: np.ndarray
    sampled: np.ndarray


def _inputs(p, n, depths):
    def real(x):
        if np.ma.isMaskedArray(x):
            raise ValueError("A complete unmasked lattice is required")
        x = np.asarray(x)
        if x.dtype.kind not in "iuf" or not np.isfinite(x).all():
            raise ValueError("Expected finite real geometry and depths")
        return np.asarray(x, dtype=np.float64)

    p, n, d = map(real, (p, n, depths))
    if p.ndim != 3 or p.shape[-1] != 3 or min(p.shape[:2]) < 2 or n.shape != p.shape:
        raise ValueError("Expected a complete H × W × 3 lattice and matching rays")
    if d.ndim != 1 or not d.size:
        raise ValueError("Provide one or more depths as a vector")
    return p, n, np.unique(d)


def _minors(row, col):
    """Three 2 × 2 minors of the two rows of a determinant."""
    a, b, c = np.moveaxis(row, -1, 0)
    d, e, f = np.moveaxis(col, -1, 0)
    return np.stack([b * f - c * e, c * d - a * f, a * e - b * d], axis=-1)


def _project(v, direction):
    return np.einsum("...i,...i->...", v, direction)


def _curve(left, center, right):
    """Quadratic minimum from its two endpoint values and midpoint value.

    In the degree-two Bernstein basis, the middle coefficient is b. An
    interior minimum requires opposite derivative signs, negative then positive.
    """
    b = 2 * center - (left + right) / 2
    down, up = left - b, right - b
    interior = (down > 0) & (up > 0)
    u = np.divide(down, down + up, out=np.zeros_like(b), where=interior)
    value = np.where(u <= 0.5, left - u * down, right - (1 - u) * up)
    return np.where(interior, value, np.minimum(left, right)), interior, u


@np.errstate(over="raise", invalid="raise", divide="raise")
def _audit(p, n, depths, *, all_pairs, sampled):
    p, n, d = _inputs(p, n, depths)
    shape = (len(p) - 1, p.shape[1] - 1)
    lower, surface, actual = [np.full(shape, np.inf) for _ in range(3)]
    seen = np.zeros(shape, dtype=bool)
    # At each corner take two independently differenced edges in the positive
    # coordinate directions. Shift edge vectors before computing any minors.
    pr, pc = np.diff(p, axis=0), np.diff(p, axis=1)
    nr, nc = np.diff(n, axis=0), np.diff(n, axis=1)
    rays = {
        (r, c): n[r : r + shape[0], c : c + shape[1]]
        for r, c in product(range(2), repeat=2)
    }
    for r, c in rays:
        a, da = pr[:, c : c + shape[1]], nr[:, c : c + shape[1]]
        b, db = pc[r : r + shape[0]], nc[r : r + shape[0]]
        edges = [
            _minors(a + t * da, b + t * db) for t in (d[0], (d[0] + d[-1]) / 2, d[-1])
        ]
        if all_pairs:
            base = _minors(a, b)
        for key, ray in rays.items():
            same = key == (r, c)
            if not same and not all_pairs:
                continue
            left, center, right = (_project(v, ray) for v in edges)
            val, interior, u = _curve(left, center, right)
            if all_pairs:
                np.minimum(lower, val, out=lower)
                np.minimum(surface, _project(base, ray), out=surface)
            if not same:
                continue
            np.minimum(actual, val, out=actual)
            if not sampled:
                continue
            seen |= (left <= 0) | (right <= 0)
            # An upward quadratic is monotone on each side of its minimum.
            # Test both bracketing recorded depths directly, including exact
            # zeros. Endpoints above already cover every other quadratic.
            mask = interior & ~seen
            if mask.any():
                z = d[0] + (d[-1] - d[0]) * u[mask]
                j = np.clip(np.searchsorted(d, z), 1, len(d) - 1)
                ai, bi, dai, dbi, vi = (v[mask] for v in (a, b, da, db, ray))
                hit = np.zeros(z.shape, dtype=bool)
                for k in (j - 1, j):
                    t = d[k, None]
                    hit |= _project(_minors(ai + t * dai, bi + t * dbi), vi) <= 0
                seen[mask] = hit
    if not np.isfinite(actual).all() or (
        all_pairs and not (np.isfinite(lower).all() and np.isfinite(surface).all())
    ):
        raise ValueError("Determinants exceeded float64 range")
    return Check(lower, surface, actual, seen)


def corners(p, n, depths):
    """Return per-quad true corner minima and a distinct sampled-quad count.

    Minimize over the whole closed depth interval, but count a quad only if
    at least one of its own four corner determinants is nonpositive at one
    of the supplied depths.
    """
    q = _audit(p, n, depths, all_pairs=False, sampled=True)
    return q.minimum, int(q.sampled.sum())


def bounds(p, n, depths):
    """Return all-16 scalar minima over the interval and at depth zero."""
    q = _audit(p, n, depths, all_pairs=True, sampled=False)
    return q.lower, q.surface


def audit(p, n, depths):
    """Return both geometric checks and a boolean sampled-quad map in one pass."""
    return _audit(p, n, depths, all_pairs=True, sampled=True)
