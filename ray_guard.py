"""Check continuous orientation of bilinearly interpolated rays and limit local edits.

Coordinates, depths and movement limits must use the same isotropic units.
Use fully supported rectangles only. A false quad flag means do not use that
quad. Local orientation does not establish global injectivity or CT support.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

EPS = 1e-6
MARGIN = 0.1
MAX_MOVE = 1.0
HALO = 9  # Input position/normal vertices outside each requested vertex edge
SIGMA = 2.0
RADIUS = 6
UNIT_TOL = 1e-8


def _real(x):
    a = np.asarray(x)
    if np.ma.isMaskedArray(x) or a.dtype.kind not in "iuf":
        raise ValueError("Use unmasked real numeric inputs")
    a = np.asarray(a, dtype=np.float64, order="C")
    if not np.isfinite(a).all():
        raise ValueError("All values must be finite")
    return a


def _scalar(x):
    a = _real(x)
    if a.ndim:
        raise ValueError("Expected a finite scalar")
    return float(a)


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _norm(x):
    return np.sqrt(_dot(x, x))


def _inputs(p, n):
    p, n = _real(p), _real(n)
    if p.shape != n.shape or p.ndim != 3 or p.shape[2] != 3 or min(p.shape[:2]) < 2:
        raise ValueError("Expected matching H × W × 3 arrays with H,W >= 2")
    if np.any(np.abs(n) > 1 + UNIT_TOL) or np.any(np.abs(_norm(n) - 1) > UNIT_TOL):
        raise ValueError("Expected unit normals within 1e-8")
    return p, n


def _corners(x):
    return x[:-1, :-1], x[:-1, 1:], x[1:, :-1], x[1:, 1:]


def _minimum(a, b, c, lo, hi):
    # Normalize depth to [-1, 1] or a subinterval before calling. Ignore
    # stationary points outside [-1, 1] without dividing by a tiny curvature.
    edge = np.minimum((a * lo + b) * lo + c, (a * hi + b) * hi + c)
    use = (a > 0) & (np.abs(b) <= 2 * a)
    t = np.divide(-b, 2 * a, out=np.zeros_like(a), where=use)
    t = np.clip(t, lo, hi)
    return np.minimum(edge, np.where(use, (a * t + b) * t + c, np.inf))


def _bounds(p, n, d_min, d_max):
    scale = max(1.0, abs(d_min), abs(d_max))
    lo, hi = d_min / scale, d_max / scale
    q, v = _corners(p), _corners(n)
    lower = np.full(q[0].shape[:2], np.inf)
    surface = lower.copy()
    # A conservative floating-point allowance uses *unsigned* edge scales,
    # including when large cross-product terms nearly cancel.
    pad = 256 * np.finfo(np.float64).eps
    tiny = np.finfo(np.float64).tiny
    for col in (0, 1):
        pr = q[2 + col] - q[col]
        nr = (v[2 + col] - v[col]) * scale
        for row in (0, 2):
            pc = q[row + 1] - q[row]
            nc = (v[row + 1] - v[row]) * scale
            a = np.cross(nr, nc)
            b = np.cross(pr, nc) + np.cross(nr, pc)
            c = np.cross(pr, pc)
            dr, dc = np.max(abs(pr), -1), np.max(abs(pc), -1)
            err0 = pad * dr * dc + tiny
            err = pad * (dr + np.max(abs(nr), -1)) * (dc + np.max(abs(nc), -1)) + tiny
            for u in v:
                h = _dot(c, u)
                np.minimum(surface, h - err0, out=surface)
                m = _minimum(_dot(a, u), _dot(b, u), h, lo, hi)
                np.minimum(lower, m - err, out=lower)
    if not np.isfinite(lower).all() or not np.isfinite(surface).all():
        raise ValueError("Nonfinite orientation bound")
    return lower, surface


def bounds(p, n, d_min, d_max):
    """Return per-quad lower bounds over [d_min,d_max] and at depth zero.

    For each fixed depth, pair all four corner area vectors with all four
    corner ray directions. Each dot product is quadratic in depth. The least
    of their interval minima bounds the signed Jacobian throughout the quad.
    Unit normals must be within 1e-8 of length one. See RAY_GUARD.md.
    """
    p, n = _inputs(p, n)
    lo, hi = _scalar(d_min), _scalar(d_max)
    if lo > hi:
        raise ValueError("Depth interval is reversed")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return _bounds(p, n, lo, hi)
    except FloatingPointError as exc:
        raise ValueError("Unsafe numerical scale for the orientation bound") from exc


def certified(lower, surface_lower, original_surface=None):
    """Require a positive surface and a strict absolute and relative margin."""
    a, b = _real(lower), _real(surface_lower)
    c = b if original_surface is None else _real(original_surface)
    if not (a.shape == b.shape == c.shape):
        raise ValueError("Bound arrays must have the same shape")
    return (np.minimum(b, c) > EPS) & (a > np.maximum(EPS, MARGIN * np.maximum(b, c)))


def _unit(x):
    return x / _norm(x)[..., None]


def _proposal(n, risk, reach, cap):
    # Each quad contributes all four of its vertices as taper centers.
    centers = np.zeros(n.shape[:2], bool)
    for quadrant in _corners(centers):
        quadrant |= risk
    dist = distance_transform_edt(~centers)
    mean = gaussian_filter(n, sigma=SIGMA, radius=RADIUS, axes=(0, 1), mode="nearest")
    active = (dist < HALO) & (_dot(mean, n) > UNIT_TOL)
    # Index a fixed table by squared distance, independent of the crop size.
    i = np.rint(dist[active] ** 2).astype(int)
    weights = np.cos(np.sqrt(np.arange(HALO**2)) * (np.pi / (2 * HALO))) ** 2
    w = weights[i, None]
    start = n[active]
    target = _unit((1 - w) * start + w * _unit(mean[active]))
    limited = reach * _norm(target - start) > cap
    if limited.any():
        # Keep the largest tested feasible fraction of the normalized chord.
        # Only the current vertex enters the search. Never accept an overshoot.
        a, b = start[limited], target[limited]
        best = a.copy()
        left, right = np.zeros((len(a), 1)), np.ones((len(a), 1))
        for _ in range(24):
            mid = (left + right) * 0.5
            trial = _unit(a + mid * (b - a))
            accept = reach * _norm(trial - a) <= cap
            best[accept] = trial[accept]
            left[accept] = mid[accept]
            right[~accept] = mid[~accept]
        target[limited] = best
    corrected = n.copy()
    corrected[active] = target
    return corrected, int(limited.sum())


def guard(p, n, depths, *, max_move=MAX_MOVE):
    """Return corrected unit normals, per-quad acceptance and scalar statistics.

    XYZ stays fixed. Only vertices within distance <9 of an initially risky
    quad's corners can change. Supply HALO input vertices for tiled results.
    The cap applies to 3D movement at the largest absolute requested depth.
    False flags remain unusable even when the proposed normals look smooth.
    """
    p, n = _inputs(p, n)
    d = _real(depths)
    cap = _scalar(max_move)
    if d.ndim != 1 or not d.size or cap < 0:
        raise ValueError("Expected a nonempty depth vector and a nonnegative cap")
    lo, hi = float(d.min()), float(d.max())
    reach = max(abs(lo), abs(hi))
    before, base = bounds(p, n, lo, hi)
    risk = ~certified(before, base)
    if risk.any() and cap and reach:
        corrected, capped = _proposal(n, risk, reach, cap)
        after, surface = bounds(p, corrected, lo, hi)
    else:
        corrected, capped = n.copy(), 0
        after, surface = before, base
    ok = certified(after, surface, base)
    movement = reach * _norm(corrected - n)
    peak = float(movement.max())
    if not np.isfinite(peak) or peak > cap:
        raise ValueError("Ray movement cap exceeded")
    stats = {
        "vertices": int(movement.size),
        "quads": int(ok.size),
        "risk_before": int(risk.sum()),
        "risk_after": int((~ok).sum()),
        "new_risk": int((~ok & ~risk).sum()),
        "changed": int(np.any(corrected != n, axis=-1).sum()),
        "capped": capped,
        "max_move": cap,
        "peak_move": peak,
        "rms_move": peak * float(np.sqrt(np.mean((movement / peak) ** 2)))
        if peak
        else 0.0,
        "min_before": float(before.min()),
        "min_after": float(after.min()),
        "min_surface_before": float(base.min()),
        "min_surface_after": float(surface.min()),
    }
    return corrected, ok, stats
