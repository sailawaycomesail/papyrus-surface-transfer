"""Coordinates for paired layer windows. All positions are row, column."""

import hashlib
import numpy as np

METHODS = ("copy", "resize", "shift", "affine", "villa")
VIEWS = ("replacement", *METHODS)
LOCAL = np.moveaxis(np.indices((64, 64)), 0, -1) + 32
SIDE = 128


def check(ok, message):
    if not ok:
        raise ValueError(message)


def target_pixels(tile):
    return LOCAL + np.array(tile) * SIDE


def corners(points):
    lo = np.floor(points).astype(np.int64)
    return lo[..., 0], lo[..., 1], points - lo


def interpolate(array, points):
    r, c, frac = corners(points)
    check(
        (r >= 0).all()
        and (r + 1 < array.shape[0]).all()
        and (c >= 0).all()
        and (c + 1 < array.shape[1]).all(),
        "Missing interpolation neighbor",
    )
    a, b = np.moveaxis(frac, -1, 0)
    if array.ndim == 3:
        a, b = a[..., None], b[..., None]
    return (1 - a) * ((1 - b) * array[r, c] + b * array[r, c + 1]) + a * (
        (1 - b) * array[r + 1, c] + b * array[r + 1, c + 1]
    )


def predict(model, window):
    """Return five historical addresses for each replacement pixel."""
    t = target_pixels(window["tile"])
    dst = 4 * (t + 0.5)
    ratio = np.array(model["source_full"]) / model["target_full"]
    affine = np.array(model["affine"])
    uv = dst * (np.array(model["target_stored"]) / model["target_full"])
    old = interpolate(np.array(window["source_rc"]), uv - window["corner"])
    local = old * (np.array(model["source_full"]) / model["source_stored"])
    check(np.isfinite(local).all(), "Unsupported Villa control")
    return {
        "copy": t.astype(float),
        "resize": dst * ratio / 4 - 0.5,
        "shift": t + np.array(model["shift"]) / 4,
        "affine": (dst @ affine[:2] + affine[2]) / 4 - 0.5,
        "villa": local / 4 - 0.5,
    }


def footprints(grids):
    """Union of chunks needed to cover every interpolation corner."""
    # Generate exact addresses even when a window crosses a chunk boundary.
    rc = np.floor(np.stack([grids[k] for k in METHODS])).astype(np.int64)
    lo, hi = rc // SIDE, (rc + 1) // SIDE
    rows, cols = lo[..., 0], lo[..., 1]
    idx = set()
    for u in (rows, hi[..., 0]):
        for v in (cols, hi[..., 1]):
            idx.update(divmod(int(n), 1_000_000) for n in np.unique(u * 1_000_000 + v))
    return [list(q) for q in sorted(idx)]


def prediction_digest(grids):
    # Bind to one millionth of a level-2 pixel independently of NPZ compression.
    b = np.rint(np.stack([grids[k] for k in METHODS]) * 1e6).astype("<i8").tobytes()
    return hashlib.sha256(b).hexdigest()
