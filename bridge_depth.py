"""Find a centered Villa render for an offset target lattice and choose its direction."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def decimal(value):
    # Physical quantities use decimal input. Do not approximate a
    # very large denominator by silently choosing a different depth convention.
    text = str(value)
    require(len(text) <= 64, "Use a short number in micrometers")
    try:
        x = float(text)
    except ValueError:
        raise ValueError("Use a finite decimal measurement") from None
    require(
        math.isfinite(x) and (x == 0 or 1e-9 <= abs(x) <= 1e9),
        "Invalid physical measurement",
    )
    from decimal import Decimal, InvalidOperation

    try:
        d = Decimal(text)
    except InvalidOperation:
        raise ValueError("Use decimal values in micrometers") from None
    require(
        d.is_finite() and abs(d.as_tuple().exponent) <= 40,
        "Use ordinary decimal values",
    )
    return Fraction(d)


def plan(first_um="-94.9185", pitch_um="9.612", count=21, voxel_um="9.366"):
    """Shortest regular centered stack containing every requested depth exactly."""
    require(type(count) is int and 2 <= count <= 4096, "Use 2 to 4096 layers")
    first, pitch, voxel = map(decimal, (first_um, pitch_um, voxel_um))
    require(pitch > 0 and voxel > 0, "Pitch and voxel size must be positive")
    step_index = (2 * first / pitch).denominator
    lo = int(2 * first * step_index / pitch)
    hi = lo + 2 * (count - 1) * step_index
    span = max(abs(lo), abs(hi))
    require(
        span + 1 <= 4096,
        "Exact centered render exceeds 4096 layers. Check the physical offsets.",
    )
    first_index = (span + lo) // 2
    forward = [first_index + i * step_index for i in range(count)]
    reverse = [span - i for i in forward]
    lattice = [first + j * pitch for j in range(count)]
    delta = pitch / step_index / voxel
    require(
        all(
            (2 * k - span) * delta * voxel == 2 * d
            for k, d in zip(forward, lattice, strict=True)
        ),
        "Depth identity failed",
    )
    native_step = float(np.float32(float(delta)))
    depths = (
        ((np.array(forward) - span / 2) * native_step)
        .astype(np.float32)
        .astype(np.float64)
    ) * float(voxel)
    err = float(np.max(abs(depths - np.array(lattice, float))))
    require(
        (np.diff(depths) > 0).all() and err < float(pitch) * 1e-3,
        "Insufficient native offset precision",
    )
    return {
        "num_slices": span + 1,
        "slice_step": float(delta),
        "forward": forward,
        "reverse": reverse,
        "target_um": list(map(float, lattice)),
        "voxel_um": float(voxel),
        "max_float_offset_error_um": err,
    }


def _cosine(a, b):
    x = a.ravel()
    y = b.ravel()
    norm = math.sqrt(float(np.sum(x * x)) * float(np.sum(y * y)))
    return float(np.sum(x * y) / norm) if norm else None


def _features(x, mask):
    a = np.where(mask[None], np.asarray(x, dtype=np.float64), 0.0)
    centered = a[:, mask]
    centered -= centered.mean(axis=0, keepdims=True)
    dy = (a[:, 4:, :] - a[:, :-4, :])[:, mask[4:] & mask[:-4]]
    dx = (a[:, :, 4:] - a[:, :, :-4])[:, mask[:, 4:] & mask[:, :-4]]
    return centered, np.concatenate((dy, dx), axis=1)


def choose(reference, forward, reverse, valid=None):
    """Positive scores alone do not suffice. Flat, ambiguous or weak matches abstain."""
    require(
        reference.ndim == 3
        and reference.shape == forward.shape == reverse.shape
        and min(reference.shape) >= 5,
        "Supply three aligned DHW arrays with each dimension at least five",
    )
    if valid is None:
        valid = np.ones(reference.shape[1:], bool)
    require(
        valid.dtype == bool and valid.shape == reference.shape[1:],
        "Expected a boolean spatial support mask",
    )
    require(
        all(
            a.dtype.kind in "iuf" and np.isfinite(a[:, valid]).all()
            for a in (reference, forward, reverse)
        ),
        "Invalid intensity on supported rays",
    )
    common, basis = _features(reference, valid)
    result = {
        "direction": None,
        "support": int(valid.sum()),
        "pairs": int(basis.shape[1]),
        "scores": {},
    }
    for name, x in (("forward", forward), ("reverse", reverse)):
        z, xy = _features(x, valid)
        result["scores"][name] = {
            "profile": _cosine(common, z),
            "spatial": _cosine(basis, xy),
        }
    a, b = result["scores"].values()
    if result["support"] < 64 or result["pairs"] < 64:
        result["reason"] = "insufficient support"
    elif None in (*a.values(), *b.values()):
        result["reason"] = "no contrast"
    else:
        name = "forward" if a["profile"] > b["profile"] else "reverse"
        best = result["scores"][name]
        if abs(a["profile"] - b["profile"]) < 0.20:
            result["reason"] = "ambiguous direction"
        elif best["profile"] < 0.50:
            result["reason"] = "weak depth match"
        elif best["spatial"] < 0.20:
            result["reason"] = "weak lateral match"
        else:
            result.update(direction=name, reason="accepted")
    return result


def select(source, reference, recipe, valid=None):
    n = recipe["num_slices"]
    require(
        source.ndim == 3
        and source.shape[0] == n
        and reference.shape == (len(recipe["forward"]), *source.shape[1:]),
        "Stack shape does not match depth plan",
    )
    candidates = {k: source[recipe[k]] for k in ("forward", "reverse")}
    result = choose(reference, **candidates, valid=valid)
    if result["direction"] is None:
        return None, result
    a = candidates[result["direction"]]
    if valid is not None:
        a[:, ~valid] = 0
    return a, result
