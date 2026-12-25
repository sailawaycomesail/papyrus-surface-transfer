"""PHerc0841 rendering on the historical 2.403 µm surface-volume lattice."""

from hashlib import sha256
from unittest.mock import patch

import numpy as np

import ct
from cross_render import pooled
from eight_grid import CANVAS, DONOR, DONOR_ZYX, ROOT, SAMPLE
from nine_render import (
    SIDE,
    access,
    box_limits,
    interpolate,
    load_box,
    pinned,
    require,
    sample,
)
from ray_fields import METHODS, frames

__all__ = [
    "DEPTH",
    "DEPTH_UM",
    "ORDER",
    "access",
    "box_limits",
    "geometry",
    "layer",
    "load_box",
    "render",
    "sample",
    "scan",
]
META = pinned(
    ROOT / "volumes.json",
    "e492254a8ed6ccbb154abb502abe774dfcd2dc060762dd699a449d208f08f1cc",
)
DEPTH_UM = (np.arange(21) * 4 + 13 + 1.5 - 54) * 2.403
DEPTH = DEPTH_UM / 9.366
ORDER = ("reference", "raw", *METHODS)


def layer(segment, origin):
    r, c = origin
    h, w = CANVAS[segment]
    require(
        r % SIDE == c % SIDE == 0 and 0 <= r <= h - SIDE and 0 <= c <= w - SIDE,
        "Incomplete layer tile",
    )
    src = META["layers"][segment]
    folder = src["path"]
    require(
        sha256(ct.fetch(folder + "2/.zarray")).hexdigest() == src["sha256"],
        "Layer metadata changed",
    )
    key = folder + f"2/0/{r // SIDE}/{c // SIDE}"
    b = ct.fetch(key)
    require(len(b) == 109 * SIDE**2, "Layer size changed")
    return pooled(b), {key: sha256(b).hexdigest()}


def scan():
    require(
        sha256(ct.fetch(META["path"] + "0/zarr.json")).hexdigest() == META["sha256"],
        "Volume metadata changed",
    )
    with patch.object(ct, "catalog", return_value={SAMPLE: {DONOR: META}}):
        vol = ct.Volume(SAMPLE, DONOR)
    require(vol.shape == DONOR_ZYX, "Unexpected volume shape")
    return vol


def geometry(g, origin):
    views = dict(frames(interpolate(g, origin), DEPTH))
    p, n, _, v = views["native"]
    views["raw"] = p, n, None, np.ones_like(v)
    for p, n, _, ok in views.values():
        require(ok.any(), "Empty geometry")
        for d in DEPTH[[0, -1]]:
            xyz = p + n * d
            require(
                (xyz >= 0).all() and (xyz < np.asarray(DONOR_ZYX[::-1]) - 1).all(),
                "Out of bounds",
            )
    return views


def render(g, row, vol, ref):
    views = geometry(g, row["origin"])
    box = box_limits(list(views.values()), DEPTH)
    require(box == row["box"], "Scan footprint changed")
    block, hashes = load_box(vol, box)
    ct_views = {"reference": ref}
    valid = {"reference": np.ones((SIDE, SIDE), bool)}
    for key, view in views.items():
        valid[key] = view[3]
        if key != "native":
            ct_views[key] = sample(block, view, DEPTH)
    ct_views["native"] = ct_views["raw"] * valid["native"]
    return (
        np.stack([ct_views[k] for k in ORDER]),
        np.stack([valid[k] for k in ORDER]),
        hashes,
    )
