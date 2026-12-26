"""PHerc0500P2. Common fine UV coordinates, physical depth and native CT interpolation."""

from __future__ import annotations

import json
from hashlib import sha256
from itertools import product
from pathlib import Path
from unittest.mock import patch

import ct
import numpy as np
from eight_data import digest
from nine_render import chunks
from p2_grid import CANVAS, IDS, PITCH, SAMPLE, SHAPES, require
from ray_guard import bounds, certified
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parent / "results" / "p2"
ORDER = ("fine", "mid", "coarse", "point")
UM = (np.arange(21) - 10) * 8.86
PINS = "6a3a23d22e403c584ffdd0ed820a4d2a661f5d9776c6fa7865d1a63b63e0c169"


def metadata():
    raw = (ROOT / "volumes.json").read_bytes()
    require(sha256(raw).hexdigest() == PINS, "Different volume manifest")
    return json.loads(raw)


def scan(name):
    row = metadata()[name]
    require(
        sha256(ct.fetch(row["path"] + "0/zarr.json")).hexdigest() == row["sha256"],
        "Changed native CT header",
    )
    with patch.object(ct, "catalog", return_value={SAMPLE: {IDS[name]: row}}):
        vol = ct.Volume(SAMPLE, IDS[name])
    require(vol.shape == SHAPES[name], "Unexpected CT extent")
    return vol


def pool(a):
    require(
        a.dtype == np.uint8 and a.shape == (118, 128, 128),
        "Expected a full 118-plane uint8 crop",
    )
    return np.rint(a[17:101].reshape(21, 4, 128, 128).mean(1)).astype(np.uint8)


def layer(origin):
    r, c = origin
    require(
        0 <= r <= CANVAS[0] - 128
        and 0 <= c <= CANVAS[1] - 128
        and r % 128 == c % 128 == 0,
        "Expected a complete aligned field",
    )
    pins = metadata()["layers"]
    for k, v in pins.items():
        require(sha256(ct.fetch(k)).hexdigest() == v, "Changed layer metadata")
    prefix = next(k for k in pins if k.endswith("2/.zarray"))[: -len("2/.zarray")]
    key = prefix + f"2/0/{r // 128}/{c // 128}"
    raw = ct.fetch(key)
    require(len(raw) == 118 * 128**2, "Changed fine tile")
    return pool(np.frombuffer(raw, np.uint8).reshape(118, 128, 128)), {
        key: sha256(raw).hexdigest()
    }


def coordinates(g, rows, cols):
    """Bilinear controls. No edge extrapolation or interpolation through holes."""
    y, x = np.meshgrid(rows, cols, indexing="ij")
    sy, sx = np.floor(y).astype(int), np.floor(x).astype(int)
    ok = (sy >= 0) & (sx >= 0) & (sy + 1 < g.shape[0]) & (sx + 1 < g.shape[1])
    sy = sy.clip(0, g.shape[0] - 2)
    sx = sx.clip(0, g.shape[1] - 2)
    p = np.zeros((*y.shape, 3), np.float64)
    for a, b in product((0, 1), repeat=2):
        v = g[sy + a, sx + b]
        ok &= (v >= 0).all(-1)
        w = (1 - abs(y - sy - a)) * (1 - abs(x - sx - b))
        p += w[..., None] * v
    require(np.isfinite(p).all(), "Nonfinite control")
    p[~ok] = 0
    return p, ok


def frame(g, origin, name, side=128):
    require(name in PITCH and len(origin) == 2 and 0 < side <= 128, "Bad scan or size")
    xy, ok = coordinates(g, *[(o + np.arange(-2, side + 2) + 0.5) / 5 for o in origin])
    n = np.cross(xy[2:, 1:-1] - xy[:-2, 1:-1], xy[1:-1, 2:] - xy[1:-1, :-2])
    length = np.linalg.norm(n, axis=-1)
    support = (
        ok[1:-1, 1:-1]
        & ok[2:, 1:-1]
        & ok[:-2, 1:-1]
        & ok[1:-1, 2:]
        & ok[1:-1, :-2]
        & (length > 1e-6)
    )
    p = xy[1:-1, 1:-1].copy()
    # Placeholders never qualify for a retained ray or incident quad.
    n[~support] = (0.0, 0.0, 1.0)
    n = n / np.linalg.norm(n, axis=-1)[..., None]
    d = (88.6 + (2.215 if name == "mid" else 0)) / PITCH[name]
    for sign in (-1, 1):
        q = p + sign * d * n
        support &= (q >= 0).all(-1) & (q < np.array(SHAPES[name][::-1]) - 1).all(-1)
    mask = certified(*bounds(p, n, -d, d))
    for dy, dx in product((0, 1), repeat=2):
        mask &= support[dy : dy + side + 1, dx : dx + side + 1]
    good = np.logical_and.reduce(
        [mask[y : y + side, x : x + side] for y, x in product((0, 1), repeat=2)]
    )
    return p, n, good


def rays(a, dy=0, dx=0):
    """Quarter steps use the four rays of the enclosing surface cell."""
    s = len(a) - 2
    i = 1 if dy >= 0 else 0
    j = 1 if dx >= 0 else 0
    fy = dy + 1 - i
    fx = dx + 1 - j
    return sum(
        w * a[i + y : i + y + s, j + x : j + x + s]
        for y, wy in enumerate((1 - fy, fy))
        for x, wx in enumerate((1 - fx, fx))
        if (w := wy * wx)
    )


def footprint(geom, name):
    """Union of 16 × 16 pixel boxes. Endpoints bound every trilinear stencil."""
    p, n, ok = geom
    s = len(ok)
    cover = set()
    if not ok.any():
        return []
    d = (88.6 + (2.215 if name == "mid" else 0)) / PITCH[name]
    ends = np.stack([p - d * n, p + d * n])
    for r, c in product(range(0, s, 16), repeat=2):
        keep = ok[r : r + 16, c : c + 16]
        if not keep.any():
            continue
        a, b = keep.shape
        hit = np.zeros((a + 2, b + 2), bool)
        ks = (0, 1, 2) if name == "mid" else (1,)
        for y, x in product(ks, repeat=2):
            hit[y : y + a, x : x + b] |= keep
        t = ends[:, r : r + a + 2, c : c + b + 2][:, hit].reshape(-1, 3)[:, ::-1]
        lo = np.floor(t.min(axis=0)).astype(int) // 64
        hi = (np.floor(t.max(axis=0)).astype(int) + 1) // 64
        cover.update(chunks([lo, hi]))
    return sorted(tuple(map(int, key)) for key in cover)


def block(vol, keys, pool):
    require(len(keys) > 0, "No support in field")
    low = np.min(keys, axis=0)
    high = np.max(keys, axis=0)
    dims = high - low + 1
    require(np.prod(dims) <= 1500, "Excessive cuboid")
    out = np.zeros(dims * 64, np.uint8)
    filled = np.zeros(dims, bool)
    pins = {}
    for k, v in zip(keys, pool.map(vol.chunk, keys), strict=True):
        loc = np.array(k) - low
        out[tuple(slice(i * 64, i * 64 + 64) for i in loc)] = v
        filled[tuple(loc)] = True
        pins[",".join(map(str, k))] = digest(v)
    return (out, low * 64, filled), pins


def sample(data, geom, name, average=False):
    raw, offset, filled = data
    require(
        np.array_equal(
            np.argwhere(filled) + offset // 64, np.array(footprint(geom, name))
        ),
        "Different CT footprint",
    )
    p, n, ok = geom
    require(not average or name == "mid", "Only the mid scan uses eight samples")
    acc = np.zeros((21, *ok.shape), np.float64)
    shifts = (-0.25, 0.25) if average else (0.0,)
    for y, x in product(shifts, repeat=2):
        a = rays(p, y, x)[ok]
        v = rays(n, y, x)[ok]
        for dz in shifts:
            for j, depth in enumerate((UM + dz * 8.86) / PITCH[name]):
                coords = (a + depth * v)[:, ::-1] - offset
                require(
                    (coords >= 0).all() and (coords < np.array(raw.shape) - 1).all(),
                    "Sample outside box",
                )
                acc[j, ok] += map_coordinates(
                    raw, coords.T, order=1, prefilter=False, output=np.float32
                )
    return np.rint(acc / (len(shifts) ** 3)).astype(np.uint8)


def render(g, origin, volumes, pool, expected=None):
    ref, layerpins = layer(origin)
    frames = {"fine": ref}
    valid = {"fine": np.any(ref[2:19] != 0, axis=0)}
    result = {"origin": list(origin), "fine": layerpins}
    for name in ("mid", "coarse"):
        geom = frame(g[name], origin, name)
        keys = footprint(geom, name)
        if expected is not None:
            require(
                expected[name]["keys"] == digest(np.asarray(keys, dtype="<i4"))
                and expected[name]["valid"] == digest(geom[2]),
                "Geometry changed",
            )
        if keys:
            cube, receipt = block(volumes[name], keys, pool)
            frames[name] = sample(cube, geom, name, average=name == "mid")
            if name == "mid":
                frames["point"] = sample(cube, geom, name)
        else:
            frames[name] = np.zeros_like(ref)
            if name == "mid":
                frames["point"] = np.zeros_like(ref)
            receipt = {}
        result[name] = receipt
        valid[name] = geom[2] & np.any(frames[name][2:19] != 0, axis=0)
        if name == "mid":
            valid["point"] = geom[2] & np.any(frames["point"][2:19] != 0, axis=0)
    ct_values = np.stack([frames[key] for key in ORDER])
    gates = np.stack([valid[key] for key in ORDER])
    result.update(ct=digest(ct_values), valid=digest(gates))
    return ct_values, gates, result
