"""Window scoring on pinned depth stacks. No annotations or learned model."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from paired_coords import (
    METHODS,
    VIEWS,
    check,
    corners,
    footprints,
    interpolate,
    predict,
    prediction_digest,
)

DATA = Path(__file__).resolve().parent / "results" / "paired"
PLAN_SHA = "0ec8c7af539d8fd019fe22f103e66fbfabaaa1efd4f23b1cc95de38b044053b1"


def plan():
    raw = (DATA / "plan.json").read_bytes().replace(b"\r\n", b"\n")
    check(sha256(raw).hexdigest() == PLAN_SHA, "Unexpected plan")
    return json.loads(raw)


def tile_key(layer, tile):
    y, x = tile
    check(
        min(y, x) >= 0
        and (y + 1) * 128 <= layer["shape"][1]
        and (x + 1) * 128 <= layer["shape"][2],
        "Incomplete tile",
    )
    part = layer["dimension_separator"].join(map(str, (0, y, x)))
    return layer["key"].removesuffix(".zarray") + part


def required(record, window):
    for role, tiles in (
        ("replacement", [window["tile"]]),
        ("target", window["chunks"]),
    ):
        layer = record["layers"][role]
        yield layer["key"]
        for tile in tiles:
            yield tile_key(layer, tile)


def decode(raw, layer):
    depth = layer["shape"][0]
    check(
        layer["chunks"] == [depth, 128, 128]
        and layer["dtype"] == "|u1"
        and layer["filters"] is None
        and layer["zarr_format"] == 2,
        "Unsupported layer",
    )
    expected = depth * 128 * 128
    codec = layer["compressor"]
    if codec is not None:
        from numcodecs import blosc

        check(codec == {"id": "blosc", "clevel": 3}, "Unsupported compression")
        check(
            len(raw) >= 16
            and int.from_bytes(raw[4:8], "little") == expected
            and int.from_bytes(raw[12:16], "little") == len(raw),
            "Blosc size mismatch",
        )
        raw = blosc.decompress(raw)
    check(len(raw) == expected, "Wrong stack size")
    return np.frombuffer(raw, dtype=np.uint8).reshape(depth, 128, 128).mean(axis=0)


def tile_reader(record, read):
    """Verify both revision descriptors and load just the requested chunks."""
    for layer in record["layers"].values():
        b = read(layer["key"])
        check(sha256(b).hexdigest() == layer["sha256"], "Changed array header")
        meta = json.loads(b)
        check(
            meta["order"] == "C"
            and all(
                meta[k] == layer[k]
                for k in (
                    "shape",
                    "chunks",
                    "dtype",
                    "filters",
                    "compressor",
                    "dimension_separator",
                )
            ),
            "Layout mismatch",
        )

    def tile(role, rc):
        layer = record["layers"][role]
        return decode(read(tile_key(layer, rc)), layer)

    return tile


def crops(record, window, tile):
    grids = predict(record["model"], window)
    check(
        footprints(grids) == window["chunks"]
        and prediction_digest(grids) == window["prediction"],
        "Address mismatch",
    )
    old = {tuple(q): tile("target", q) for q in window["chunks"]}
    ref = tile("replacement", window["tile"])[32:96, 32:96]
    keep = ref > 0
    result = {"replacement": ref}
    for name, points in grids.items():
        y, x, _ = corners(points)
        low = np.array([y.min(), x.min()]) // 128
        high = np.array([y.max() + 1, x.max() + 1]) // 128
        size = high + 1 - low
        check(np.all(size >= 1) and np.all(size <= 8), "Excessive footprint span")
        slab = np.full(size * 128, np.nan)
        for (r, c), image in old.items():
            rr, cc = np.array([r, c]) - low
            if 0 <= rr < size[0] and 0 <= cc < size[1]:
                slab[rr * 128 : (rr + 1) * 128, cc * 128 : (cc + 1) * 128] = image
        q = points - 128 * low
        a, b, _ = corners(q)
        value = interpolate(slab, q)
        check(np.isfinite(value).all(), "Missing source sample")
        for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):
            keep &= slab[a + i, b + j] > 0
        result[name] = value
    return np.stack([result[k] for k in VIEWS]), keep


def detail(stack, keep):
    weight = gaussian_filter(keep.astype(float), sigma=3, mode="reflect")
    base = gaussian_filter(stack * keep, sigma=(0, 3, 3), mode="reflect")
    return (
        stack - np.divide(base, weight, where=weight > 0, out=np.zeros_like(base))
    ) * keep


def grade(stack, keep):
    check(
        stack.shape == (6, 64, 64)
        and keep.shape == (64, 64)
        and keep.dtype == np.bool_,
        "Wrong window layout",
    )
    check(np.isfinite(stack).all(), "Invalid intensities")
    n = int(keep.sum())
    if n < 3072:
        return {"pixels": n, "failure": "fewer than 3072 shared pixels"}
    values = {"pixels": n}
    for label, image in (("detail", detail(stack, keep)), ("mean", stack)):
        x = image[:, keep]
        x = x - x.mean(axis=1, keepdims=True)
        length = np.sqrt(np.sum(x**2, axis=1))
        if (length == 0).any():
            return {"pixels": n, "failure": "constant view"}
        y = x / length[:, None]
        values[label] = {
            name: float(np.sum(y[0] * v))
            for name, v in zip(METHODS, y[1:], strict=True)
        }
    return values


def evaluate(record, window, read):
    tile = tile_reader(record, read)
    stack, keep = crops(record, window, tile)
    return grade(stack, keep), stack, keep


def aggregate(rows, view):
    ok = [q[view] for q in rows if "failure" not in q]
    out = {"planned": len(rows), "scored": len(ok)}
    if not ok:
        return out
    for method in METHODS:
        x = np.array([q[method] for q in ok])
        d = {"median": float(np.median(x))}
        if method != "villa":
            gain = np.array([q["villa"] for q in ok]) - x
            d.update(
                wins=int((gain > 0).sum()),
                ties=int((gain == 0).sum()),
                losses=int((gain < 0).sum()),
                median_gain=float(np.median(gain)),
            )
        out[method] = d
    return out


def summarize(rows):
    def table(rs):
        return {k: aggregate(rs, k) for k in ("detail", "mean")}

    result = {"all": table(rows)}
    for attr in ("sample", "group", "segment"):
        result[attr] = {
            key: table([r for r in rows if r[attr] == key])
            for key in sorted({r[attr] for r in rows})
        }
    return result


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return round(x, 8) if isinstance(x, float) else x


def address(s, w):
    return {
        "sample": s["sample"],
        "group": s["group"],
        "segment": s["segment"],
        "stratum": w["stratum"],
        "tile": w["tile"],
    }


def windows(group=None):
    for s in plan()["segments"]:
        if group and group != s["group"]:
            continue
        for w in s["windows"]:
            yield s, w
