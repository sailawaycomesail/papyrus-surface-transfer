# SPDX-License-Identifier: MIT
"""Verify the released atlas locally. No CT cache or network connection is needed."""

from __future__ import annotations

import argparse
import base64
import json
from functools import lru_cache
from itertools import pairwise, product
from pathlib import Path

import numpy as np
from atlas_render import (
    DEPTHS,
    METHODS,
    RESULTS,
    SAMPLES,
    Q,
    filehash,
    geometry,
    manifest,
)
from atlas_sections import SIDE
from local_source import checked, digest
from PIL import Image

PROOF = "8f62608bba4c0410ed822dadb540af3cce8e4898dad574e26838eacf44750981"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def decode(data, dtype="u1"):
    return np.frombuffer(base64.b64decode(data, validate=True), dtype=dtype)


def barycentric(grid, r, c, x, y):
    """Evaluate the two triangle cases directly from three vertex weights."""
    a, b, d, e = [
        grid[r + i, c + j].astype(float) for i, j in ((0, 0), (0, 1), (1, 1), (1, 0))
    ]
    lower = x <= y
    corner = np.where(lower[:, None], e, b)
    along = np.where(lower[:, None], d, b)
    across = np.where(lower[:, None], e, d)
    n = np.cross(along - a, across - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    u, v = (x + 0.5) / Q, (y + 0.5) / Q
    w = np.stack([1 - np.maximum(u, v), abs(u - v), np.minimum(u, v)], axis=-1)
    mid = np.einsum("ijk,ij->ik", np.stack((a, corner, d), axis=1), w)
    return mid[:, None, :] + DEPTHS[None, :, None] * n[:, None, :]


def trilinear(reader, xyz):
    """Gather eight corner bytes independently of the renderer's padded windows."""
    p = xyz.reshape(-1, 3)[:, ::-1]
    floor = np.floor(p).astype(np.int32)
    f = p - floor
    offsets = np.array(list(product([0, 1], repeat=3)), dtype=np.int32)
    voxel = (floor[:, None, :] + offsets).reshape(-1, 3)
    cubes = voxel // 64
    dims = tuple((np.asarray(reader.shape) + 63) // 64)
    flat = np.ravel_multi_index(cubes.T, dims)
    order = np.argsort(flat, kind="stable")
    cuts = np.r_[0, np.flatnonzero(np.diff(flat[order])) + 1, len(order)]
    values = np.empty(len(voxel), np.uint8)
    for start, end in pairwise(cuts):
        sel = order[start:end]
        key = tuple(map(int, cubes[sel[0]]))
        values[sel] = reader.chunk(key)[tuple((voxel[sel] % 64).T)]
    out = np.zeros(len(p), float)
    for j, offset in enumerate(offsets):
        out += np.where(offset, f, 1 - f).prod(1) * values[j::8]
    return out.reshape(xyz.shape[:-1])


def probes(grids, mask, folder, readers):
    """Two probes per complete cell, method and depth, including the shared edge."""
    r, c = np.where(mask)
    ids = np.arange(len(r))
    x = (ids * 7) % Q
    y = (x + 3 + ids % 11) % Q
    result = {}
    for method in METHODS:
        ref = np.load(folder / (method + ".npy"), mmap_mode="r", allow_pickle=False)
        observed = np.stack([ref[ids, :, y, x], ref[ids, :, x, x]])
        xyz = np.stack([barycentric(grids[method], r, c, x, yy) for yy in (y, x)])
        actual = trilinear(readers["old" if method == "source" else "new"], xyz)
        delta = np.abs(observed - actual)
        require(np.max(delta) < 1.6e-5, "Unexpected trilinear interpolation error")
        result[method] = {
            "n": delta.size,
            "max_abs": float(delta.max()),
            "over_1e_5": int((delta > 1e-5).sum()),
        }
    return result


def endpoint(grid, uvxy, origin, plane):
    """Back-project the saved endpoint via its horizontal, vertical or diagonal edge."""
    u, v, x, y = uvxy
    col = u + origin[1]
    row = v + origin[0]
    r, c = int(np.floor(row)), int(np.floor(col))
    if abs(row - round(row)) < 1e-7:
        a = grid[round(row), c]
        b = grid[round(row), int(np.ceil(col))]
        t = col - c
    elif abs(col - round(col)) < 1e-7:
        a = grid[r, round(col)]
        b = grid[int(np.ceil(row)), round(col)]
        t = row - r
    else:
        require(abs((row - r) - (col - c)) < 1e-6, "Endpoint off the diagonal")
        a = grid[r, c]
        b = grid[r + 1, c + 1]
        t = row - r
    require((a >= 0).all() and (b >= 0).all(), "Endpoint on an invalid control")
    x0, y0 = plane["origin"]
    return float(np.max(np.abs(a + t * (b - a) - [x0 + x, y0 + y, plane["z"]])))


def inspect_sections(record, grids, mask, readers=None):
    """Check saved endpoints and frames. With readers, reconstruct each pixel from chunks."""
    origin = record["stats"]["origin_rc"]
    xyz = {m: g.astype(float) for m, g in grids.items()}
    segments, pixels, worst = 0, 0, 0.0

    @lru_cache(maxsize=32)
    def chunk(side, z, y, x):
        return readers[side].chunk((z, y, x))

    for row in record["stations"]:
        r, c = row["rc"]
        require(mask[r, c], "Station outside measured cells")
        source = 0.5 * (xyz["source"][r, c] + xyz["source"][r + 1, c + 1])
        x, y = np.rint(source[:2]).astype(int) - SIDE // 2
        for side, m in (("old", "source"), ("new", "profile")):
            p = row[side]
            z = round((xyz[m][r, c, 2] + xyz[m][r + 1, c + 1, 2]) * 0.5)
            require(
                p["z"] == z and p["origin"] == [x, y], "Incorrect XY origin or depth"
            )
            data = decode(p["pixels"]).reshape(SIDE, SIDE)
            bits = np.unpackbits(decode(p["valid"]))
            require(len(bits) == data.size and bits.all(), "Unexpected section gaps")
            if readers is not None:
                rr, cc = np.indices((SIDE, SIDE))
                rr += y
                cc += x
                expected = np.empty_like(data)
                for i, j in product(np.unique(rr // 64), np.unique(cc // 64)):
                    use = (rr // 64 == i) & (cc // 64 == j)
                    expected[use] = chunk(side, z // 64, int(i), int(j))[
                        z % 64, rr[use] % 64, cc[use] % 64
                    ]
                require(np.array_equal(expected, data), "Wrong native section pixels")
            pixels += data.size
        require(set(row["lines"]) == set(METHODS), "Incomplete trace set")
        for method, lines in row["lines"].items():
            plane = row["old" if method == "source" else "new"]
            for first, last in lines:
                segments += 1
                worst = max(
                    worst,
                    endpoint(xyz[method], first, origin, plane),
                    endpoint(xyz[method], last, origin, plane),
                )
    require(worst < 0.01, "Trace endpoints do not agree with the original mesh")
    return {
        "stations": len(record["stations"]),
        "xy_pixels": pixels,
        "segments": segments,
        "max_endpoint_voxel_error": worst,
    }


def inspect_cells(s, record, grids, mask, arrays):
    """Check all eligibility masks, cell addresses, rankings and displayed values."""
    rc = np.argwhere(mask)
    meta = record["stats"]
    require(
        meta["n_cells"] == len(rc) and meta["origin_rc"] == rc.min(0).tolist(),
        "Wrong cell count or origin",
    )
    require(meta["shape_rc"] == (np.ptp(rc, axis=0) + 1).tolist(), "Wrong extent")
    require(np.array_equal(arrays[s + "_rc"], rc), "Incorrect absolute cell addresses")
    require(
        np.array_equal(
            decode(record["rc"], "<u2").reshape(-1, 2) + meta["origin_rc"], rc
        ),
        "Incorrect cropped addresses",
    )
    for key, g in grids.items():
        actual = decode(record["centers"][key], "<f4").reshape(-1, 3)
        expect = (g[tuple(rc.T)].astype(float) + g[tuple((rc + 1).T)]) * 0.5
        require(
            np.array_equal(actual, expect.astype("<f4")), "Wrong center coordinates"
        )
    corr = arrays[s + "_r"]
    counts = arrays[s + "_zero_count"]
    require(
        corr.shape == counts.shape == (5, 5, len(rc)) and int(counts.max()) <= Q**2,
        "Wrong cell statistics shape",
    )
    require(
        np.array_equal(
            decode(record["corr"], "<f4"),
            np.nan_to_num(corr, nan=-2).astype("<f4").ravel(),
        ),
        "Incorrect browser correlations",
    )
    require(
        np.array_equal(decode(record["zero_count"], "<u2"), counts.ravel()),
        "Incorrect zero counts",
    )
    result = np.nan_to_num(np.sign(corr[:, 4] - corr[:, 3]), nan=-2)
    require(
        np.array_equal(decode(record["outcome"], "i1"), result.ravel()),
        "Incorrect comparison signs",
    )
    for h, score in enumerate(meta["scores"]):
        require(score["depth"] == DEPTHS[h], "Incorrect depth order")
        for j, name in enumerate(METHODS):
            require(score["zeros"][name] == counts[h, j].sum(), "Incorrect zero totals")
        visible = np.isfinite(corr[h]).all(axis=0)
        for key, ok in [
            ("variable", visible),
            ("strict_nonzero", visible & ~counts[h].any(axis=0)),
        ]:
            require(np.array_equal(ok, arrays[s + "_" + key][h]), "Wrong support")
            summary = score["comparison"][key]
            require(
                summary["n"] == ok.sum() and summary["failed"] == (~ok).sum(),
                "Wrong failure count",
            )
            for j, m in enumerate(METHODS):
                require(
                    np.median(corr[h, j, ok]) == summary["medians"][m],
                    "Incorrect median",
                )
                if m in ("source", "profile"):
                    continue
                diff = corr[h, 4, ok] - corr[h, j, ok]
                compare = summary["profile_against"][m]
                require(
                    compare["median_delta"] == np.median(diff),
                    "Incorrect paired median",
                )
                for key, vals in (
                    ("wins", diff > 0),
                    ("ties", diff == 0),
                    ("losses", diff < 0),
                ):
                    require(compare[key] == int(vals.sum()), "Incorrect paired counts")
                for k, jj in (("worst", np.argmin(diff)), ("best", np.argmax(diff))):
                    require(
                        compare[k + "_cell"] == rc[ok][jj].tolist()
                        and compare[k + "_change"] == diff[jj],
                        "Incorrect extreme pair",
                    )


def images(folder, mask, arrays=None):
    """Check all exported pixels and geometry coverage. Hash decoded planes."""
    r, c = np.where(mask)
    i, j = r - r.min(), c - c.min()
    shape = (int(np.ptp(r) + 1) * Q, int(np.ptp(c) + 1) * Q)
    expected = np.zeros(shape, "u1")
    expected.reshape(shape[0] // Q, Q, shape[1] // Q, Q)[i, :, j, :] = 255
    with Image.open(folder / "valid.png") as img:
        require(np.array_equal(np.asarray(img), expected), "Unexpected valid-cell mask")
    hashes = {"valid.png": digest(expected.tobytes())}
    for m in METHODS:
        if arrays is not None:
            source = np.load(arrays / (m + ".npy"), mmap_mode="r", allow_pickle=False)
        for h in range(len(DEPTHS)):
            p = folder / f"{m}-{h}.png"
            if not p.is_file() and h != 2:
                continue
            with Image.open(p) as im:
                data = np.asarray(im)
                require(
                    data.shape == shape and data.dtype == np.uint8,
                    "Wrong display resolution",
                )
                require(not data[expected == 0].any(), "Out-of-footprint intensities")
                if arrays is not None:
                    got = data.reshape(shape[0] // Q, Q, shape[1] // Q, Q)[i, :, j, :]
                    require(
                        np.array_equal(got, np.rint(source[:, h]).astype("u1")),
                        "Incorrect image values",
                    )
                if h == 2:
                    hashes[p.name] = digest(data.tobytes())
    return hashes


def retained(folder, spec):
    """If the user retained the native arrays, check all five before opening any."""
    paths = {m: folder / (m + ".npy") for m in METHODS}
    if not any(path.exists() for path in paths.values()):
        return None
    for method, path in paths.items():
        require(
            path.is_file() and filehash(path) == spec["arrays"][method],
            f"Missing or changed native array for {method}",
        )
    return folder


def verify(folder=RESULTS):
    """Replay the compact checks. Raw probes in the receipt require atlas_render."""
    proof = json.loads(checked(folder / "proof.json", PROOF))
    meta = manifest()
    for name in ("cells.npz", "scores.json", "index.json", "inputs.json"):
        require(filehash(folder / name) == proof["sha256"][name], f"Changed {name}")
    records = json.loads((folder / "index.json").read_bytes())
    scores = json.loads((folder / "scores.json").read_bytes())
    with np.load(folder / "cells.npz", allow_pickle=False) as data:
        for s in SAMPLES:
            g, mask = geometry(s)
            record = records[s]
            expect = proof["samples"][s]
            require(record["stats"] == scores[s], "Mismatched summaries")
            inspect_cells(s, record, g, mask, dict(data))
            require(
                inspect_sections(record, g, mask) == expect["sections"],
                "Unexpected XY geometry",
            )
            arrays = retained(folder / s, meta["samples"][s])
            require(
                images(folder / s, mask, arrays) == expect["image_values_sha256"],
                "Unexpected display pixels",
            )
    return proof


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=RESULTS, help="Atlas output to check")
    args = p.parse_args()
    report = verify(args.folder)
    for sample, q in report["samples"].items():
        print(
            sample,
            q["cells"],
            "cells and",
            q["sections"]["stations"],
            "paired sections OK",
        )
