# SPDX-License-Identifier: MIT
"""Descriptive CT statistics for every selected surface cell in five placements."""

from __future__ import annotations

import numpy as np
from atlas_render import DEPTHS, METHODS, Q, filehash, manifest, triangles
from atlas_sections import raw
from PIL import Image


def pearson(a, b):
    """One pooled correlation, retaining every cell in the supplied selection."""
    if not len(a):
        return None
    x = np.array(a, dtype=float).reshape(-1)
    y = np.array(b, dtype=float).reshape(-1)
    x -= x.mean()
    y -= y.mean()
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    return float((x @ y) / denom) if denom else None


def local_r(a, b):
    """Correlate unquantized CT within cells. A constant side is undefined."""
    x = a.reshape(len(a), -1).astype(float)
    y = b.reshape(len(b), -1).astype(float)
    x -= x.mean(axis=1, keepdims=True)
    y -= y.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    return np.divide(
        np.sum(x * y, axis=1), denom, out=np.full(len(a), np.nan), where=denom > 0
    )


def support(r, zeros):
    """Inputs [depth,method,cell]. Both masks are shared across all placements."""
    common = np.isfinite(r).all(axis=1)
    return {"variable": common, "strict_nonzero": common & (zeros == 0).all(axis=1)}


def summary(rc, correlations, selector):
    """Paired comparison using exact double precision and first extreme in grid order."""
    active = np.flatnonzero(selector)
    result = {
        "n": len(active),
        "failed": int((~selector).sum()),
        "medians": {},
        "profile_against": {},
    }
    for j, name in enumerate(METHODS):
        vals = correlations[j, active]
        result["medians"][name] = float(np.median(vals)) if len(vals) else None
        if name in ("source", "profile"):
            continue
        diff = correlations[-1, active] - vals
        pair = {
            "wins": int((diff > 0).sum()),
            "ties": int((diff == 0).sum()),
            "losses": int((diff < 0).sum()),
            "median_delta": float(np.median(diff)) if len(diff) else None,
        }
        for tag, fn in (("worst", np.argmin), ("best", np.argmax)):
            idx = fn(diff) if len(diff) else None
            pair[tag + "_cell"] = rc[active[idx]].tolist() if idx is not None else None
            pair[tag + "_change"] = float(diff[idx]) if idx is not None else None
        result["profile_against"][name] = pair
    return result


def canvas(tiles, rc):
    """Map full 20×20 tiles to the cropped lattice, leaving unsupported areas zero."""
    pos = rc - rc.min(axis=0)
    nr, nc = map(int, pos.max(axis=0) + 1)
    a = np.zeros((nr * Q, nc * Q), np.uint8)
    a.reshape(nr, Q, nc, Q)[pos[:, 0], :, pos[:, 1], :] = tiles
    return a


def measure(sample, grids, mask, arrays, folder, *, all_depths=False):
    """Write native-intensity display PNGs and calculate the full five-depth tables."""
    cfg = manifest()["samples"][sample]
    rc = np.argwhere(mask)
    data = {}
    for name in METHODS:
        p = arrays / (name + ".npy")
        if filehash(p) != cfg["arrays"][name]:
            raise ValueError("Unexpected CT array digest")
        data[name] = np.load(p, mmap_mode="r", allow_pickle=False)
    areas = {
        k: float(triangles(g, mask)[-1].sum() * 0.00864**2) for k, g in grids.items()
    }
    shape = (np.ptp(rc, axis=0) + 1).tolist()
    stats = {
        "sample": sample,
        "segment": cfg["segment"],
        "origin_rc": rc.min(0).tolist(),
        "shape_rc": shape,
        "n_cells": len(rc),
        "per_plane": len(rc) * Q * Q,
        "depths": DEPTHS.tolist(),
        "areas_mm2": areas,
        "scores": [],
    }
    Image.fromarray(canvas(255, rc)).save(folder / "valid.png", compress_level=6)
    corr = np.empty((len(DEPTHS), len(METHODS), len(rc)), "<f8")
    zero_count = np.empty_like(corr, dtype="<u2")
    for h in range(len(DEPTHS)):
        src = data["source"][:, h]
        for j, method in enumerate(METHODS):
            a = data[method][:, h]
            corr[h, j] = local_r(src, a)
            zero_count[h, j] = np.sum(a == 0, axis=(1, 2))
            if all_depths or DEPTHS[h] == 0:
                img = canvas(np.rint(a).astype("u1"), rc)
                Image.fromarray(img).save(
                    folder / f"{method}-{h}.png", compress_level=2
                )
    keep = support(corr, zero_count)
    for h, off in enumerate(DEPTHS):
        src = data["source"][:, h]
        entry = {
            "depth": float(off),
            "raw_r": {},
            "zeros": {},
            "constant": {},
            "comparison": {},
        }
        for j, m in enumerate(METHODS):
            a = data[m][:, h]
            entry["raw_r"][m] = pearson(src, a)
            entry["zeros"][m] = int(zero_count[h, j].sum())
            entry["constant"][m] = int((np.ptp(a, axis=(1, 2)) == 0).sum())
        for key, selector in keep.items():
            include = selector[h]
            comp = summary(rc, corr[h], include)
            comp["global_r"] = {
                m: pearson(src[include], data[m][:, h][include]) for m in METHODS
            }
            entry["comparison"][key] = comp
        stats["scores"].append(entry)
    cells = {"rc": rc.astype("<u2"), "r": corr, "zero_count": zero_count, **keep}
    return stats, cells


def pack(stats, cells, grids, records):
    """Compact browser arrays. Preserve exact win/tie/loss even at float32 ties."""
    pos = cells["rc"].astype(int)
    corr = cells["r"]
    centers = {}
    for m, grid in grids.items():
        corners = grid[tuple(pos.T)].astype(float) + grid[tuple((pos + 1).T)].astype(
            float
        )
        centers[m] = raw((corners * 0.5).astype("<f4"))
    outcome = np.sign(corr[:, 4] - corr[:, 3])
    return {
        "stats": stats,
        "path": stats["sample"],
        "stations": records,
        "rc": raw((pos - stats["origin_rc"]).astype("<u2")),
        "centers": centers,
        "corr": raw(np.nan_to_num(corr, nan=-2).astype("<f4")),
        "zero_count": raw(cells["zero_count"]),
        "outcome": raw(np.nan_to_num(outcome, nan=-2).astype("i1")),
    }
