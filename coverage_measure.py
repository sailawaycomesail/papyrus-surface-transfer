"""Check held-out surfaces by two-way CT matching and direct local texture.

The high-pass matching step is blind to the map and mask. All loaded source
and target data are the same three native chunks in the two reconstructions.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from coverage_plan import (
    MASKS,
    ROOT,
    SAMPLES,
    check_plan,
    digest,
    path_for,
    verify_freeze,
    write_once,
)
from ct import Volume
from expand_measure import extra_catalog
from field_test import sample_cube
from mesh import CACHE, HERE, load_grid, valid_mask
from probes import ncc as texture_ncc
from register import MIN_NCC, highpass, ncc, subvoxel
from scipy.ndimage import map_coordinates
from selected_support import BUNDLES, load_mask, read, zip_grid
from transfer import mapping

MID = np.array([95.5, 31.5, 31.5])
BEGIN = np.array([76, 12, 12])
EDGE = 40
CYCLE = 1.5
TOLERANCE = 2.0
UV = np.mgrid[-9:10, -9:10]


def peak(search, template):
    """Estimate the start of a 40-cube template in an already filtered window."""
    if template.shape != (EDGE,) * 3:
        raise ValueError("Template must be a 40-cube")
    scores = ncc(search, template)
    index = np.array(np.unravel_index(scores.argmax(), scores.shape))
    edge = bool(np.any((index == 0) | (index == np.array(scores.shape) - 1)))
    offset = np.zeros(3) if edge else subvoxel(scores, index)
    return index, index + offset, float(scores[tuple(index)]), edge


def crop(a, index):
    return a[tuple(slice(v, v + EDGE) for v in index)]


def match_both(a, b):
    """Peak location, quality gate, and reverse localization of the integer target crop."""
    if a.shape != b.shape or a.shape != (192, 64, 64):
        raise ValueError("Expected two 192 by 64 by 64 windows")
    source, target = highpass(a), highpass(b)
    idx, loc, score, edge = peak(target, crop(source, BEGIN))
    forward = bool(not edge and score >= MIN_NCC)
    back_score = back_edge = closure = None
    verified = False
    if forward:
        _, back, back_score, back_edge = peak(source, crop(target, idx))
        closure = float(np.linalg.norm(back - BEGIN))
        verified = bool(not back_edge and back_score >= MIN_NCC and closure <= CYCLE)
    return dict(
        delta_xyz=(loc - BEGIN)[::-1].tolist(),
        peak=score,
        edge=edge,
        forward=forward,
        reverse_peak=back_score,
        reverse_edge=back_edge,
        closure=closure,
        reciprocal=verified,
    )


def surface(grid, rc, scale):
    """Sample the native UV positions around a vertex from its enclosing controls."""
    ry, rx = np.asarray(scale)[::-1]
    if ry <= 0 or rx <= 0 or not np.isclose(rx, ry):
        raise ValueError("Expected the supplied isotropic UV scales")
    r, c = rc
    pad = int(np.ceil(9 * rx))
    if r < pad or c < pad:
        return None
    window = grid[r - pad : r + pad + 1, c - pad : c + pad + 1]
    if window.shape != (2 * pad + 1, 2 * pad + 1, 3) or not valid_mask(window).all():
        return None
    pos = pad + UV * rx
    return np.stack(
        [
            map_coordinates(x, pos, order=1, prefilter=False, output=np.float64)
            for x in window.transpose(2, 0, 1)
        ],
        axis=-1,
    )


def pixels(a, xyz, origin):
    if xyz is None:
        return None
    p = xyz[..., ::-1] - origin
    if np.any(p < 0) or np.any(p > np.array(a.shape) - 1):
        return None
    return map_coordinates(
        a, np.moveaxis(p, -1, 0), order=1, output=np.float32, prefilter=False
    )


def texture(x, y):
    return None if x is None or y is None else texture_ncc(x, y)


def prepare(doc):
    record = read(MASKS)["samples"][doc["sample"]]
    geometries = {}
    with ZipFile(BUNDLES / record["archive"]) as z:
        for item in record["grids"]:
            seg = item["segment"]
            orig, meta = load_grid(CACHE / doc["sample"] / seg)
            moved, after = zip_grid(z, item)
            if meta["scale"] != after["scale"]:
                raise ValueError("Mismatched UV scales")
            mask = load_mask(item)
            for row in doc["sites"]:
                if row["segment"] != seg:
                    continue
                rc = tuple(row["rc"])
                if (
                    mask[rc] != row["flags"]
                    or not np.array_equal(orig[rc], row["source"])
                    or not np.array_equal(moved[rc], row["selected"])
                ):
                    raise ValueError("Planned grid or flags changed")
                geometries[seg, rc] = tuple(
                    surface(g, rc, meta["scale"]) for g in (orig, moved)
                )
    return [geometries[s["segment"], tuple(s["rc"])] for s in doc["sites"]]


def measure(site, old, new, at_center, quads):
    origin = (np.array(site["block_zyx"]) - [1, 0, 0]) * 64
    a, b = [vol.box(origin, (192, 64, 64)) for vol in (old, new)]
    m = match_both(a, b)
    actual = (origin + MID)[::-1] + m["delta_xyz"]
    residual = float(np.linalg.norm(actual - at_center)) if m["forward"] else None
    src = np.asarray(site["source"])[::-1] - origin
    dest = np.asarray(site["selected"])[::-1] - origin
    source_cube = sample_cube(a, src)
    source_image = pixels(a, quads[0], origin)
    return dict(
        block_zyx=site["block_zyx"],
        source_sha256=sha256(a).hexdigest(),
        target_sha256=sha256(b).hexdigest(),
        **m,
        error=residual,
        supported=bool(m["reciprocal"] and residual <= TOLERANCE),
        cube_unchanged=texture(source_cube, sample_cube(b, src)),
        cube_selected=texture(source_cube, sample_cube(b, dest)),
        uv_unchanged=texture(source_image, pixels(b, quads[0], origin)),
        uv_selected=texture(source_image, pixels(b, quads[1], origin)),
    )


def compare(x, y):
    if x.keys() != y.keys():
        raise ValueError("Inconsistent field names")
    for k, v in x.items():
        if isinstance(v, float) or k == "delta_xyz":
            np.testing.assert_allclose(v, y[k], rtol=0, atol=1e-4)
        elif v != y[k]:
            raise ValueError("Changed field " + k)


def run(sample, workers, replay):
    path = path_for(sample)
    doc = read(path)
    check_plan(sample, doc)
    with extra_catalog():
        old, new = [Volume(sample, doc[k]) for k in ("source", "target")]
    reg, model, f = mapping(sample)
    if (doc["source"], doc["target"], doc["model"]) != (
        reg["old_id"],
        reg["new_id"],
        model,
    ):
        raise ValueError("Incompatible registration")
    sites = doc["sites"]
    centers = np.array([row["block_zyx"][::-1] for row in sites]) * 64 + 31.5
    predictions = f(centers)
    quads = prepare(doc)
    dest = ROOT / (sample + "-ct.json")
    cache = Path(
        os.getenv("PROSPECTIVE_CACHE", HERE.parent / "work" / "prospective-cache")
    ) / digest(path)
    cache.mkdir(exist_ok=True, parents=True)

    def process(i):
        local = cache / f"{i:04}.json"
        if not replay and local.exists():
            cached = read(local)
            if cached["block_zyx"] != sites[i]["block_zyx"]:
                raise ValueError("Misaligned checkpoint")
            return cached
        measured = measure(sites[i], old, new, predictions[i], quads[i])
        if not replay:
            temp = local.with_suffix(".tmp")
            temp.write_text(json.dumps(measured, allow_nan=False))
            temp.replace(local)
        return measured

    results = []
    with ThreadPoolExecutor(workers) as pool:
        for i, r in enumerate(pool.map(process, range(len(sites))), 1):
            results.append(r)
            if i % 100 == 0:
                print(sample, i, "/", len(sites), flush=True)
    report = dict(plan_sha256=digest(path), observations=results)
    if dest.exists():
        previous = read(dest)
        if previous["plan_sha256"] != report["plan_sha256"]:
            raise ValueError("Changed plan")
        for a, b in zip(previous["observations"], results, strict=True):
            compare(a, b)
    else:
        write_once(dest, report)
    print(sample, len(sites), "checked" if replay else "complete", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", choices=SAMPLES)
    ap.add_argument("--workers", type=int, default=3, choices=range(1, 9))
    ap.add_argument(
        "--replay",
        action="store_true",
        help="Ignore derived checkpoints and recompute from CT",
    )
    args = ap.parse_args()
    verify_freeze()
    for s in [args.sample] if args.sample else SAMPLES:
        run(s, args.workers, args.replay)
