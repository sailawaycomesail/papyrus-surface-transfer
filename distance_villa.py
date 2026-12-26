# SPDX-License-Identifier: MIT
"""Check Villa's actual default patch list and write an optional grid-specific mask."""

from __future__ import annotations
import argparse
from pathlib import Path
from types import SimpleNamespace
import json
from tempfile import TemporaryDirectory
import numpy as np
from scipy.spatial import cKDTree
from surface_distance import Surface, check, save, screen, digest, villa


def coords(rows):
    return [tuple(map(int, p.bbox[1:3])) for p in rows]


def discover(folder, s, keep, path=None):
    from vesuvius.ink_detection.volume_io import open_volume
    from vesuvius.ink_detection.data.patch_finding_default import find_segment_patches
    from vesuvius.ink_detection.types import Segment

    if path is None:
        path = folder / "support.zarr"
        villa(path, s, keep)
    volume = open_volume(path, 0)
    check(tuple(volume.shape) == (21, *s.canvas), "Unexpected ZYX shape")
    center = np.asarray(volume[10])
    y, x = s.origin
    selected = center[y : y + keep.shape[0], x : x + keep.shape[1]]
    check(
        np.array_equal(selected, keep)
        and np.count_nonzero(center) == np.count_nonzero(keep),
        "Villa read different support",
    )
    yy, xx = np.nonzero(selected)
    expected = np.argwhere(occupied(yy + y, xx + x, s.canvas)) * 64
    del selected, center, yy, xx
    # The image path contributes only its shape. The dummy labels are all zero.
    dummy = folder / "zero.zarr"
    villa(dummy, s, np.zeros((1, 1), bool))
    finding = SimpleNamespace(scan_scale=None, overlap=0.5, min_labeled_coverage=0.0)
    segment = Segment(
        data_config=SimpleNamespace(patch_size=(17, 128, 128), patch_finding=finding),
        source=SimpleNamespace(volume_scale=0),
        dataset_idx=0,
        segment_relpath=s.name,
        segment_dir=folder,
        segment_name=s.name,
        image_volume=path,
        inklabels=dummy,
        supervision_mask=path,
    )
    training, validation = find_segment_patches(segment, open_volume)
    rc = coords(training)
    check(not validation and np.array_equal(rc, expected), "Discovery grid changed")
    check(
        all(
            p.bbox == (2, y, x, 19, y + 128, x + 128)
            for p, (y, x) in zip(training, rc, strict=True)
        ),
        "Unexpected discovery bounding box",
    )
    return rc


def occupied(y, x, shape):
    cells = np.zeros(tuple((n + 63) // 64 for n in shape), bool)
    cells[y // 64, x // 64] = True
    return cells


def tiles(rc):
    return {(i + di, j + dj) for i, j in rc for di in (0, 64) for dj in (0, 64)}


def points(s, cells):
    base = np.indices((64, 64)).reshape(2, -1).T
    for start in range(0, len(cells), 32):
        chunk = cells[start : start + 32]
        q = (np.asarray(chunk)[:, None, :] + base).reshape(-1, 2)
        check((q < s.canvas).all(), "Patch crosses canvas boundary")
        xyz, ok = s.xyz(q)
        check(ok.all(), "Missing geometry in a discovered patch")
        yield chunk, xyz


def patch_hits(a, b, rc, reference, radius):
    ref = sorted(tiles(reference))
    tree = cKDTree(np.concatenate([xyz for _, xyz in points(b, ref)]))
    bad = set()
    for batch, z in points(a, sorted(tiles(rc))):
        ds = tree.query(z, distance_upper_bound=np.nextafter(float(radius), np.inf))[0]
        for cell, near in zip(
            batch, (ds.reshape(-1, 4096) <= radius).any(axis=1), strict=True
        ):
            if near:
                bad.add(cell)
    return {key for key in rc if bad & tiles([key])}


def suppress(s, bad):
    # Removing the entire first stride cell is necessary to disable that origin.
    keep = s.mask.copy()
    y, x = s.origin
    for r, c in bad:
        i, j = r - y, c - x
        if i + 64 > 0 and j + 64 > 0:
            keep[max(i, 0) : i + 64, max(j, 0) : j + 64] = False
    return keep


def entry(keep, rc, bad):
    return {
        "retained": int(keep.sum()),
        "mask_sha256": digest(keep),
        "patches": len(rc),
        "near_patches": len(set(rc) & bad),
        "origins_sha256": digest(np.asarray(rc, dtype="<i4")),
    }


def check_pair(pair, output=None, *, radius=100, only_origins=False, expected=None):
    a, b = (Surface.load(pair / (name + ".json")) for name in ("train", "reserve"))
    check(
        a.volume == b.volume and a.pitch == b.pitch,
        "Use the same volume and physical frame on both sides",
    )
    check(0 < radius < 1e9, "Specify a finite positive threshold")
    if output is not None and (output.exists() or output.is_symlink()):
        raise FileExistsError(output)
    result = {
        "format": "villa-origin-check-1",
        "train": a.info(),
        "reserve": b.info(),
        "radius_um": radius,
        "window": 128,
        "step": 64,
        "variants": {},
    }

    def run(s, keep, path=None):
        with TemporaryDirectory() as temp:
            return discover(Path(temp), s, keep, path)

    ref = run(b, b.mask)
    base = run(a, a.mask)
    bad = patch_hits(a, b, base, ref, radius)
    result["reserve_patches"] = len(ref)
    result["near_origins_rc"] = [list(q) for q in sorted(bad)]
    variants = result["variants"]
    variants["original"] = entry(a.mask, base, bad)
    for key, side, step in (
        []
        if only_origins
        else [
            ("center", 1, 1),
            ("lattice", 128, 64),
            ("context", 128, 1),
        ]
    ):
        status, report = screen(a, b, radius, side, step)
        keep = status == 1
        with TemporaryDirectory() as t:
            p = Path(t) / "mask"
            save(p, a, status, report, True)
            rc = run(a, keep, p / "supervision_mask.zarr")
        check(set(rc) <= set(base), "New origin")
        if side > 1:
            check(not set(rc) & bad, "Geometrically close patch remains")
        variants[key] = entry(keep, rc, bad)
    keep = suppress(a, bad)
    check(keep.any(), "No training positions remain for Villa discovery")
    status = a.mask.astype("u1") + (a.mask & ~keep)
    with TemporaryDirectory() as t:
        p = Path(t) / "output"
        save(p, a, status, result, True)
        rc = run(a, keep, p / "supervision_mask.zarr")
    check(set(rc) == set(base) - bad, "Incorrect patch removal")
    variants["origin"] = entry(keep, rc, bad)
    if expected is not None:
        check(result == expected, "Different Villa patch result")
    if output:
        save(output, a, status, result, True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "pair",
        type=Path,
        help="Folder containing train.json and reserve.json descriptors",
    )
    parser.add_argument(
        "--out", type=Path, help="New folder for the specialized 128/64 output"
    )
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--only-origins",
        action="store_true",
        help="Skip extra comparison masks on your own pair",
    )
    parser.add_argument(
        "--radius-um", type=float, default=100, help="Near threshold in micrometers"
    )
    args = parser.parse_args()
    expected = None
    if args.verify:
        if args.only_origins or args.radius_um != 100:
            parser.error("Use --verify for the full reference run at 100 micrometers")
        p = Path(__file__).resolve().parent / "results/clearance/villa.json"
        expected = json.loads(p.read_bytes())
    result = check_pair(
        args.pair,
        args.out,
        radius=args.radius_um,
        only_origins=args.only_origins,
        expected=expected,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
