# SPDX-License-Identifier: MIT
"""Build the same-date w023 / w028 demonstration without reading ink classes."""

from __future__ import annotations
import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import tifffile
from nine_labels import strided
from clearance_sources import grid, sources
from surface_distance import Surface, check, screen, write_json, digest

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results/clearance"
AUDIT = RESULTS / "audit"
VOLUME = "PHerc1667/20251217075048"
RUNS = (
    ("center", 100, 1, 1),
    ("context", 100, 128, 1),
    ("lattice", 100, 128, 64),
    ("narrow", 50, 1, 1),
    ("wide", 250, 1, 1),
)


def support(key, src):
    with np.load(AUDIT / "september.npz", allow_pickle=False) as z:

        def load(k):
            p = src["september"]["hashes"][k]
            a = z[key + "_" + k + "_header"].tobytes()
            b = z[key + "_" + k + "_raw"].tobytes()
            check(
                sha256(a).hexdigest() == p["2/zarr.json"]
                and sha256(b).hexdigest() == p["2/c/0/0"],
                "Unexpected September support shard",
            )
            return strided(a, b) > 0

        full = load("supervision")
        v = load("validation")
        check(not (v & ~full).any(), "Unexpected validation support")
        return full & ~v if key == "w023" else full & v


def clip(mask, origin=(0, 0)):
    # Remove only the outer rows and columns with no selected labels.
    y = np.flatnonzero(mask.any(axis=1))
    x = np.flatnonzero(mask.any(axis=0))
    return (
        mask[y[0] : y[-1] + 1, x[0] : x[-1] + 1].copy(),
        (int(origin[0] + y[0]), int(origin[1] + x[0])),
    )


def source(key, cache, small, fetch=False):
    ref = sources()[key]
    mask = support(key, ref)
    a = grid(cache, key, fetch)
    check(
        VOLUME.split("/")[1] in ref["grid"]["url"]
        and np.allclose(ref["grid"]["scale"], [0.05, 0.05]),
        "Different scan or scale",
    )
    shape = mask.shape
    check(
        shape == tuple(5 * np.array(a.shape[:2]))
        and int(mask.sum()) == {"w023": 5388557, "w028": 401932}[key],
        "Different mask or frame",
    )
    if small and key == "w023":
        # Chosen on the earlier witness. Keep the entire w028 reserve even for this crop.
        origin = (7040, 2688)
        mask = mask[7040:7552, 2688:3200].copy()
    else:
        mask, origin = clip(mask)
    # Real halo on each side, with extra control nodes for interpolation.
    lo = np.maximum(0, (np.array(origin) - 127) // 5 - 1)
    hi = np.minimum(a.shape[:2], (np.array(origin) + mask.shape + 127) // 5 + 3)
    section = a[lo[0] : hi[0], lo[1] : hi[1]].copy()
    return Surface(
        key, VOLUME, 2.399, 4, shape, origin, tuple(map(int, lo)), 20, section, mask
    )


def save_plane(path, a):
    tifffile.imwrite(
        path,
        a,
        metadata=None,
        software=False,
        photometric="minisblack",
        compression="zlib",
        maxworkers=1,
    )


def export(folder, role, s):
    base = folder / (s.name + ".tifxyz")
    base.mkdir()
    write_json(
        base / "meta.json", {"volume": s.volume, "type": "seg", "scale": [0.05, 0.05]}
    )
    for n, k in enumerate("xyz"):
        save_plane(base / (k + ".tif"), s.grid[..., n])
    save_plane(folder / (role + ".tif"), s.mask.astype("u1"))
    write_json(
        folder / (role + ".json"),
        {
            "name": s.name,
            "volume": s.volume,
            "voxel_um": s.pitch,
            "stride": s.stride,
            "canvas": s.canvas,
            "origin": s.origin,
            "control_origin": s.control_origin,
            "grid": base.name,
            "mask": role + ".tif",
        },
    )
    check(
        Surface.load(folder / (role + ".json")).info() == s.info(),
        "Export changed inputs",
    )


def create(cache, out, small=False, fetch=False):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent) as tmp:
        d = Path(tmp) / "input"
        d.mkdir()
        for role, k in [("train", "w023"), ("reserve", "w028")]:
            export(d, role, source(k, cache, small, fetch))
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        d.rename(out)


def verify(folder, small):
    name = "sample" if small else "study"
    pins = json.loads((RESULTS / (name + ".json")).read_bytes())
    a, b = (Surface.load(folder / (r + ".json")) for r in ["train", "reserve"])
    for key, dist, side, step in RUNS[:3] if small else RUNS:
        result, report = screen(a, b, dist, side, step)

        check(
            report == pins[key]["report"]
            and digest(result) == pins[key]["status_sha256"],
            "Different result for " + key,
        )
        print(key, report["retained"], "retained from", report["train"]["points"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    p.add_argument("--sample", action="store_true")
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Allow downloading missing pinned TIFXYZ planes into the cache",
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--out",
        type=Path,
        help="Write both input masks and the required XYZ controls in a new folder",
    )
    g.add_argument(
        "--verify",
        type=Path,
        help="Recompute and compare a prepared pair of inputs to the published results",
    )
    a = p.parse_args()
    if a.out:
        if not a.cache:
            p.error("Use --cache to select the geometry directory")
        create(a.cache, a.out, a.sample, a.fetch)
    else:
        if a.fetch or a.cache:
            p.error("Use --verify on a prepared directory without --fetch or --cache")
        verify(a.verify, a.sample)
