# SPDX-License-Identifier: MIT
"""Rebuild the PHerc0814 CT examples from the registered pitch study.

From the repository root use its core requirements and set SCROLL_CACHE.
A populated cache is read offline. Only --fetch may request missing CT data.
The prepared files can then be read with NumPy alone.
"""

import argparse
import json
from contextlib import nullcontext
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from unittest.mock import patch
from zipfile import BadZipFile, ZipFile, ZipInfo

import numpy as np

import ct
import pitch_patch as pp
from range_recovery import deposit, require, safe

EDGE = 64
WINDOW = slice(32, 97)
CREDIT = (
    "Vesuvius Challenge and contributors, CC BY-NC 4.0. Cropped scan data, "
    "surface windows and measurements prepared with OpenAI Codex. See DATA.md."
)


def footprint(origin):
    """Native chunks intersecting one 64³ box, in ZYX order."""
    return set(product(*(range(i // EDGE, (i + EDGE - 1) // EDGE + 1) for i in origin)))


def choose(center, allowed):
    """Use geometry alone. Retain a native boundary wherever context is missing."""
    anchor = np.floor(center).astype(int)
    native = tuple(map(int, anchor // EDGE * EDGE))
    require(footprint(native) <= allowed, "Anchor outside the registered footprint.")
    starts = zip(native, map(int, anchor - 31), strict=True)
    candidates = (v for v in product(*starts) if footprint(v) <= allowed)
    return min(
        candidates,
        key=lambda v: (float(np.sum((np.asarray(v) + 31.5 - center) ** 2)), v),
    )


class PinnedVolume(ct.Volume):
    """Validate each complete decoded chunk before cropping any of its bytes."""

    def __init__(self, pins):
        super().__init__(pp.SAMPLE, pp.VOLUME)
        require(list(self.shape) == pp.REG["target_shape_zyx"], "Unexpected volume.")
        self.pins = pins
        self.seen = {}

    def chunk(self, ijk):
        name = ",".join(map(str, ijk))
        require(name in self.pins, "Unplanned CT chunk.")
        data = super().chunk(ijk)
        require(
            data.shape == (EDGE,) * 3
            and data.dtype == np.uint8
            and pp.digest(data) == self.pins[name],
            f"Decoded CT chunk {name} differs from the pitch study.",
        )
        self.seen[name] = self.pins[name]
        return data


def pack(arrays):
    """Uncompressed numeric NPY members with fixed order and ZIP timestamps."""
    stream = BytesIO()
    with ZipFile(stream, "w") as z:
        for name, arr in arrays.items():
            f = BytesIO()
            np.save(f, np.ascontiguousarray(arr), allow_pickle=False)
            entry = ZipInfo(name + ".npy")
            entry.create_system = 3
            z.writestr(entry, f.getvalue())
    return stream.getvalue()


def example(site, prior):
    segment = prior["segment"]
    rc = prior["origin_rc"]
    meta, _, _, positions, normals = pp.geometry(segment, rc)
    require(meta["site"] == site, "Patch registration changed.")
    with np.load(pp.ROOT / (site + ".npz"), allow_pickle=False) as old:
        layers = old["aligned"]
    require(
        layers.shape == (21, 128, 128)
        and layers.dtype == np.uint8
        and pp.digest(layers) == prior["arrays"]["aligned"],
        "Published aligned stack changed.",
    )
    allowed = set(map(tuple, meta["chunks_zyx"]))
    origin = choose(positions[64, 64, ::-1], allowed)
    names = {",".join(map(str, k)) for k in footprint(origin)}
    require(names <= prior["december"].keys(), "Missing registered chunk digest.")
    volume = PinnedVolume({k: prior["december"][k] for k in names})
    cube = volume.box(origin, (EDGE,) * 3)
    require(set(volume.seen) == names, "Unexpected chunk coverage.")
    # Keep the original halo for edge derivatives. Recomputing on the smaller
    # window would replace centered differences at its boundary with one-sided ones.
    arrays = {
        "ct": cube,
        "origin_zyx": np.asarray(origin, dtype="<i8"),
        "xyz": positions[WINDOW, WINDOW].astype("<f8"),
        "normals": normals[WINDOW, WINDOW].astype("<f8"),
        "layers": layers[:, WINDOW, WINDOW],
    }
    blob = pack(arrays)
    info = {
        "file": site + ".npz",
        "sha256": sha256(blob).hexdigest(),
        "arrays": {k: pp.digest(v) for k, v in arrays.items()},
        "segment": segment,
        "origin_rc": rc,
        "canvas_center_rc": [v + 64 for v in rc],
        "origin_zyx": origin,
        "decoded_chunks_zyx": volume.seen,
        "aligned_sha256": prior["arrays"]["aligned"],
        "grid_xyz_sha256": meta["grid_xyz_sha256"],
        "grid": meta["grid"],
        "fine_layer_canvas": meta["fine_layer_canvas"],
        "fine_layer_level": meta["fine_layer_level"],
        "aligned_step": meta["aligned_step"],
        "median_pitch_rc_um": meta["median_pitch_rc_um"],
    }
    return blob, info


def build(out, *, site=None, fetch=False):
    out = safe(out)
    pp.destination(out)
    study = pp.pinned(pp.ROOT / "study.json", pp.STUDY_SHA)["sites"]
    require(site is None or site in study, "Choose one of the 21 pitch study site IDs.")
    selected = sorted(study) if site is None else [site]
    doc = {
        "credit": CREDIT,
        "license": "https://creativecommons.org/licenses/by-nc/4.0/",
        "sample": pp.SAMPLE,
        "volume": pp.VOLUME,
        "volume_url": ct.BASE + ct.catalog()[pp.SAMPLE][pp.VOLUME]["path"] + "0/",
        "voxel_um": pp.PITCH,
        "plan_sha256": pp.PLAN_SHA,
        "study_sha256": pp.STUDY_SHA,
        "sources_sha256": pp.SOURCES_SHA,
        "normal_convention": "Unit row tangent cross column tangent, evaluated on the full 128 by 128 XYZ grid.",
        "depth_voxels": pp.DEPTH.tolist(),
        "depth_um": (pp.DEPTH * pp.PITCH).tolist(),
        "point_xyz": "xyz + normals * depth_voxels[k], in level-zero voxels. Plane 10 is 1.1995 um off the surface.",
        "window": "Rows and columns 32 through 96 inclusive of results/pitch/<site>.npz aligned at origin_rc.",
        "crop": "Choose per axis between the containing chunk start and floor(center) - 31. Stay in the original ray footprint. Minimize squared distance to the cube center, breaking ties by ascending ZYX.",
        "hashes": "SHA-256 of each NPZ file and of raw C-order array bytes. Numeric arrays use little endian.",
        "sites": {},
    }
    # Finish every read and verification before creating any output.
    files = {}
    with nullcontext() if fetch else patch.object(ct, "fetch", pp.cached):
        for key in selected:
            blob, row = example(key, study[key])
            files[row["file"]] = blob
            doc["sites"][key] = row
    files["index.json"] = (
        json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    out.mkdir()
    for name, data in files.items():
        deposit(out / name, data)
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("out", type=Path, help="New directory in an existing folder.")
    parser.add_argument(
        "--site", help="One published site, e.g. 20250928235954-1. Defaults to all 21."
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Allow missing CT entries to be downloaded into SCROLL_CACHE.",
    )
    args = parser.parse_args()
    try:
        doc = build(args.out, site=args.site, fetch=args.fetch)
    except FileNotFoundError as e:
        parser.error(f"{e}. Check the full checkout and SCROLL_CACHE or use --fetch.")
    except (OSError, ValueError, BadZipFile, KeyError) as e:
        parser.error(str(e))
    print(f"Rebuilt {len(doc['sites'])} registered PHerc0814 examples.")


if __name__ == "__main__":
    main()
