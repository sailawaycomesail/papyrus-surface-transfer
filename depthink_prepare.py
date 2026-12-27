# SPDX-License-Identifier: MIT
"""Rebuild native CT references for the four geometry-selected P2 examples.

Run in a full checkout with the core dependencies and SCROLL_CACHE set.
Only --fetch allows missing coarse scan data to be requested. No model,
probability map or class labels enter the reference creation.
"""

import argparse
import json
from contextlib import nullcontext
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from unittest.mock import patch
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

import ct
import p2_check as check
import p2_render as render
from depthink_geometry import _taps, geometry_reference
from p2_grid import COARSE, SAMPLE, SEGMENT
from physical import require
from range_recovery import deposit, safe
from reader_oracle import cached

STUDY = "81d5eb67c260e72cd4d507fff24f15a56b932c1dd74d8dd9e08eac2eb5bd8824"
EXAMPLES = {
    "A": "ecfc48d3e8d5e051979cd418417868f0a3e082295b553a53bf2bbec6ff7c63c2",
    "B": "1468af7ca4eb1cd53eff8fea4043fcf24c787b68775fac39f0a284d2aef42e0f",
    "C": "544fc6556c9c561aada68d0552f563919ba1bb30477634fe13037e0a3b12859e",
    "D": "4c09eb3e0e8cc7f5baaaaad5c970aa035b962afee7f4b6103bf726908ce7a197",
}
PITCH = 9.362
DEPTH = np.arange(-10, 11) * 8.86
CREDIT = "Vesuvius Challenge and contributors, CC BY-NC 4.0. Cropped CT and signed geometry prepared with OpenAI Codex. See DATA.md."


def pack(arrays):
    stream = BytesIO()
    with ZipFile(stream, "w") as z:
        for name, value in arrays.items():
            body = BytesIO()
            np.save(body, np.ascontiguousarray(value), allow_pickle=False)
            info = ZipInfo(name + ".npy")
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(
                info, body.getvalue(), compress_type=ZIP_DEFLATED, compresslevel=6
            )
    return stream.getvalue()


def crop(volume, points, normals, allowed, pins):
    """Keep all eight neighbors of every requested sample and omit other voxels."""
    endpoints = points + normals * (DEPTH[0] / PITCH)
    opposite = points + normals * (DEPTH[-1] / PITCH)
    low = np.floor(np.minimum(endpoints, opposite).min(0)[::-1]).astype("<i8")
    high = np.floor(np.maximum(endpoints, opposite).max(0)[::-1]).astype("<i8") + 2
    require(
        (low >= 0).all() and (high <= volume.shape).all() and (high - low <= 256).all(),
        "Unexpected reference extent.",
    )
    mask = _taps(tuple(high - low), low, points, normals, PITCH, DEPTH)
    data = np.zeros(mask.shape, np.uint8)
    used = {}
    count = 0
    for key in product(
        *(range(a // 64, (b - 1) // 64 + 1) for a, b in zip(low, high, strict=True))
    ):
        origin = np.array(key) * 64
        begin, end = np.maximum(origin, low), np.minimum(origin + 64, high)

        def window(offset, begin=begin, end=end):
            return tuple(
                slice(i, j) for i, j in zip(begin - offset, end - offset, strict=True)
            )

        target = window(low)
        selected = mask[target]
        if not selected.any():
            continue
        name = ",".join(map(str, key))
        require(key in allowed and name in pins, "Unexpected coarse CT chunk.")
        block = volume.chunk(key)
        require(
            block.dtype == np.uint8
            and block.shape == (64,) * 3
            and check.digest(block) == pins[name],
            "Coarse chunk differs from the published P2 study.",
        )
        data[target][selected] = block[window(origin)][selected]
        count += int(selected.sum())
        used[name] = pins[name]
    require(count == int(mask.sum()), "Incomplete source coverage.")
    return data, mask, low, used


def reference(letter, rc, grid, volume, pins):
    geom = render.frame(grid, rc, "coarse")
    x, n, valid = geom
    xyz = render.rays(x).astype("<f8")
    normals = render.rays(n).astype("<f8")
    xyz[~valid] = np.nan
    normals[~valid] = np.nan
    old = check.pinned(check.BASE / "examples" / (letter + ".npz"), EXAMPLES[letter])
    with np.load(BytesIO(old), allow_pickle=False) as z:
        require(
            z["origin"].tolist() == rc and np.array_equal(z["valid"][2], valid),
            "Historical field address or validity changed.",
        )
        stack = z["ct"][2]
    allowed = set(render.footprint(geom, "coarse"))
    data, mask, origin, used = crop(volume, xyz[valid], normals[valid], allowed, pins)
    arrays = {
        "ct": data,
        "ct_valid": mask,
        "origin_zyx": origin,
        "xyz": xyz,
        "normals": normals,
    }
    image = geometry_reference(**arrays, voxel_um=PITCH, depth_um=DEPTH, valid=valid)
    require(
        np.array_equal(image, stack),
        "Physical reslice differs from the original P2 stack.",
    )
    blob = pack(arrays)
    return blob, {
        "file": letter + ".npz",
        "sha256": sha256(blob).hexdigest(),
        "arrays": {k: check.digest(v) for k, v in arrays.items()},
        "origin_rc": rc,
        "origin_zyx": origin.tolist(),
        "ct_shape_zyx": list(data.shape),
        "valid_rays": int(valid.sum()),
        "supported_samples": int(valid.sum()) * len(DEPTH),
        "stored_voxels": int(mask.sum()),
        "layers_sha256": check.digest(stack),
        "valid_sha256": check.digest(valid),
        "published_example_sha256": EXAMPLES[letter],
        "decoded_chunks_zyx": used,
    }


def build(out, *, fetch=False):
    out = safe(out)
    require(
        not out.exists() and out.parent.is_dir(),
        "Choose a new folder with an existing parent.",
    )
    plan = json.loads(check.pinned(check.BASE / "plan.json", check.PLANSHA))
    study = json.loads(check.pinned(check.BASE / "study.json", STUDY))
    require(
        study["plan"] == check.PLANSHA
        and study["order"][2] == "coarse"
        and np.array_equal(DEPTH, render.UM)
        and PITCH == render.PITCH["coarse"],
        "Wrong P2 registration.",
    )
    grid = check.vertices("coarse", plan)
    meta = render.metadata()["coarse"]
    result = {
        "credit": CREDIT,
        "license": "https://creativecommons.org/licenses/by-nc/4.0/",
        "sample": SAMPLE,
        "segment": SEGMENT,
        "volume": COARSE,
        "source": ct.BASE + meta["path"] + "0/",
        "header_sha256": meta["sha256"],
        "grid_xyz_sha256": plan["grids"]["coarse"],
        "plan_sha256": check.PLANSHA,
        "study_sha256": STUDY,
        "voxel_um": PITCH,
        "depth_um": DEPTH.tolist(),
        "geometry": "Evaluate controls at (origin_rc + pixel_rc + 0.5) / 5. Cross row and column tangents with the original halo and normalize in XYZ. Retain the original P2 geometry mask.",
        "sampling": "Plane k at (k - 10) * 8.86 micrometers. Trilinear interpolation in native 9.362 micrometer voxels, float32 to nearest uint8 with ties to even.",
        "support": "ct_valid marks exactly the required interpolation taps. Entries outside it are placeholders. Use only these 21 depths and their permutations. The archived 2D valid mask identifies supported rays.",
        "hashes": "SHA-256 of the NPZ file and the raw C-order little-endian arrays. The latter can also be compared across ZIP compression versions.",
        "examples": {},
    }
    files = {}
    with nullcontext() if fetch else patch.object(ct, "fetch", cached):
        vol = render.scan("coarse")
        for k, rc in zip(EXAMPLES, plan["examples"], strict=True):
            blob, row = reference(k, rc, grid, vol, study["native"]["coarse"])
            files[row["file"]] = blob
            result["examples"][k] = row
    files["index.json"] = (
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    out.mkdir()
    for name, blob in files.items():
        deposit(out / name, blob)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("out", type=Path, help="New folder in an existing directory.")
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch missing coarse CT ranges into SCROLL_CACHE.",
    )
    args = parser.parse_args()
    try:
        result = build(args.out, fetch=args.fetch)
    except FileNotFoundError as err:
        parser.error(f"{err}. Check the full release and SCROLL_CACHE.")
    except (OSError, ValueError, BadZipFile, KeyError) as err:
        parser.error(str(err))
    n = sum(v["supported_samples"] for v in result["examples"].values())
    print(
        f"Rebuilt four original PHerc0500P2 references and compared {n:,} supported samples."
    )


if __name__ == "__main__":
    main()
