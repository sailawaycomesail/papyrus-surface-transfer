"""Export PHerc0841 CT and a four-context detector map for an arbitrary interior crop."""

import argparse
import json
import os
from itertools import product
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory

import numpy as np

from continuous import WEIGHTS, save
from continuous_blend import merge, pair, rectangle, region
from continuous_region import run_cpu
from eight_data import ROOT, digest, pin, require, write
from eight_grid import CANVAS, DONOR, SAMPLE, SCALE, SEGMENTS, TARGETS, present
from eight_patch import grid
from eight_render import (
    DEPTH,
    DEPTH_UM,
    access,
    box_limits,
    geometry,
    load_box,
    sample,
    scan,
)
from nine_maps import DATA_SHA, pinned
from nine_render import chunks
from pitch_patch import destination
from ray_plan import rect


def schedule(segment, origin, shape):
    """Use a global 64 stride with two complete contexts on each axis at every pixel."""
    origin, shape = pair(origin), pair(shape, 1)
    require(
        segment in SEGMENTS and max(shape) <= 256,
        "Choose a known segment and a crop up to 256 by 256",
    )
    axes = []
    for start, n, size in zip(origin, shape, CANVAS[segment], strict=True):
        lo, hi = start // 64 * 64 - 64, (start + n - 1) // 64 * 64
        require(lo >= 0 and hi + 128 <= size, "No four-window context at canvas edge")
        axes.append(range(lo, hi + 1, 64))
    windows = list(product(*axes))
    parents = sorted(
        {
            ((r + y) // 128 * 128, (c + x) // 128 * 128)
            for r, c in windows
            for y, x in product((0, 64), repeat=2)
        }
    )
    require(
        all(
            r + 128 <= CANVAS[segment][0] and c + 128 <= CANVAS[segment][1]
            for r, c in parents
        ),
        "Partial parent at edge",
    )
    top, dims = rectangle(parents)
    require(len(parents) * 128**2 == dims[0] * dims[1], "Missing context")
    return windows, parents, top, dims


def plan(segment, origin, shape):
    windows, parents, top, dims = schedule(segment, origin, shape)
    g, flags = grid(segment)
    views = {}
    used = set()
    for rc in parents:
        (r, c), (u, v) = rect(rc, SCALE)
        require(
            0 <= r <= u < len(g)
            and 0 <= c <= v < g.shape[1]
            and present(g[r : u + 1, c : v + 1]).all()
            and not flags[r : u + 1, c : v + 1].any(),
            f"Missing or extrapolated parent or halo at {rc}",
        )
        frame = geometry(g, list(rc))["guard"]
        box = box_limits([frame], DEPTH)
        views[rc] = (frame, box)
        used.update(chunks(box))
    return {
        "sample": SAMPLE,
        "segment": segment,
        "donor": DONOR,
        "grid_sha256": TARGETS[segment],
        "origin_rc": list(origin),
        "shape_rc": list(shape),
        "canvas_rc": list(CANVAS[segment]),
        "control_rc": "(global_rc + 0.5) / 5",
        "top": top,
        "context_shape": dims,
        "origins": windows,
        "parents": parents,
        "unique_64_cubes": len(used),
        "depth_um": DEPTH_UM.tolist(),
        "method": "guard",
    }, views


def render(info, views, fetch, workers):
    shape = info["context_shape"]
    top = info["top"]
    stack = np.zeros((21, *shape), "u1")
    mask = np.zeros(shape, bool)
    xyz = np.full((3, *shape), -1, "<f4")
    normals = np.zeros_like(xyz)
    hashes = {}
    with access(fetch):
        vol = scan()
        for rc, (frame, box) in views.items():
            p, n, _, valid = frame
            area = region(top, rc, (128, 128))
            block, source = load_box(vol, box, workers)
            require(
                all(hashes.get(k, d) == d for k, d in source.items()), "Chunk changed"
            )
            hashes.update(source)
            stack[(slice(None), *area)] = sample(block, frame, DEPTH)
            mask[area] = valid
            xyz[(slice(None), *area)] = np.moveaxis(
                np.where(valid[..., None], p, -1), -1, 0
            )
            normals[(slice(None), *area)] = np.moveaxis(
                np.where(valid[..., None], n, 0), -1, 0
            )
    require(len(hashes) == info["unique_64_cubes"], "Different footprint")
    info["chunk_sha256_zyx"] = hashes
    info["context_stack_sha256"] = digest(stack)
    sl = region(top, info["origin_rc"], info["shape_rc"])
    return stack, mask[sl], xyz[(slice(None), *sl)], normals[(slice(None), *sl)]


def combine(info, valid, probs, taper):
    coords = info["origins"]
    blended = merge(info["origin_rc"], valid, coords, probs, taper)
    require(
        np.array_equal(blended["count"], valid.astype("u1") * 4),
        "Missing prediction context",
    )
    fixed = [i for i, (r, c) in enumerate(coords) if r % 128 == c % 128 == 0]
    single = merge(
        info["origin_rc"],
        valid,
        [coords[i] for i in fixed],
        probs[fixed],
        np.ones_like(taper),
    )
    require(np.array_equal(single["count"], valid.astype("u1")), "No isolated score")
    return {
        "ink": blended["uint8"],
        "score": blended["score"],
        "spread": blended["spread"],
        "coverage": blended["count"],
        "isolated": single["score"],
    }


def export(info, views, out, checkpoint, python=None, fetch=False, workers=2):
    destination(out)
    require(pin(checkpoint) == WEIGHTS, "Wrong hybrid checkpoint")
    stack, valid, xyz, n = render(info, views, fetch, workers)
    require(valid.any(), "No accepted centers in this crop")
    with TemporaryDirectory(dir=out.parent) as d:
        tmp = Path(d)
        folder = tmp / "result"
        folder.mkdir()
        for k, a in (
            ("stack", stack),
            ("origins", info["origins"]),
            ("top", info["top"]),
        ):
            np.save(tmp / (k + ".npy"), a, allow_pickle=False)
        run_cpu(tmp, checkpoint, python)
        with np.load(tmp / "predictions.npz", allow_pickle=False) as f:
            maps = combine(info, valid, f["probabilities"], f["taper"])
        sl = region(info["top"], info["origin_rc"], info["shape_rc"])
        maps.update(
            stack=stack[(slice(None), *sl)],
            valid=valid.astype("u1") * 255,
            xyz=xyz,
            normal=n,
        )
        info.update(
            weights_sha256=WEIGHTS,
            detector="ScrollPrize ink_9um hybrid seed 42 step 75000, no augmentation",
            coordinates="Add origin_rc to local row and column. XYZ is at zero surface in donor voxels. Stack k samples XYZ + normal * depth_um[k] / 9.366.",
            masks="valid 255 retains a center. Invalid scores and spread are NaN, XYZ is -1, other invalid images are zero.",
            scores="Float32 sigmoid. Score blends four predictions with normalized symmetric Hann weights floored at 0.001. Spread is weighted population SD. Isolated uses one fixed tile. Ink truncates 255 * score.",
            source="Vesuvius Challenge and segmentation contributors, https://scrollprize.org/data",
            license="CC BY-NC 4.0. Keep DATA.md.",
            files={},
        )
        for k, a in maps.items():
            info["files"][k] = save(
                folder,
                k,
                np.ascontiguousarray(a),
                {"xyz": "CYX", "normal": "CYX", "stack": "ZYX"}.get(k, "YX"),
            )
        (folder / "DATA.md").write_bytes(pinned(ROOT.parents[1] / "DATA.md", DATA_SHA))
        write(folder / "map.json", info)
        destination(out)
        folder.rename(out)
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("segment", choices=SEGMENTS)
    for name in ("row", "column", "height", "width"):
        p.add_argument(name, type=int)
    p.add_argument("out", type=Path, nargs="?")
    group = p.add_mutually_exclusive_group(required=True)
    for flag in ("check", "fetch", "cache-only"):
        group.add_argument("--" + flag, action="store_true")
    p.add_argument(
        "--checkpoint", type=Path, default=os.getenv("INK_REFERENCE_CHECKPOINT")
    )
    p.add_argument("--python", type=Path, help="Python with CPU PyTorch")
    p.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = p.parse_args()
    try:
        require(
            args.check == (args.out is None), "Only --check omits the output directory"
        )
        if args.out:
            destination(args.out)
            require(args.checkpoint is not None, "Supply a local --checkpoint")
        info, views = plan(
            args.segment, (args.row, args.column), (args.height, args.width)
        )
        if args.check:
            print(json.dumps(info, indent=2))
        else:
            export(
                info,
                views,
                args.out,
                args.checkpoint,
                args.python,
                args.fetch,
                args.workers,
            )
            print("Saved", args.out, "with four contexts at every valid center")
    except (ValueError, RuntimeError, OSError, CalledProcessError) as exc:
        p.error(str(exc))
