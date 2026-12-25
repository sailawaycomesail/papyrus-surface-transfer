"""Export one 21 × 128 × 128 PHerc0814 stack on a registered fine-layer canvas."""

from __future__ import annotations

import argparse
import json
import subprocess
from contextlib import nullcontext
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import BadZipFile

import numpy as np

import ct
from continuous import WEIGHTS, save, write_json
from continuous_region import run_cpu
from demo import Sampler
from inspect_surface import LABELS, OPEN, get_grid
from pitch_plan import (
    DEPTH,
    PITCH,
    REG,
    ROOT,
    SAMPLE,
    SIDE,
    TARGET,
    axes,
    digest,
    require,
    sample,
    spacing,
)
from pitch_score import NAMES
from pitch_study import Limited, draw, identifier
from reader_oracle import cached

PLAN_SHA = "36049fc9959186908b41d367c5dbf4d5e9dbec49587a94d253164f00f00a8701"
STUDY_SHA = "57eb56d94f390459030632f856fe23c9a9d44be1efb264db67bf4a1510af24c7"
SOURCES_SHA = "22b966a844bf6137afdce095eb00b5fdda01c97489a927730662577336baac4d"
SCORES_SHA = "8b2d5d1a08b370ebce843e07797e7b1ff35d188c596d0abb69412a2e2782ebf6"
VOLUME = REG["new_id"]
CREDITS = Path(__file__).with_name("DATA.md")
EDGE = "Normals use one-sided differences at patch edges. Isolated detector scores can vary with crop position."


def pinned(path, expected):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, "Wrong release file " + path.name)
    return json.loads(data)


def segments():
    return pinned(ROOT / "plan.json", PLAN_SHA)["segments"]


def lattice(key, row):
    info, grid, _, codes = get_grid(SAMPLE, key)
    recipe = row["recipe"]
    require(
        info["target"] == VOLUME
        and digest(grid) == row["selected_xyz"]
        and spacing(grid, info["scale"])["level"] == recipe["level"]
        and 0.05 * 2 ** recipe["level"] == recipe["aligned_step"],
        "Transferred grid or pitch differs from the registered plan",
    )
    canvas = [round(n / recipe["aligned_step"]) for n in grid.shape[:2]]
    return info, grid, codes, canvas


def list_sites():
    print("Segment         Level   Step   Canvas H×W    Published row,column origins")
    for key, row in segments().items():
        _, _, _, (h, w) = lattice(key, row)
        recipe = row["recipe"]
        starts = "  ".join(",".join(map(str, s["origin_rc"])) for s in row["sites"])
        print(
            f"{key}    {recipe['level']}     {recipe['aligned_step']:.2f}   {h}×{w}     {starts}"
        )


def stencils(p, n):
    """Exact 64-cube footprint of all eight trilinear neighbors at every depth."""
    xyz = p[None] + DEPTH[:, None, None, None] * n
    lo = np.floor(xyz.reshape(-1, 3)[:, ::-1]).astype(np.int32)
    shape = np.array(REG["target_shape_zyx"])
    require(
        (lo >= 0).all() and (lo + 1 < shape).all(), "Depth ray leaves the December scan"
    )
    dims = (shape + 63) // 64
    ids = set()
    for corner in product((0, 1), repeat=3):
        a = (lo + np.asarray(corner, np.int32)) // 64
        ids.update(np.unique(np.ravel_multi_index(a.T, dims)))
    return sorted(tuple(map(int, np.unravel_index(i, dims))) for i in ids)


def geometry(key, origin):
    table = segments()
    require(key in table, "Unknown PHerc0814 segment. Run --list for registered IDs.")
    require(
        len(origin) == 2 and all(type(v) is int and v >= 0 for v in origin),
        "Use a nonnegative integer row and column",
    )
    origin = list(origin)
    row = table[key]
    recipe = row["recipe"]
    info, grid, codes, canvas = lattice(key, row)
    require(
        all(v + SIDE <= size for v, size in zip(origin, canvas, strict=True)),
        f"The full 128-square patch must fit in canvas {canvas} (rows, columns)",
    )
    _, pair = next(axes(recipe, origin))
    lo = [int(np.floor(v[0])) for v in pair]
    hi = [int(np.floor(v[-1])) + 1 for v in pair]
    require(
        (np.array(hi) <= codes.shape).all(),
        "Patch extends beyond the last interpolable control cell. Move inward.",
    )
    window = codes[lo[0] : hi[0], lo[1] : hi[1]]
    blocked = np.argwhere(window != OPEN)
    if len(blocked):
        i, j = blocked[0]
        raise ValueError(
            f"Blocked atlas cell ({lo[0] + i},{lo[1] + j}) = {LABELS[window[i, j]]}. "
            "Choose another origin or try one from --list."
        )
    pos, normal = sample(grid, pair)
    site = next(
        (
            identifier(key, i)
            for i, s in enumerate(row["sites"])
            if s["origin_rc"] == origin
        ),
        None,
    )
    meta = {
        "sample": SAMPLE,
        "segment": key,
        "volume": VOLUME,
        "voxel_um": PITCH,
        "volume_url": ct.BASE + ct.catalog()[SAMPLE][VOLUME]["path"] + "0/",
        "plan_sha256": PLAN_SHA,
        "site": site,
        "grid": {k: info[k] for k in ("archive", "directory", "shape_rc", "method")},
        "grid_xyz_sha256": row["selected_xyz"],
        "canvas_rc": canvas,
        "origin_rc": origin,
        "shape_rc": [SIDE, SIDE],
        "fine_layer_canvas": pinned(ROOT / "sources.json", SOURCES_SHA)[key][
            "fine_layers"
        ],
        "fine_layer_level": recipe["level"],
        "aligned_step": recipe["aligned_step"],
        "target_um": TARGET,
        "median_pitch_rc_um": recipe["aligned_pitch_rc_um"],
        "native_step_rc": recipe["native_step_rc"],
        "control_rc": "(origin_rc + local_rc + 0.5) * aligned_step",
        "native_full_raster_rc": "control_rc / native_step_rc",
        "cells_start_rc": lo,
        "cells_stop_rc_exclusive": hi,
        "components": "Pages X,Y,Z in level-0 December voxel coordinates. XYZ is the zero-offset surface.",
        "ray": "XYZ + depth_voxels[k] * unit(cross(dXYZ/drow, dXYZ/dcolumn))",
        "depth_voxels": DEPTH.tolist(),
        "depth_um": (DEPTH * PITCH).tolist(),
        "sampler": "Bilinear control interpolation, trilinear CT, float32 to nearest uint8 (ties to even)",
        "surface_plane": 10,
        "chunks_zyx": [list(t) for t in stencils(pos, normal)],
        "warning": EDGE,
    }
    return meta, grid, pair, pos, normal


def published(key, site, base):
    with np.load(base / (site + ".npz"), allow_pickle=False) as data:
        stack = data["aligned"]
    scores = pinned(base / "scores.json", SCORES_SHA)
    with np.load(base / "scores.npz", allow_pickle=False) as data:
        maps = data[site]
    spec = scores["sites"][site]
    require(
        scores["order"] == list(NAMES)
        and spec["segment"] == key
        and maps.shape == (len(NAMES), SIDE, SIDE)
        and digest(maps) == spec["sha256"],
        "Published score maps changed",
    )
    return stack, maps[NAMES.index("aligned")]


def render(meta, grid, pair, *, fetch):
    # The public decoder has a module-level transport. Keep it cache-only for
    # the whole call, including metadata, shard indices and worker threads.
    with nullcontext() if fetch else patch.object(ct, "fetch", cached):
        try:
            volume = ct.Volume(SAMPLE, VOLUME)
            require(
                list(volume.shape) == REG["target_shape_zyx"],
                "Wrong December volume dimensions",
            )
            sampler = Sampler(Limited(volume, set(map(tuple, meta["chunks_zyx"]))), 2)
            stack = draw(sampler, grid, pair)
        except FileNotFoundError as exc:
            if fetch:
                raise
            raise ValueError(
                f"{exc}. Set SCROLL_CACHE, use --published or explicitly allow --fetch."
            ) from exc
    return stack, sampler.digests


def predict(stack, checkpoint, python):
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        np.save(d / "stack.npy", stack, allow_pickle=False)
        np.save(d / "origins.npy", np.zeros((1, 2), int), allow_pickle=False)
        np.save(d / "top.npy", np.zeros(2, int), allow_pickle=False)
        run_cpu(d, checkpoint, python)
        with np.load(d / "predictions.npz", allow_pickle=False) as data:
            return data["probabilities"][0]


def destination(out):
    require(not out.exists() and not out.is_symlink(), "Choose a new output folder")
    require(
        out.parent.is_dir(), "Create the parent directory of the output folder first"
    )


def extract(key, origin, out, mode, *, checkpoint=None, python=None, base=ROOT):
    require(
        mode in ("published", "cache-only", "fetch", "check"), "Specify one source mode"
    )
    require(
        (checkpoint is None) == (python is None),
        "Pass --checkpoint and --python together",
    )
    require(
        checkpoint is None or mode in ("cache-only", "fetch"),
        "A CPU checkpoint is only used with --cache-only or --fetch",
    )
    require(
        (out is None) == (mode == "check"),
        "Supply a new output directory except with --check",
    )
    if out is not None:
        out = Path(out)
        destination(out)
    meta, grid, pair, pos, normal = geometry(key, origin)
    if mode == "check":
        return meta
    if checkpoint is not None:
        require(Path(python).is_file(), "Pass the path to the CPU Python executable")
        require(
            Path(checkpoint).stat().st_size == 138360039
            and sha256(Path(checkpoint).read_bytes()).hexdigest() == WEIGHTS,
            "Wrong checkpoint. See CROSS_MODEL.md.",
        )
    site = meta["site"]
    chunks = [",".join(map(str, k)) for k in meta["chunks_zyx"]]
    record = None
    if site:
        record = pinned(base / "study.json", STUDY_SHA)["sites"][site]
        require(
            record["origin_rc"] == list(origin)
            and record["segment"] == key
            and set(chunks) <= record["december"].keys(),
            "Study footprint changed",
        )
        meta["study_sha256"] = STUDY_SHA
    score = None
    if mode == "published":
        require(
            site is not None,
            "No published patch at this origin. Use --list to see exact addresses.",
        )
        stack, score = published(key, site, base)
        hashes = record["december"]
        meta["scores_sha256"] = SCORES_SHA
    else:
        stack, hashes = render(meta, grid, pair, fetch=mode == "fetch")
        require(set(hashes) == set(chunks), "Unexpected CT chunk coverage")
    require(
        stack.shape == (21, SIDE, SIDE) and stack.dtype == np.uint8, "Invalid CT stack"
    )
    if record is not None:
        require(
            digest(stack) == record["arrays"]["aligned"]
            and all(hashes[k] == record["december"][k] for k in chunks),
            "CT or aligned stack differs from the published patch",
        )
    require(stack[2:19].any(), "No CT signal in the 17 detector input planes")
    if checkpoint is not None:
        score = predict(stack, checkpoint, python)
    meta.update(mode=mode, chunk_sha256_zyx={k: hashes[k] for k in chunks})
    images = {
        "stack": (stack, "ZYX"),
        "surface": (stack[10], "YX"),
        "xyz": (pos.transpose(2, 0, 1).astype("<f4"), "CYX"),
        "normal": (normal.transpose(2, 0, 1).astype("<f4"), "CYX"),
    }
    if score is not None:
        require(
            score.shape == (SIDE, SIDE)
            and score.dtype == np.float32
            and np.isfinite(score).all()
            and 0 <= score.min() <= score.max() <= 1,
            "Invalid detector output",
        )
        images["score"] = score, "YX"
        meta["detector"] = {
            "checkpoint_sha256": WEIGHTS,
            "planes": "2..18 inclusive",
            "output": "Uncalibrated sigmoid, single patch, no augmentation or threshold",
        }
    with TemporaryDirectory(dir=out.parent) as tmp:
        d = Path(tmp)
        meta["files"] = {
            k + ".tif": save(d, k, a, axes) for k, (a, axes) in images.items()
        }
        (d / "DATA.md").write_bytes(CREDITS.read_bytes())
        write_json(d / "map.json", meta)
        destination(out)
        d.rename(out)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("segment", nargs="?")
    p.add_argument(
        "row", nargs="?", type=int, help="Global upper-left row (zero-based)"
    )
    p.add_argument(
        "column", nargs="?", type=int, help="Global upper-left column (zero-based)"
    )
    p.add_argument("out", nargs="?", type=Path, help="New output directory")
    group = p.add_mutually_exclusive_group(required=True)
    for mode, help_text in [
        ("list", "List canvases and published origins"),
        ("check", "Inspect geometry and required CT chunks offline, without exporting"),
        ("published", "Use a released stack and score entirely offline"),
        ("cache-only", "Render from local SCROLL_CACHE only"),
        ("fetch", "Fetch missing CT ranges from the open data server"),
    ]:
        group.add_argument(
            "--" + mode, dest="mode", action="store_const", const=mode, help=help_text
        )
    p.add_argument(
        "--checkpoint", type=Path, help="Optional pinned 9 µm model for a new render"
    )
    p.add_argument(
        "--python", type=Path, help="Path to Python in the CPU model environment"
    )
    a = p.parse_args()
    try:
        if a.mode == "list":
            require(
                a.segment is None and a.checkpoint is None and a.python is None,
                "Use --list alone",
            )
            list_sites()
            return
        require(a.column is not None, "Provide SEGMENT ROW COLUMN. See --list.")
        result = extract(
            a.segment,
            (a.row, a.column),
            a.out,
            a.mode,
            checkpoint=a.checkpoint,
            python=a.python,
        )
        if a.mode == "check":
            print(json.dumps(result, indent=2, allow_nan=False))
        else:
            print(f"Wrote {a.out} with {', '.join(result['files'])}. {EDGE}")
    except subprocess.CalledProcessError:
        p.error(
            "CPU inference failed. Check --python and the environment in CROSS_MODEL.md."
        )
    except (OSError, ValueError, BadZipFile, KeyError, RuntimeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
