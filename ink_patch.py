"""Export 26 matched CT planes, surface XYZ and optional native detector logits.

A pooled row and column select the first 64-square detector input window.
The returned origin is aligned to the global detector grid. A block never
moves to avoid a hole, and no predicted cell is interpolated for output.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

import cross_bundle
import replica_bundle
from earlier_grid import (
    CASES,
    CT_NM,
    DEPTH,
    PITCH_NM,
    POOLED_NM,
    ROOT,
    SIDE,
    STEP,
    VIEWS,
    block_index,
    grid,
    local,
    rays,
    registration,
    scan,
)
from earlier_predict import digest
from ink_split import read
from pooled_grid import read_surface, sample_xyz

HERE = Path(__file__).resolve().parent


def released(case):
    mod = cross_bundle if case == "w016" else replica_bundle
    with TemporaryDirectory() as d:
        path = mod.unpack(mod.ZIP, Path(d) / mod.GRID_NAME)
        g, _, _ = read_surface(case, path)
    return g


def request(case, point, shape):
    canvas = read(ROOT.parent / CASES[case] / "grid.json")["canvas_rc"]
    point = np.asarray(point)
    shape = np.asarray(shape)
    if (
        point.shape != (2,)
        or point.dtype.kind not in "iu"
        or (point < 0).any()
        or (point >= canvas).any()
    ):
        raise ValueError("Use a pooled annotation coordinate inside the canvas")
    if (
        shape.shape != (2,)
        or shape.dtype.kind not in "iu"
        or (shape < 1).any()
        or (shape > 12).any()
    ):
        raise ValueError("Request 1 to 12 blocks along each axis")
    first = block_index(point)
    end = (first + shape) * SIDE
    if np.any(end * PITCH_NM > np.array(canvas) * POOLED_NM):
        raise ValueError("Requested area extends past the canvas")
    return first, [tuple(map(int, first + np.array(ij))) for ij in np.ndindex(*shape)]


def prediction_indices(case, blocks):
    plan = read(ROOT / (case + "-plan.json"))
    lookup = {tuple(r["block"]): i for i, r in enumerate(plan["eligible"])}
    if not all(b in lookup for b in blocks):
        raise ValueError(
            "No saved scores for this area. Omit --published or supply --checkpoint."
        )
    return [lookup[b] for b in blocks]


def published(case, view, blocks, x):
    ids = prediction_indices(case, blocks)
    pins = read(ROOT / (case + "-blocks.json"))[view]
    if any(digest(t) != pins[i] for i, t in zip(ids, x, strict=True)):
        raise ValueError("CT does not match the recorded detector input")
    hashes = read(ROOT / (case + "-scores.json"))
    with np.load(ROOT / (case + "-scores.npz"), allow_pickle=False) as data:
        rc, scores = data["block"], data[view]
        if (
            digest(rc) != hashes["block"]
            or digest(scores) != hashes[view]
            or not np.array_equal(rc[ids], blocks)
        ):
            raise ValueError("Different score archive or block coordinates")
        return scores[ids]


def assemble(array, shape):
    """Join non-overlapping windows with optional leading depth or channel axes."""
    h, w = shape
    n, *lead, ny, nx = array.shape
    if n != h * w:
        raise ValueError("Incomplete tile rectangle")
    tiled = array.reshape(h, w, *lead, ny, nx)
    return tiled.transpose(*range(2, len(lead) + 2), 0, -2, 1, -1).reshape(
        *lead, h * ny, w * nx
    )


def infer(x, checkpoint, python):
    if python is None:
        from earlier_predict import predict

        return predict(x, checkpoint)
    with TemporaryDirectory() as d:
        inp = Path(d) / "input.npy"
        out = Path(d) / "scores.npy"
        np.save(inp, x, allow_pickle=False)
        subprocess.run(
            [
                str(python),
                "-B",
                str(HERE / "ink_patch_cpu.py"),
                str(inp),
                str(checkpoint),
                str(out),
            ],
            check=True,
        )
        return np.load(out, allow_pickle=False)


def save(out, name, a, axes):
    path = out / (name + ".tif")
    with path.open("xb") as f:
        tifffile.imwrite(f, a, photometric="minisblack", metadata={"axes": axes})
    if not np.array_equal(tifffile.imread(path), a):
        raise ValueError("Output TIFF failed readback")
    return {
        "shape": list(a.shape),
        "dtype": a.dtype.name,
        "axes": axes,
        "array_sha256": digest(a),
    }


def export(
    case,
    point,
    output,
    shape=(1, 1),
    view="smooth",
    use_published=False,
    checkpoint=None,
    python=None,
):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a new output directory")
    if (
        view not in VIEWS
        or (use_published and checkpoint is not None)
        or (python is not None and checkpoint is None)
    ):
        raise ValueError("Incompatible view or prediction arguments")
    first, blocks = request(case, point, shape)
    if use_published:
        prediction_indices(case, blocks)
    direct = view in ("smooth", "opposite")
    g = released(case) if direct else grid(case)
    frames = []
    for b in blocks:
        f = local(g, b, case, "previous" if direct else view)
        if f is None:
            raise ValueError(
                f"Unsupported model window at {b}. Try a smaller rectangle or another point."
            )
        frames.append(f)
    vol = scan(case, view)
    mask = np.ones((64, 64), dtype=bool)
    x = np.stack([sample_xyz(vol, rays(f, view), mask) for f in frames])
    xyz = assemble(
        np.stack([np.moveaxis(f[0], -1, 0) for f in frames]).astype("<f4"), shape
    )
    scores = None
    if use_published:
        scores = published(case, view, blocks, x)
    elif checkpoint is not None:
        scores = infer(x, checkpoint, python)
    if scores is not None and (
        scores.dtype != np.float32
        or scores.shape != (len(blocks), 4, 4)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid logits")
    reg = registration(case)
    idx = block_index(point, 1) - SIDE * first
    volume = reg["old_id" if view == "previous" else "new_id"]
    data = {
        "case": case,
        "sample": reg["sample"],
        "volume": volume,
        "view": view,
        "annotation_point_rc": list(map(int, point)),
        "first_model_block_rc": first.tolist(),
        "block_shape_rc": list(map(int, shape)),
        "point_in_stack_rc": idx.tolist(),
        "point_in_scores_rc": (idx // STEP).tolist(),
        "nearest_sample_xyz_voxels": xyz[:, idx[0], idx[1]].tolist(),
        "pooled_origin_edge_rc": (first * (SIDE * PITCH_NM / POOLED_NM)).tolist(),
        "nominal_pitch_nm": {
            "input": PITCH_NM,
            "pooled": POOLED_NM,
            "score": STEP * PITCH_NM,
            "volume": CT_NM,
        },
        "plane_offsets_voxels": (DEPTH * (-1 if view == "opposite" else 1)).tolist(),
        "surface_plane": 15,
        "score_source": "published"
        if use_published
        else "local"
        if scores is not None
        else None,
        "source": "Vesuvius Challenge CT and segmentation contributors. Derived CT and geometry CC BY-NC 4.0. See DATA.md.",
        "detector": "Youssef Nader, ScrollPrize GP Scroll 1. Native 4 by 4 logits per window. No interpolation."
        if scores is not None
        else None,
        "arrays": {},
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        out = Path(tmp) / "patch"
        out.mkdir()
        data["arrays"]["stack"] = save(out, "stack", assemble(x, shape), "ZYX")
        data["arrays"]["xyz"] = save(out, "xyz", xyz, "CYX")
        if scores is not None:
            data["arrays"]["logits"] = save(
                out, "logits", assemble(scores, shape), "YX"
            )
        (out / "patch.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
        (out / "DATA.md").write_bytes((HERE / "DATA.md").read_bytes())
        out.rename(output)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=CASES)
    p.add_argument("row", type=int)
    p.add_argument("column", type=int)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--blocks", metavar=("ROWS", "COLS"), nargs=2, type=int, default=[1, 1]
    )
    p.add_argument("--view", choices=VIEWS, default="smooth")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--published",
        action="store_true",
        help="Read bundled logits after checking every input",
    )
    mode.add_argument(
        "--checkpoint", type=Path, help="Run the pinned detector on the sampled blocks"
    )
    p.add_argument(
        "--python",
        type=Path,
        help="Python executable in a separate PyTorch environment",
    )
    a = p.parse_args()
    try:
        meta = export(
            a.case,
            (a.row, a.column),
            a.output,
            tuple(a.blocks),
            a.view,
            a.published,
            a.checkpoint,
            a.python,
        )
    except subprocess.CalledProcessError as e:
        p.error(
            f"Detector worker failed (exit {e.returncode}). "
            "Check --python, the checkpoint and the PyTorch installation."
        )
    except (ValueError, OSError, ImportError) as e:
        p.error(str(e))
    print(
        meta["sample"],
        meta["volume"],
        "window",
        meta["first_model_block_rc"],
        "local pixel",
        meta["point_in_stack_rc"],
        "output cell",
        meta["point_in_scores_rc"],
    )
