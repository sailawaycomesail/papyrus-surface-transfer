"""Export spatially registered ink maps, CT surface, coverage and XYZ lookup.

Request any supported rectangle in the original pooled UV canvas. The default
live algorithm uses the 128-square hybrid on a 64-pixel global stride with
Hann blending. A published subregion can be extracted entirely offline.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from continuous_blend import encode, pair, region
from continuous_region import (
    CASES,
    DEPTH,
    HERE,
    ROOT,
    canvas,
    digest,
    geometry,
    load,
    maps,
    prepare,
    read,
    released,
    run_cpu,
)
from continuous_view import KEYS, build, check_arrays

WEIGHTS = "e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab"


def request(case, origin, shape):
    if case not in CASES:
        raise ValueError("Unknown surface")
    rc, hw = pair(origin), pair(shape, 1)
    if max(hw) > 1024 or any(
        i + n > m for i, n, m in zip(rc, hw, canvas(case), strict=True)
    ):
        raise ValueError(
            "Choose a rectangle up to 1024 by 1024 inside the pooled canvas"
        )
    return rc, hw


def published(case, origin, shape):
    for row in read(ROOT / "index.json"):
        start = row["origin_rc"]
        if row["case"] != case or not all(
            o <= r and r + n <= o + w
            for o, w, r, n in zip(start, row["shape_rc"], origin, shape, strict=True)
        ):
            continue
        key = row["id"]
        report = read(ROOT / "reports.json")[key]
        path = ROOT / (key + ".npz")
        if (
            path.parent != ROOT
            or sha256(path.read_bytes()).hexdigest() != row["sha256"]
        ):
            raise ValueError("Published map digest mismatch")
        with np.load(path, allow_pickle=False) as f:
            data = dict(f)
        check_arrays(data, row["shape_rc"])
        # All five interiors have four positive-weight contributions at every pixel.
        data["count"] = np.full(row["shape_rc"], 4, "u1")
        data["uint8"] = encode(data["blended"])
        xyz, _, valid = geometry(released(case), start, row["shape_rc"])
        data["xyz"] = xyz.transpose(2, 0, 1).astype("<f4")
        if not valid.all() or any(
            digest(a) != report["outputs"][k] for k, a in data.items()
        ):
            raise ValueError("Published CT, score or geometry version mismatch")
        area = region(start, origin, shape)
        return {k: a[(..., *area)] for k, a in data.items()}, key
    raise ValueError(
        "The rectangle must fit inside one published map. See CONTINUOUS.md or run with --checkpoint."
    )


def write_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False), file=f)


def save(folder, key, a, axes):
    path = folder / (key + ".tif")
    # Write one physical TIFF page per plane, even for a single requested column.
    with path.open("xb") as f, tifffile.TiffWriter(f) as writer:
        for plane in a if a.ndim == 3 else (a,):
            writer.write(
                plane,
                contiguous=True,
                photometric="minisblack",
                metadata={"axes": axes},
            )
    with tifffile.TiffFile(path) as f:
        if len(f.pages) != (len(a) if a.ndim == 3 else 1) or any(
            page.shape != a.shape[-2:] for page in f.pages
        ):
            raise ValueError("Unexpected page dimensions for " + key)
    copy = tifffile.imread(path)
    if copy.dtype != a.dtype or copy.shape != a.shape or digest(copy) != digest(a):
        raise ValueError("Failed TIFF verification for " + key)
    return {
        "shape": list(a.shape),
        "dtype": a.dtype.name,
        "axes": axes,
        "array_sha256": digest(a),
    }


def review(out, case, origin, shape, data):
    # Display both predictions on their intersection. Retain the full blend in TIFF.
    common = data["support"] & np.isfinite(data["isolated"])
    values = {k: data[k] for k in sorted(KEYS)}
    values["support"] = common
    for k in ("isolated", "blended", "spread"):
        values[k] = np.where(common, values[k], np.float32(np.nan))
    check_arrays(values, shape)
    with TemporaryDirectory() as d:
        folder = Path(d)
        p = folder / "local.npz"
        with p.open("xb") as f:
            np.savez(f, **values)
        write_json(
            folder / "index.json",
            [
                {
                    "id": "local",
                    "group": "local",
                    "case": case,
                    "origin_rc": list(origin),
                    "shape_rc": list(shape),
                    "sha256": sha256(p.read_bytes()).hexdigest(),
                }
            ],
        )
        (out / "review.html").write_bytes(build(folder))
    return int(common.sum())


def extract(
    case,
    origin,
    shape,
    destination,
    *,
    saved=False,
    checkpoint=None,
    python=None,
    workers=2,
    context=False,
    d4=False,
):
    origin, shape = request(case, origin, shape)
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Use a new output directory")
    if saved == (checkpoint is not None) or (
        saved and (python is not None or context or d4)
    ):
        raise ValueError(
            "Choose --published alone or a local checkpoint with optional CPU settings"
        )
    if not saved:
        path = Path(checkpoint)
        if (
            path.stat().st_size != 138360039
            or sha256(path.read_bytes()).hexdigest() != WEIGHTS
        ):
            raise ValueError(
                "Wrong checkpoint. See CROSS_MODEL.md for the pinned download"
            )
    _, sample, ident = CASES[case]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        work = Path(staging) / "render"
        out = Path(staging) / "export"
        out.mkdir()
        files = {}
        if saved:
            data, source = published(case, origin, shape)
            info = {"mode": "published", "source_field": source}
        else:
            receipt = prepare(case, origin, shape, work, workers)
            if d4:
                subprocess.run(
                    [
                        str(python or sys.executable),
                        "-B",
                        str(HERE / "continuous_symmetry.py"),
                        str(work),
                        str(checkpoint),
                    ],
                    check=True,
                )
            else:
                run_cpu(work, checkpoint, python)
            data = maps(case, origin, shape, work)
            info = {"mode": "local", "input": receipt}
            if context:
                files["context"] = save(out, "context", load(work, "stack"), "ZYX")
                files["context-support"] = save(
                    out,
                    "context-support",
                    load(work, "support").astype("u1") * 255,
                    "YX",
                )
                info["parent_window_origins_rc"] = load(work, "origins").tolist()
        support = data["support"]
        if not support.any():
            raise ValueError(
                "No prediction on the requested surface. Check CT coverage"
            )
        if not (
            np.array_equal(np.isfinite(data["blended"]), support)
            and np.array_equal(data["count"] > 0, support)
            and np.array_equal(encode(data["blended"]), data["uint8"])
        ):
            raise ValueError("Inconsistent model coverage")
        for filename, name in (
            ("ink", "uint8"),
            ("score", "blended"),
            ("spread", "spread"),
            ("coverage", "count"),
            ("isolated", "isolated"),
            ("surface", "ct"),
            ("xyz", "xyz"),
        ):
            files[filename] = save(
                out, filename, data[name], "CYX" if name == "xyz" else "YX"
            )
        files["support"] = save(out, "support", support.astype("u1") * 255, "YX")
        common = review(out, case, origin, shape, data)
        info.update(
            {
                "sample": sample,
                "volume": ident,
                "case": case,
                "origin_rc": list(origin),
                "shape_rc": list(shape),
                "detector": "ScrollPrize ink_9um hybrid seed 42 step 75000",
                "weights_sha256": WEIGHTS,
                "augmentation": "D4 mean logit" if d4 else "none",
                "window_px": 128,
                "stride_px": 64,
                "reduction": "weighted mean of sigmoid scores using a normalized symmetric Hann product floored at 0.001",
                "coordinates": "Rows and columns are zero-based. Add origin_rc to local row and column. xyz channels X, Y, Z use December volume voxels.",
                "nominal_pitch_um": {"pooled_uv": 9.596, "volume": 9.362},
                "ct_plane": 10,
                "ct_offsets_voxels": DEPTH.tolist(),
                "supported_pixels": int(support.sum()),
                "comparison_pixels": common,
                "conventions": [
                    "ink.tif truncates score times 255. Display zero includes missing data. Use support.tif, where 255 means available.",
                    "score.tif is uncalibrated. coverage.tif counts contributing windows. spread.tif is their weighted population standard deviation.",
                    "Surface shows CT plane 10 of 21. Zeros fill missing input rays. Float score maps mark unavailable predictions with NaN.",
                    "review.html compares only shared supported pixels. Isolated windows use a stride of 128 with edge extension.",
                    "Inspect sheet identity and CT coverage. A response cannot confirm writing.",
                ],
                "credits": "Vesuvius Challenge contributors, derived CT and geometry CC BY-NC 4.0. See DATA.md. Research software by OpenAI Codex agents.",
                "arrays": files,
            }
        )
        write_json(out / "map.json", info)
        (out / "DATA.md").write_bytes((HERE / "DATA.md").read_bytes())
        # A new destination is required. All outputs have passed local readback.
        if destination.exists() or destination.is_symlink():
            raise FileExistsError("Output appeared during export")
        out.rename(destination)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=CASES)
    p.add_argument("row", type=int)
    p.add_argument("column", type=int)
    p.add_argument("destination", type=Path)
    p.add_argument(
        "--size", nargs=2, type=int, default=(128, 128), metavar=("HEIGHT", "WIDTH")
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--published",
        action="store_true",
        help="Extract from a released map with no CT or detector download",
    )
    mode.add_argument(
        "--checkpoint", type=Path, help="Path to pinned 9 µm hybrid weights"
    )
    p.add_argument(
        "--python", type=Path, help="Python executable in the CPU PyTorch environment"
    )
    p.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    p.add_argument(
        "--context",
        action="store_true",
        help="Keep the exact padded 21-plane input and geometry mask",
    )
    p.add_argument(
        "--d4",
        action="store_true",
        help="Exploratory eightfold logit averaging, slower than the default",
    )
    a = p.parse_args()
    try:
        rec = extract(
            a.case,
            (a.row, a.column),
            a.size,
            a.destination,
            saved=a.published,
            checkpoint=a.checkpoint,
            python=a.python,
            workers=a.workers,
            context=a.context,
            d4=a.d4,
        )
    except subprocess.CalledProcessError as exc:
        p.error(
            f"CPU inference failed with exit {exc.returncode}. Check --python and the detector environment"
        )
    except (OSError, ImportError, ValueError) as exc:
        p.error(str(exc))
    print(
        rec["sample"],
        rec["volume"],
        rec["origin_rc"],
        rec["shape_rc"],
        rec["supported_pixels"],
        "supported pixels",
    )


if __name__ == "__main__":
    main()
