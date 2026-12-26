# SPDX-License-Identifier: MIT
"""Replay one PHerc1667 w023 crop with the pinned detector. No marks or network."""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
import json
import os
import time

import numpy as np

from continuous_blend import encode, merge, windows
from fragment_source import check, sha
from sweep_views import views

ROOT = Path(__file__).resolve().parent / "results/clearance/w023"
INPUT = "da2f5cae749f20479100c3a1a59e6875d068e8931e0b2e36df5dc2db2e32f27b"
SHAPE = (21, 1152, 1408)
PARENT = (10465, 25590)
CROP = (6656, 9216)
ROI = (128, 128, 896, 1152)
TOP = (6784, 9344)
SIZE = ROI[2:]
MODES = ("mirror", "diagonal", "weave", "full", "single")
COST = {"single": 285, "full": 2280, "diagonal": 1140, "mirror": 1140, "weave": 1140}


def pinned(path, expected):
    data = path.read_bytes()
    check(sha(data) == expected, "Changed input " + path.name)
    return data


def source():
    return json.loads(pinned(ROOT / "input.json", INPUT))


def plan(ct):
    """Validate the CT in local coordinates and its placement on the parent grid."""
    ref = source()
    check(
        isinstance(ct, np.ndarray)
        and not np.ma.isMaskedArray(ct)
        and ct.dtype == np.uint8
        and ct.shape == SHAPE
        and sha(ct) == ref["ct"],
        "Use the verified 21-plane w023 input",
    )
    v = ct[2:19].any(0)
    rows = windows(SHAPE[1:], ROI[:2], SIZE)
    placed = [(CROP[0] + r, CROP[1] + c) for r, c in rows]
    check(
        placed == windows(PARENT, TOP, SIZE)
        and len(rows) == 285
        and [list(pt) for pt in rows] == ref["coords"]
        and list(ROI) == ref["roi"]
        and list(CROP) == ref["origin"]
        and sha(v) == ref["signal"]
        and all(v[r : r + 128, c : c + 128].any() for r, c in rows)
        and v[128:-128, 128:-128].all(),
        "Different lattice or signal",
    )
    return rows


def render(probability, rows, taper):
    """Pool aligned view probabilities before overlapping windows are combined."""
    check(
        isinstance(probability, np.ndarray)
        and not np.ma.isMaskedArray(probability)
        and probability.shape == (285, 8, 128, 128)
        and probability.dtype == np.float32
        and np.all((probability >= 0) & (probability <= 1))
        and list(rows) == windows(SHAPE[1:], ROI[:2], SIZE),
        "Invalid probability array or window order",
    )
    mask = np.ones(SIZE, bool)
    data = {"valid": mask}
    for name in MODES:
        # Compute checkerboard parity before subtracting the image crop origin.
        ids = [views(name, (r + CROP[0]) // 64, (c + CROP[1]) // 64) for r, c in rows]
        check(sum(map(len, ids)) == COST[name], "Wrong number of view evaluations")
        scores = np.stack(
            [
                tile[list(subset)].mean(0, dtype=np.float32)
                for tile, subset in zip(probability, ids, strict=True)
            ]
        )
        merged = merge(ROI[:2], mask, rows, scores, taper)
        check(np.all(merged["count"] == 4), "Incomplete window coverage")
        data[name] = merged["score"]
        data[name + "_byte"] = merged["uint8"]
    return data


def validate_maps(data):
    check(
        set(data) == {"valid", *MODES, *(m + "_byte" for m in MODES)},
        "Unexpected array names",
    )
    mask = data["valid"]
    check(
        mask.shape == SIZE
        and mask.dtype == bool
        and not np.ma.isMaskedArray(mask)
        and np.all(mask),
        "Use the complete original ROI",
    )
    for name in MODES:
        score, display = data[name], data[name + "_byte"]
        check(
            not np.ma.isMaskedArray(score)
            and not np.ma.isMaskedArray(display)
            and score.shape == SIZE
            and score.dtype == np.float32
            and np.all((score >= 0) & (score <= 1))
            and display.dtype == np.uint8
            and np.array_equal(encode(score), display),
            "Invalid value, shape or byte conversion for " + name,
        )


def predict(ct, detector, batch_size, delay=0.0):
    from continuous_cpu import hann, sigmoid

    check(
        type(batch_size) is int and batch_size in (1, 2, 4),
        "Choose a batch of 1, 2 or 4",
    )
    check(0 <= delay <= 60, "Expected a delay between 0 and 60 seconds")
    rows = plan(ct)
    logits = np.empty((len(rows), 8, 128, 128), np.float32)
    for i in range(0, len(rows), batch_size):
        group = rows[i : i + batch_size]
        x = np.stack([ct[:, r : r + 128, c : c + 128] for r, c in group])
        batch = detector.logits(x)
        check(
            batch.shape == (len(group), 8, 128, 128)
            and batch.dtype == np.float32
            and np.isfinite(batch).all(),
            "Unexpected detector output",
        )
        logits[i : i + len(group)] = batch
        if delay:
            time.sleep(delay)
        if i % 32 == 0 or i + len(group) == len(rows):
            print(f"Completed {i + len(group)} of {len(rows)} windows", flush=True)
    probability = sigmoid(logits)
    taper = hann()
    info = {
        "logits": sha(logits),
        "probabilities": sha(probability),
        "taper": sha(taper),
    }
    del logits
    data = render(probability, rows, taper)
    validate_maps(data)
    info["results"] = {
        m: {
            "evaluations": COST[m],
            "bytes": sha(data[m + "_byte"]),
            "float": sha(data[m]),
        }
        for m in MODES
    }
    return data, info


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--ct",
        type=Path,
        required=True,
        help="Pinned 21-plane .npy from w023_source.py",
    )
    cli.add_argument("--out", type=Path, required=True, help="New map archive (.npz)")
    cli.add_argument(
        "--checkpoint", type=Path, default=os.environ.get("INK_REFERENCE_CHECKPOINT")
    )
    cli.add_argument("--batch-size", type=int, choices=(1, 2, 4), default=1)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Seconds to pause after each model batch",
    )
    args = cli.parse_args()
    if args.out.exists() or args.out.is_symlink() or not args.out.parent.is_dir():
        cli.error("Supply a new file under an existing directory")
    if args.checkpoint is None or not args.checkpoint.is_file():
        cli.error("Set INK_REFERENCE_CHECKPOINT or give a local --checkpoint")
    if not 0 <= args.delay <= 60:
        cli.error("Expected a delay between 0 and 60 seconds")
    ct = np.load(args.ct, allow_pickle=False, mmap_mode="r")
    plan(ct)
    from ink_orient import Detector

    model = Detector(args.checkpoint, device=args.device, batch_size=args.batch_size)
    data, info = predict(ct, model, args.batch_size, args.delay)
    buf = BytesIO()
    np.savez_compressed(buf, **data)
    with args.out.open("xb") as f:
        f.write(buf.getbuffer())
    print(json.dumps(info, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
