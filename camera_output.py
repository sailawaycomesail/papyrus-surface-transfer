# SPDX-License-Identifier: MIT
"""Export the verified paired detector run to float TIFFs and browser NPY inputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tifffile

import camera_compare
import camera_predict

ORDERS = ("forward", "reverse")
VIEWS = ("", "_turn", "_paired")


def write_map(path, arr):
    """Publish no result unless the decoded shape, dtype and all samples agree."""

    def encode(f):
        if path.suffix == ".npy":
            np.save(f, arr, allow_pickle=False)
        else:
            # tifffile uses the file name to determine its writer. Serialize to
            # a memory buffer so that it never reopens a staged file by name.
            from io import BytesIO

            stream = BytesIO()
            tifffile.imwrite(
                stream, arr, photometric="minisblack", metadata=None, software=False
            )
            f.write(stream.getbuffer())

    camera_predict.publish(path, encode)
    decoded = (
        np.load(path, allow_pickle=False)
        if path.suffix == ".npy"
        else tifffile.imread(path)
    )
    if decoded.dtype != arr.dtype or not np.array_equal(decoded, arr, equal_nan=True):
        raise ValueError(f"Export mismatch in {path.name}")
    return camera_predict.digest(arr)


def upstream(arrays, folder, valid):
    """Avoid upstream casting warnings only after proving its whole sampled canvas is covered."""
    ok = arrays["valid"]
    if valid.dtype != bool or valid.shape != ok.shape or np.any(valid & ~ok):
        raise ValueError("The upstream valid region is not fully covered.")
    folder.mkdir()
    receipt = {}
    for name in ORDERS:
        raw = arrays[name]
        a = np.where(ok, raw, np.float32(0))
        if not np.array_equal(a[valid], raw[valid]):
            raise ValueError("A scored pixel changed.")
        receipt[name + ".npy"] = write_map(folder / (name + ".npy"), a)
    return receipt


def save(arrays, folder):
    """Keep NaNs in research files, explicit 0/1 mask and contribution count."""
    folder.mkdir()
    output = {}

    def emit(n, x):
        output[n] = write_map(folder / n, x)

    emit("valid.tif", arrays["valid"].astype(np.uint8))
    emit("coverage.tif", arrays["count"])
    for order in ORDERS:
        for suffix in VIEWS:
            name = order + suffix
            emit(name + ".tif", arrays[name])
            if suffix != "_turn":
                emit(name + ".npy", arrays[name])
        emit(
            order + "_disagreement.tif", np.abs(arrays[order] - arrays[order + "_turn"])
        )
    return output


def run(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path)
    p.add_argument("out", type=Path, help="New folder for local results.")
    p.add_argument(
        "--upstream",
        type=Path,
        metavar="MASKS",
        help="Instead export two unturned NPY files for the original score_map.py.",
    )
    args = p.parse_args(argv)
    arrays = camera_predict.verify(args.predictions)
    if args.upstream is None:
        outputs = save(arrays, args.out)
        scope = "Float probabilities. Missing pixels are NaN. Disagreement is not calibrated uncertainty."
    else:
        valid = camera_compare.reference(args.upstream)[2]
        outputs = upstream(arrays, args.out, valid)
        scope = "For the pinned upstream scorer only. Zeros fill missing values exclusively outside its valid region."
    receipt = {
        "segment": camera_compare.REFERENCE["segment"],
        "stride": camera_predict.stride_of(arrays),
        "checkpoint": camera_predict.WEIGHTS,
        "scope": scope,
        "credit": "Vesuvius Challenge and contributors. CT and derivatives CC BY-NC 4.0.",
        "order": "forward follows stored depth. reverse reverses depth. turn is a restored 180 degree spatial pass.",
        "sha256_decoded": outputs,
    }
    with (args.out / "files.json").open("x", encoding="utf-8") as f:
        f.write(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    try:
        print(json.dumps(run(), sort_keys=True, indent=2))
    except (ValueError, OSError, EOFError) as e:
        sys.exit(f"Could not export detector maps: {e}")
