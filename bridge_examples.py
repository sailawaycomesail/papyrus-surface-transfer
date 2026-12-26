"""Replay both native interpolators, two stack signs and the centered control."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from io import BytesIO
from pathlib import Path

import numpy as np

from bridge_volume import (
    CASES,
    COMMIT,
    DEPTH,
    MODES,
    SELECT,
    STEP,
    collect,
    digest,
    load,
    read,
    require,
)

ROOT = Path(__file__).resolve().parent / "results" / "bridge"


def run(binary, cases, directory):
    directory.mkdir(parents=True)
    for site in CASES:
        folder = cases / site
        m, _, _ = load(folder)
        for mode in MODES:
            for which in ("flipped", "unflipped", "centered"):
                number, step = (21, STEP * 4) if which == "centered" else (82, STEP)
                args = [
                    binary,
                    folder / "crop.zarr/0",
                    folder / "surface.tifxyz",
                    *map(str, m["local_rc"]),
                    "128",
                    "128",
                    mode,
                    str(number),
                    str(step),
                    "keep" if which == "unflipped" else "flip",
                    directory / f"{site}-{mode}-{which}",
                ]
                subprocess.run(args, check=True, timeout=120)


def evaluate(cases, directory, dest):
    if dest is not None:
        (dest / "view-data").mkdir(parents=True)
    selected = ((np.arange(82) - 40.5) * float(np.float32(STEP))).astype("<f4")[SELECT]
    report = {
        "villa": COMMIT,
        "indices": SELECT.tolist(),
        "step": STEP,
        "max_depth_error_voxels": float(abs(DEPTH - selected).max()),
        "examples": {},
    }
    for site in CASES:
        for mode in MODES:
            name = site + "-" + mode
            arrays, scores = collect(cases / site, directory, mode)
            for key in ("flipped", "unflipped", "centered"):
                q = scores[key]
                require(
                    q["max_float_error"] < 0.01 and q["max_byte_error"] <= 1,
                    "Native sampler differs from independent calculation",
                )
            require(scores["flipped"]["max_to_target"] <= 1, "Depth convention differs")
            record = {
                "scores": scores,
                "sha256": {k: digest(v) for k, v in arrays.items()},
            }
            report["examples"][name] = record
            fn = Path("view-data") / (name + ".npz")
            if dest is None:
                with np.load(ROOT / fn, allow_pickle=False) as f:
                    require(
                        set(f.files) == set(arrays)
                        and all(
                            f[k].dtype == v.dtype and np.array_equal(f[k], v)
                            for k, v in arrays.items()
                        ),
                        "View data differ for " + name,
                    )
            else:
                stream = BytesIO()
                np.savez_compressed(stream, **arrays)
                (dest / fn).write_bytes(stream.getvalue())
            print(
                name,
                *(
                    round(scores[k]["reference_corr"], 6)
                    for k in ("unflipped", "flipped", "centered")
                ),
                scores["flipped"]["changed_to_target"],
                flush=True,
            )
    if dest is None:
        require(report == read(ROOT / "native.json"), "Native receipt changed")
    else:
        (dest / "native.json").write_bytes(
            (
                json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
            ).encode()
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", type=Path, help="Parent of unpacked A, B and C examples")
    p.add_argument(
        "directory",
        type=Path,
        help="New native output directory, or existing results with --reuse",
    )
    p.add_argument("--binary", type=Path, default=os.getenv("BRIDGE_VILLA_BINARY"))
    p.add_argument("--reuse", action="store_true")
    p.add_argument(
        "--out",
        type=Path,
        help="Write into a new location instead of comparing with the release",
    )
    args = p.parse_args()
    if not args.reuse:
        if not args.binary:
            p.error("Use --binary or set BRIDGE_VILLA_BINARY")
        run(args.binary.resolve(), args.cases, args.directory)
    evaluate(args.cases, args.directory, args.out)
