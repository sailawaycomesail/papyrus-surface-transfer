"""Compare the pinned official renderer and native vc_reader on all example pages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bridge_cli import render
from bridge_volume import (
    CASES,
    COMMIT,
    MODES,
    SELECT,
    STEP,
    digest,
    load,
    native,
    read,
    require,
    rounded,
)

ROOT = Path(__file__).resolve().parent / "results" / "bridge"


def check(cases, binary, runs, dest):
    dest.mkdir(parents=True)
    out = {"villa": COMMIT, "comparisons": {}}
    for site in CASES:
        case = cases / site
        meta, _, _ = load(case)
        for mode in MODES:
            flip = None
            for which in ("flipped", "unflipped", "centered"):
                key = f"{site}-{mode}-{which}"
                layers, step = (21, 4 * STEP) if which == "centered" else (82, STEP)
                actual = render(
                    binary,
                    case / "crop.zarr",
                    case / "surface.tifxyz",
                    meta["local_rc"],
                    meta["shape_rc"],
                    mode,
                    layers,
                    step,
                    which != "unflipped",
                    dest / key,
                )
                _, _, _, data = native(runs / key, meta, mode, which)
                target = rounded(data)
                error = abs(actual.astype(np.int32) - target)
                require(
                    actual.dtype == target.dtype and error.max() == 0,
                    "CLI and library differ for " + key,
                )
                if which == "flipped":
                    flip = actual
                if which == "unflipped":
                    require(np.array_equal(flip, actual[::-1]), "Reversal mismatch")
                with np.load(
                    ROOT / "view-data" / f"{site}-{mode}.npz", allow_pickle=False
                ) as f:
                    require(
                        np.array_equal(
                            f[which], actual if layers == 21 else actual[SELECT]
                        ),
                        "Viewer mismatch",
                    )
                out["comparisons"][key] = {
                    "sha256": digest(actual),
                    "pages": layers,
                    "samples": actual.size,
                    "changed": int(np.count_nonzero(error)),
                }
                print(key, layers, actual.size, "verified", flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", type=Path)
    p.add_argument("runs", type=Path, help="Outputs of bridge_examples.py")
    p.add_argument(
        "directory", type=Path, help="New output folder for the official CLI"
    )
    p.add_argument("--cli", type=Path, required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    result = check(a.cases, a.cli.resolve(), a.runs, a.directory)
    if a.out:
        with a.out.open("x") as f:
            print(json.dumps(result, sort_keys=True, indent=2), file=f)
    else:
        require(result == read(ROOT / "cli.json"), "CLI receipt changed")
