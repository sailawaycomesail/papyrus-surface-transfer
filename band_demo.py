# SPDX-License-Identifier: MIT
"""Run a source-preserving, offline dropout demonstration on a PHerc0841 crop."""

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

from band_guard import build, require, save, sha
from band_view import build as viewer

HERE = Path(__file__).resolve().parent


def demonstration(output):
    source = HERE / "results/bands/example"
    spec = json.loads((source / "report.json").read_bytes())
    a = tifffile.imread(source / "restored.tif", maxworkers=1)
    require(
        a.dtype == np.uint8
        and a.shape == (216, 128, 128)
        and sha(a) == spec["sha256"]["source"],
        "Expected the PHerc0841 donor",
    )
    subset = a.copy()
    subset[60:156] = 0
    arrays, report = build(
        subset,
        a,
        start=12849,
        stop=12945,
        origin=[12789, 3088, 3833],
        pitch=9.366,
        name=spec["name"],
        credit=spec["credit"],
        simulated=True,
    )
    require(
        np.array_equal(arrays["restored"], a) and report == spec,
        "Demonstration mismatch",
    )
    save(output, arrays, report, True)
    with (output / "review.html").open("xb") as f:
        f.write(viewer(output))
    print(f"96 simulated slices checked. Open {output / 'review.html'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="New local directory")
    demonstration(p.parse_args().out)
