# SPDX-License-Identifier: MIT
"""Compare an ink_sweep result with the published Field C crop, offline."""

import argparse
from pathlib import Path

import numpy as np
import tifffile


def compare(expected, score, support, count):
    if any(x.shape != (128, 128) for x in (expected, score, support, count)):
        raise ValueError("Expected four 128-square fields")
    if not (
        expected.dtype == np.uint8
        and score.dtype == np.float32
        and np.all(support == 1)
        and np.all(count == 4)
        and np.all((score >= 0) & (score <= 1))
    ):
        raise ValueError("Different score range, data type, mask or context")
    encoded = (score * np.float32(255)).astype(np.uint8)
    diff = np.abs(encoded.astype(np.int16) - expected)
    return int(np.count_nonzero(diff)), int(np.max(diff))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=("mirror", "full"))
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    expected = tifffile.imread(Path(__file__).with_name(a.method + ".tif"))
    n, maximum = compare(
        expected,
        *(
            tifffile.imread(a.folder / (k + ".tif"))
            for k in ("score", "valid", "coverage")
        ),
    )
    print("Different byte values", n, "of 16384. Largest absolute change", maximum)
    if maximum > 1:
        raise SystemExit(
            "More than one gray level of change. Check stack, method, crop and software versions."
        )
