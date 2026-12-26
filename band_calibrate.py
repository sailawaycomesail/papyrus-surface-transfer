# SPDX-License-Identifier: MIT
"""Infer a unique clipped integer intensity map from aligned local NumPy arrays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _limits(raw, observed):
    """Collect exact source extrema by output code using bounded temporary storage."""
    for a, size in ((raw, 2), (observed, 1)):
        if (
            not isinstance(a, np.ndarray)
            or np.ma.isMaskedArray(a)
            or a.dtype.kind != "u"
            or a.dtype.itemsize != size
        ):
            raise ValueError("Expected unmasked uint16 source and uint8 observations")
    if raw.shape != observed.shape or not raw.ndim or not raw.size:
        raise ValueError("Arrays must have identical, nonempty shapes")
    small = np.full(256, 65536, dtype=np.int64)
    large = np.full(256, -1, dtype=np.int64)
    with np.nditer(
        [raw, observed],
        flags=["external_loop", "buffered"],
        op_flags=[["readonly"], ["readonly"]],
        order="C",
        buffersize=262144,
    ) as chunks:
        for src, code in chunks:
            np.minimum.at(small, code, src)
            np.maximum.at(large, code, src)
    # Code zero can represent missing data or a spatial mask. Never constrain it.
    used = np.flatnonzero(large[1:] >= 0) + 1
    if len(used) < 2:
        raise ValueError(
            "Insufficient evidence: need at least two positive output codes"
        )
    return used, small[used], large[used]


def fit(raw: np.ndarray, observed: np.ndarray) -> tuple[int, int]:
    """Return the unique integer (low, width) on all positive observed pixels.

    For paired uint16 x and uint8 y the model is
    y = floor(255 * clip(x - low, 0, width) / width).
    Require 0 <= low < low + width <= 65535. Observed 255 is saturated.
    Observed zero supplies no constraint. Raises ValueError if the data do
    not establish a unique pair in this particular family of mappings.
    """
    code, small, large = _limits(raw, observed)
    linear = code < 255
    answer = None
    # For each possible width D, intersect the integer intervals for low.
    # The strict inequality at the right edge of a bin becomes floor + 1.
    for first in range(1, 65536, 1024):
        widths = np.arange(first, min(first + 1024, 65536), dtype=np.int64)
        d = widths[:, None]
        high = (255 * small - d * code).min(axis=1) // 255
        high = np.minimum(high, 65535 - widths)
        low = (255 * large[linear] - d * (code[linear] + 1)).max(axis=1) // 255 + 1
        low = np.maximum(low, 0)
        ok = np.flatnonzero(low <= high)
        if not len(ok):
            continue
        k = ok[0]
        if answer is not None or len(ok) > 1 or low[k] < high[k]:
            raise ValueError("Ambiguous intensity map: multiple integer pairs fit")
        answer = int(low[k]), int(widths[k])
    if answer is None:
        raise ValueError(
            "Inconsistent evidence: no integer pair fits every positive observation"
        )
    return answer


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path, help="Local uint16 .npy source")
    cli.add_argument(
        "observed", type=Path, help="Aligned uint8 .npy array, zeros ignored"
    )
    cli.add_argument(
        "--out", type=Path, help="Save JSON to a new file instead of stdout"
    )
    args = cli.parse_args(argv)
    try:
        x, y = (
            np.load(p, mmap_mode="r", allow_pickle=False)
            for p in (args.raw, args.observed)
        )
        low, width = fit(x, y)
        text = json.dumps({"low": low, "width": width}, sort_keys=True)
        if args.out is None:
            print(text)
        else:
            with args.out.open("x", encoding="utf-8") as f:
                print(text, file=f)
    except (OSError, ValueError, EOFError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
