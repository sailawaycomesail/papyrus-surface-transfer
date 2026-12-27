# SPDX-License-Identifier: MIT
"""Render a local, full-frame comparison from two verified runs and the registered masks."""

from __future__ import annotations

import argparse
import json
from base64 import b64encode
from pathlib import Path

import numpy as np

import camera_compare as cc
import camera_predict as predict

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "camera_gallery.html.in"
SIDE = 10


def blocks(array, width=SIDE):
    h, w = array.shape
    if h % width or w % width:
        raise ValueError("Incomplete reduction block.")
    return array.reshape(h // width, width, w // width, width).sum(
        axis=(1, 3), dtype=np.float64
    )


def compact(a):
    return b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def density(scores, valid, counts):
    if not np.array_equal(np.isfinite(scores), valid):
        raise ValueError("Unexpected score footprint.")
    sums = blocks(np.where(valid, scores, 0))
    mean = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    return compact(np.rint(mean * 10000).astype("<u2"))


def render(labels, first, second):
    ink, clean, valid = cc.reference(labels)
    maps = {128: predict.verify(first), 64: predict.verify(second)}
    if not all(predict.stride_of(m) == s for s, m in maps.items()):
        raise ValueError("Expected the 128 run followed by the 64 run.")
    support = maps[128]["valid"]
    if np.any(valid & ~support) or not np.array_equal(support, maps[64]["valid"]):
        raise ValueError("The runs must cover the same registered canvas.")
    counts = blocks(support)
    panels = {}
    for s, m in maps.items():
        for field in ("forward", "reverse", "forward_turn", "forward_paired"):
            if field != "forward" and s == 128 and field != "reverse":
                continue
            key = f"{s}-{field}"
            a = m[field]
            panels[key] = {
                "data": density(a, support, counts),
                "metrics": cc.rank(a[ink], a[clean]),
            }
    data = {
        "ink": compact(blocks(ink).astype("u1")),
        "paper": compact(blocks(clean).astype("u1")),
        "valid": compact(counts.astype("u1")),
        "panels": panels,
    }
    text = TEMPLATE.read_text(encoding="utf-8")
    if text.count("@@DATA@@") != 1:
        raise ValueError("Unexpected template.")
    return text.replace(
        "@@DATA@@",
        json.dumps(data, separators=(",", ":"), sort_keys=True, allow_nan=False),
    ).encode("utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["reference", "stride128", "stride64", "output"]:
        p.add_argument(name, type=Path)
    args = p.parse_args()
    page = render(args.reference, args.stride128, args.stride64)
    with args.output.open("xb") as f:
        f.write(page)
    print(cc.sha(page), len(page))
