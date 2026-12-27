# SPDX-License-Identifier: MIT
"""Rebuild the paired depth and default-workflow comparisons without network access."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import camera_compare as cam
import camera_predict as predictor
from camera_output import ORDERS, VIEWS


def evaluate(maps, ink, paper, valid):
    support = maps["valid"]
    if np.any(valid & ~support):
        raise ValueError("A position in the registered valid region is unsupported.")

    def compare(a, b, details=False):
        return cam.compare(
            maps[a],
            maps[b],
            ink,
            paper,
            mask_a=support,
            mask_b=support,
            details=details,
        )

    names = ("unturned", "turn", "paired")
    order = {
        k: compare("forward" + suffix, "reverse" + suffix, details=(not suffix))
        for k, suffix in zip(names, VIEWS, strict=True)
    }
    paired = {
        k: compare(
            k,
            k + "_paired",
            details=(k == "forward" and predictor.stride_of(maps) == 64),
        )
        for k in ORDERS
    }
    return {
        "stride": predictor.stride_of(maps),
        "supported": int(support.sum()),
        "contributors": np.bincount(maps["count"].ravel()).tolist(),
        "decoded_arrays": {k: predictor.digest(maps[k]) for k in sorted(maps)},
        "reversed_minus_stored": order,
        "paired_minus_unturned": paired,
    }


def study(folder, sparse, dense=None):
    ink, paper, valid = cam.reference(folder)
    original = predictor.verify(sparse)
    if predictor.stride_of(original) != 128:
        raise ValueError("Expected the stride 128 run first.")
    report = {
        "registration": cam.REFERENCE,
        "checkpoint": predictor.WEIGHTS,
        "scope": "One open fragment. The primary is stride 128 unturned reversed minus stored AUROC. The default stride 64 comparison is exploratory.",
        "method": "Common labeled positions, unquantized ranks, half ties for AUROC and step AP. A is the subtracted map. B minus A.",
        "registered_valid": int(valid.sum()),
        "stride128": evaluate(original, ink, paper, valid),
    }
    if dense is not None:
        paired = predictor.verify(dense)
        if predictor.stride_of(paired) != 64:
            raise ValueError("Expected the stride 64 run second.")
        if not np.array_equal(original["valid"], paired["valid"]):
            raise ValueError("Detector coverage differs between runs.")
        report["stride64"] = evaluate(paired, ink, paper, valid)
        report["stride64_minus_stride128"] = {}
        for order in ORDERS:
            for suffix in VIEWS:
                key = order + suffix
                report["stride64_minus_stride128"][key] = cam.compare(
                    original[key], paired[key], ink, paper
                )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("stride128", type=Path)
    p.add_argument("stride64", type=Path, nargs="?")
    args = p.parse_args()
    try:
        print(
            json.dumps(
                study(args.reference, args.stride128, args.stride64),
                allow_nan=False,
                indent=2,
                sort_keys=True,
            )
        )
    except (OSError, EOFError, ValueError) as exc:
        sys.exit(f"Could not reproduce the study: {exc}")


if __name__ == "__main__":
    main()
