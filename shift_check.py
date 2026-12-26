# SPDX-License-Identifier: MIT
"""Supplementary checks. Remove one spatial group and replay all four archived edits."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from field_return import require
from local_replay import compare
from local_source import SAMPLES
from project_check import members
from shift_replay import document
from shift_plan import ROOT
from shift_return import handle
from shift_score import METRICS


def sensitivity(rows):
    """Descriptive differences of medians, on the common support of each metric."""
    out = {}
    for name in METRICS:
        selected = [r for r in rows if r["row"]["group"] == "interior" and r[name]]

        def key(r):
            return "/".join(map(str, r["shard"]))

        def medians(items, name=name):
            a, b = (
                float(np.median([r[name][k] for r in items]))
                for k in ["affine", "profile"]
            )
            return {
                "n": len(items),
                "affine": a,
                "profile": b,
                "gain": (a - b if name == "error" else b - a),
            }

        shards = {}
        for shard in sorted(set(map(key, selected))):
            shards[shard] = {
                "inside": medians([r for r in selected if key(r) == shard]),
                "omitted": medians([r for r in selected if key(r) != shard]),
            }
        gains = [r["omitted"]["gain"] for r in shards.values()]
        out[name] = {
            "shards": shards,
            "drop_one_gain": [min(gains), max(gains)],
            "wins": sum(r["inside"]["gain"] > 0 for r in shards.values()),
        }
    return out


def replay(sample, root):
    out = {}
    for method in ("axial", "profile"):
        folder = root / sample / method
        preview = handle(folder, folder / "surfaces.vcobj")
        require(
            preview["changed"] == 0
            and preview["parent_sha256"] == preview["xyz_sha256"],
            "Nonzero edit on clean store",
        )
        new = root / ("output-" + method)
        result = handle(
            folder, folder / "example-edit.tifxyz", include_rim=True, output=new
        )
        require(result["changed"] == 49, "Incomplete saved example")
        out[method] = result
    return out


def report():
    sites = document("sites")
    out = {}
    for sample in SAMPLES:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            members(ROOT.parent / "region" / (sample + "-offline.zip"), root)
            out[sample] = {
                "interior_post_hoc": sensitivity(sites[sample]),
                "edits": replay(sample, root),
            }
    return out


if __name__ == "__main__":
    result = report()
    compare(result, document("checks"), "checks")
    print(
        json.dumps({s: result[s]["edits"] for s in SAMPLES}, indent=2, allow_nan=False)
    )
