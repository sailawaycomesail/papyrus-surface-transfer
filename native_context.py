# SPDX-License-Identifier: MIT
"""Rebuild the offline w029 context inspector from native scores and local inputs.

Supply the original 42-field w029_ct.py NPZ and a populated annotation cache.
This command does not run the detector, download data or modify inputs.
"""

from __future__ import annotations

import argparse
import base64
from hashlib import sha256
from pathlib import Path

import numpy as np

import native_eval as study
from eight_data import digest, read, require
from p2_rank import rank
from villa_compare import metadata, render
from w029_eval import targets
from w029_support import ROOT as W029


def comparison(y, mask, count, data):
    """Rank the original and native bytes independently on three fixed masks."""
    result = []
    for use in (mask, mask & (count < 4), mask & (count == 4)):
        truth = y[use]
        row = {"n": len(truth), "p": int(truth.sum())}
        for key, pair in data.items():
            a, b = (v[use] for v in pair)
            d = np.abs(a.astype("i2") - b)
            row[key] = {
                "ap": [rank(truth, v.astype("f4"))["ap"] for v in (a, b)],
                "max": int(d.max(initial=0)),
                "mae": float(d.mean()) if d.size else None,
                "over": int((d > 1).sum()),
            }
        result.append(row)
    return result


def verify(row, reference):
    """Reject changed coverage or AP, including changes in undefined ranks."""
    require(
        (row["n"], row["p"]) == (reference["n"], reference["positives"]),
        "Different scoring population",
    )
    for mode in study.MODES:
        for new, key in zip(row[mode]["ap"], ("prior_byte", "native"), strict=True):
            old = reference[key][mode]["ap"]
            require(
                new == old
                or (old is not None and new is not None and abs(old - new) < 2e-14),
                "Different average precision",
            )


def check_frame():
    """Translate each TIFF's parent-ROI offset back to absolute surface addresses."""
    inputs = read(study.ROOT / "inputs.json")["areas"]
    for (r, c, h, w), area in zip(study.AREAS, inputs, strict=True):
        for mode in study.MODES:
            file = study.ROOT / f"{mode}-{area['name'].split('.')[0]}.tif"
            source, box = metadata(file, (h, w))
            y, x = area["origin_rc"]
            require(
                (y + box[0], x + box[2]) == (r, c)
                and Path(source[0]).name == area["name"]
                and source[1] == "0"
                and list(source[2]) == area["shape_zyx"][-2:],
                "Changed parent-to-surface coordinates",
            )


def payload(ct, cache):
    """Build one 6-byte record per position. Omit all marks outside support."""
    origins, valid, count = study.layout()
    check_frame()
    report = read(study.ROOT / "metrics.json")
    earlier = study.prior_maps(origins)
    locations = study.address(origins)
    native, files = study.read_native(study.ROOT, locations)
    require(files == report["files"], "Mismatched TIFF receipts")
    with np.load(ct, allow_pickle=False) as f:
        source = f["ct"]
        require(
            np.array_equal(f["origins"], origins)
            and np.array_equal(f["valid"], valid)
            and source.shape == (42, 21, 128, 128)
            and source.dtype == np.uint8
            and digest(source) == read(W029 / "ct.json")["ct"],
            "Wrong CT stack",
        )
    y, mask, _, marks = targets(cache, origins, valid, fetch=False)
    require(marks == read(W029 / "marks.json") == report["marks"], "Wrong marks")
    data = {key: (earlier[key], native[key]) for key in study.MODES}
    ids = np.array([k for k, _, _ in locations])

    def stats(select):
        return comparison(
            y[select],
            mask[select],
            count[select],
            {key: (a[select], b[select]) for key, (a, b) in data.items()},
        )

    pooled = stats(slice(None))
    regions = [stats(ids == i) for i in range(2)]
    for row, key in zip(pooled, ("pooled", "count_lt4", "count4"), strict=True):
        verify(row, report[key])
    for i, rows in enumerate(regions, 1):
        verify(rows[0], report[f"area{i}"])
    require(
        pooled[0]["n"] == 380810
        and pooled[1]["n"] == 35220
        and all(pooled[2][m]["max"] <= 1 for m in study.MODES),
        "Unexpected overlap or interior discrepancy",
    )
    encoded = []
    for i, (origin, expected) in enumerate(zip(origins, report["fields"], strict=True)):
        row = stats(slice(i, i + 1))
        verify(row[0], expected)
        require(
            expected["origin"] == list(origin) and expected["area"] == ids[i] + 1,
            "Changed field order",
        )
        flags = (
            count[i]
            | (mask[i].astype("u1") << 3)
            | ((mask[i] & y[i]).astype("u1") << 4)
        )
        planes = np.stack(
            [source[i, 10], flags, *(v[i] for m in study.MODES for v in data[m])]
        )
        encoded.append(
            {
                "rc": list(origin),
                "area": int(ids[i]),
                "stats": row,
                "pixels": base64.b64encode(planes.tobytes()).decode("ascii"),
            }
        )
    return {
        "areas": study.AREAS,
        "fields": encoded,
        "pooled": pooled,
        "regions": regions,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--ct", type=Path, required=True, help="The 42 pooled CT fields from w029_ct.py"
    )
    p.add_argument(
        "--labels", type=Path, required=True, help="Populated w029 cache, read offline"
    )
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="Write a new portable HTML file")
    action.add_argument(
        "--verify", action="store_true", help="Compare to results/native/context.html"
    )
    args = p.parse_args()
    if args.output and (args.output.exists() or args.output.is_symlink()):
        p.error("Choose a new output path")
    try:
        raw = render("native_context.html.in", payload(args.ct, args.labels))
        if args.verify:
            require(raw == (study.ROOT / "context.html").read_bytes(), "Viewer differs")
        else:
            with args.output.open("xb") as f:
                f.write(raw)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.error(str(exc))
    print("verified" if args.verify else "wrote", len(raw), sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
