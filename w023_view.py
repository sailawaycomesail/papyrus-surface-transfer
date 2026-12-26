# SPDX-License-Identifier: MIT
"""Package the 52 graded w023 fields into one local, self-contained HTML file."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import zlib

import numpy as np

from fragment_figure import colors
from w023_eval import read_maps
from w023_predict import COST, MODES, ROOT, TOP, check, sha
from w023_source import historical, new_file, reference, roster, tiles

HERE = Path(__file__).resolve().parent


def payload():
    origins, mask, strict = roster()
    scores = read_maps()
    ref = reference()
    report = historical()["byte"]
    layers = {
        "ct": ref["center"],
        **{k: scores[k + "_byte"] for k in MODES},
        "marks": ref["marks"],
        "mask": ref["mask"],
    }
    # The public NPZ contains complete rectangles. This smaller display stores
    # only graded pixels. Keep an explicit mask so byte zero remains unambiguous.
    fields = np.stack([tiles(a, origins) for a in layers.values()], axis=1)
    check(
        fields.shape == (52, 8, 128, 128)
        and fields.dtype == np.uint8
        and np.array_equal(fields[:, -1], mask),
        "Incorrect field extraction",
    )
    fields *= mask[:, None]
    for i, f in enumerate(report["fields"]):
        check(
            f["origin"] == origins[i].tolist()
            and f["strict"] == bool(strict[i])
            and f["n"] == int(mask[i].sum())
            and f["marked"] == int(np.count_nonzero(fields[i, -2])),
            "Inconsistent field metadata",
        )
    meta = {
        "keys": list(layers),
        "top": TOP,
        "report": report,
        "palette": colors().tolist(),
        "cost": COST,
    }
    return meta, base64.b64encode(zlib.compress(fields.tobytes(), 9)).decode("ascii")


def build():
    meta, data = payload()
    text = (HERE / "w023_view.html.in").read_text(encoding="utf-8")
    js = (HERE / "w023_view.js").read_text(encoding="utf-8")
    serialized = json.dumps(meta, allow_nan=False, separators=(",", ":"))
    for key, value in (
        ("SCRIPT", js),
        ("METADATA", serialized.replace("<", r"\u003c")),
        ("PAYLOAD", data),
    ):
        tag = "@@" + key + "@@"
        check(text.count(tag) == 1, "Invalid viewer template")
        text = text.replace(tag, value)
    return text.encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true")
    group.add_argument("--out", type=Path, help="New HTML file")
    args = parser.parse_args()
    target = args.out or ROOT / "review.html"
    body = build()
    if args.verify:
        check(
            target.read_bytes() == body, "Viewer differs from the local reconstruction"
        )
    else:
        new_file(target)
        with target.open("xb") as f:
            f.write(body)
    print(f"52 fields · {len(body):,} bytes · SHA-256 {sha(body)}")


if __name__ == "__main__":
    main()
