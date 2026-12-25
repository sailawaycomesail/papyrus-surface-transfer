"""Check hashes of decoded training and evaluation inputs, including full previews."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from coarse import PAIRS, preview
from ct import Volume
from register import OUT

PIN = Path(__file__).with_name("input_hashes.json")


def digest(volume):
    return sha256(np.ascontiguousarray(volume)).hexdigest()


def hashes(sample):
    report = json.loads((OUT / f"{sample}.json").read_text())
    source, target = (Volume(sample, ident) for ident in PAIRS[sample])
    result = {
        "preview_l5": {ident: digest(preview(sample, ident)) for ident in PAIRS[sample]}
    }
    dz = int(np.rint(report["coarse_shift_z"] / 64))
    native = {}
    for p in report["points"]:
        idx = np.rint((np.array(p["old_xyz"])[::-1] - 31.5) / 64).astype(int)
        key = ",".join(map(str, idx))
        native[key] = {
            "old": digest(source.chunk(tuple(idx))),
            "new": digest(target.box((idx + [dz - 1, 0, 0]) * 64, (192, 64, 64))),
        }
    result["l0_old_chunk_zyx"] = native
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="Replace the pinned hashes with values computed from available inputs",
    )
    args = parser.parse_args()
    records = {sample: hashes(sample) for sample in PAIRS}
    if args.write:
        PIN.write_text(json.dumps(records, indent=2) + "\n")
    if records != json.loads(PIN.read_text()):
        raise ValueError("One or more input arrays changed")
    print("Verified six level-5 previews and 252 pairs of level-0 CT patches.")
