# SPDX-License-Identifier: MIT
"""Rebuild a deliberately erased slab from a second copy of a CC BY-NC specimen."""

from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import tifffile

from band_guard import build, require, save

BASE = Path(__file__).resolve().parent
KIT = BASE / "results/bridge/kit-B.zip"
SPECIMEN = BASE / "results/bands/example"
DIGEST = "9bc49deed678654842f4feef5f9e62f758fde221e9df838eb498f3b082404f4f"


def donor():
    require(
        sha256(KIT.read_bytes()).hexdigest() == DIGEST,
        "Check the original PHerc0841 kit B",
    )
    vol = np.zeros((256, 192, 192), "u1")
    with ZipFile(KIT) as z:
        info = json.loads(z.read("B/crop.json"))
        require(
            info["donor_origin_xyz"] == [3804, 3072, 12789]
            and info["donor_shape_zyx"] == [216, 161, 186],
            "Wrong parent frame",
        )
        for a, b, c in product(range(4), range(3), range(3)):
            raw = z.read(f"B/crop.zarr/0/{a}.{b}.{c}")
            vol[64 * a : 64 * a + 64, 64 * b : 64 * b + 64, 64 * c : 64 * c + 64] = (
                np.frombuffer(raw, "u1").reshape(64, 64, 64)
            )
    return vol[:216, 16:144, 29:157].copy()


def example():
    raw = donor()
    published = raw.copy()
    published[60:156] = 0
    arrays, report = build(
        published,
        raw,
        start=12849,
        stop=12945,
        origin=[12789, 3088, 3833],
        pitch=9.366,
        name="PHerc0841 · 20250821151531",
        simulated=True,
        credit="Vesuvius Challenge and contributors, PHerc0841, CC BY-NC 4.0. Cropped CT with simulated loss. See DATA.md.",
    )
    require(np.array_equal(raw, arrays["restored"]), "Demonstration failed")
    return arrays, report


def verify():
    arrays, report = example()
    require(
        report == json.loads((SPECIMEN / "report.json").read_bytes()),
        "Changed demonstration report",
    )
    for k, v in arrays.items():
        actual = tifffile.imread(SPECIMEN / (k + ".tif"), maxworkers=1)
        require(actual.dtype == v.dtype and np.array_equal(v, actual), "Different " + k)
    with TemporaryDirectory() as tmp:
        save(Path(tmp) / "test", arrays, report, True)
    print(
        "PHerc0841 demo matched the original byte volume, including the 96 simulated missing slices."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--verify", action="store_true")
    g.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.out:
        save(args.out, *example(), zarr=True)
    else:
        verify()
