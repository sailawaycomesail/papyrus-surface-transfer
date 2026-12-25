"""List PHerc0009B direction-test addresses from control geometry alone."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import tifffile

from bridge_crop import crop_grid
from bridge_depth import plan
from bridge_volume import COMMIT, digest, read, require
from nine_grid import GRID_NAME
from nine_pilot import PILOTS
from nine_render import CANVAS, DEC, SHAPES, chunks
from nine_render import ROOT as NINE

ROOT = Path(__file__).resolve().parent / "results" / "bridge"
PRIOR = "af69643e799bac60cded793128525f3065f60d86f4e94c0dea51f9859bebd82a"
XYZ = "80d04fb72987dc3cfda6bb651e3134710e63d79a5acc91d2ad9c1a1e9af08809"
SIZE = 32


def parent():
    data = (NINE / "grid.zip").read_bytes()
    require(sha256(data).hexdigest() == PRIOR, "Different parent archive")
    with ZipFile(BytesIO(data)) as z:
        g = np.stack(
            [tifffile.imread(BytesIO(z.read(f"{GRID_NAME}/{a}.tif"))) for a in "xyz"],
            axis=-1,
        )
    require(
        g.shape == (1268, 1026, 3) and g.dtype == np.float32 and digest(g) == XYZ,
        "Grid changed",
    )
    return g


def params():
    return plan("-94.8395", "9.604", 21, "8.64")


def box(lo, hi):
    return [(lo[::-1] // 64).tolist(), ((hi[::-1] - 1) // 64).tolist()]


def patch(g, rc):
    return crop_grid(g, np.zeros(g.shape[:2], bool), rc, SHAPES[DEC])


def separation(rc, prior):
    return int(np.max(abs(np.array(prior) - rc), axis=1).min())


def schedule():
    old = read(NINE / "plan.json")["fields"]
    prior = [q["origin"] for q in old] + PILOTS
    require(len(prior) == len(set(map(tuple, prior))) == 81, "Different earlier roster")
    occupied = {k for q in old for k in chunks(q["boxes"][DEC])}
    g = parent()
    proposals = {}
    for rc in product(*(range(0, n - 127, 128) for n in CANVAS)):
        if separation(rc, prior) < 384:
            continue
        try:
            s, start, lo, hi = patch(g, rc)
        except ValueError:
            continue
        region = set(chunks(box(lo, hi)))
        if len(region) > 120 or region & occupied:
            continue
        proposals[rc] = (
            region,
            {
                "origin": list(rc),
                "grid_start": start.tolist(),
                "lo_xyz": lo.tolist(),
                "hi_xyz": hi.tolist(),
                "local_rc": (rc - start * 5).tolist(),
                "grid": digest(s),
                "minimum_prior": separation(rc, prior),
            },
        )
    candidates = len(proposals)
    selected = []
    # Maximize minimum Chebyshev distance. Resolve equal distances in row-major order.
    used = set()
    while len(selected) < SIZE:
        options = [rc for rc, (keys, _) in proposals.items() if not keys & used]
        require(options, "Too few disjoint regions")
        rc = max(
            options,
            key=lambda xy: separation(xy, prior + [s["origin"] for s in selected]),
        )
        keys, item = proposals[rc]
        used.update(keys)
        selected.append(item)
    # Balanced file orders for a reader who has no flip flag. Only the assessment sees it.
    keys = sorted(
        range(SIZE),
        key=lambda i: sha256(("PHerc0009B direction / " + str(i)).encode()).digest(),
    )
    for i, s in enumerate(selected):
        s["flip"] = i in keys[: SIZE // 2]
        s["other_reference"] = (i + 1) % SIZE
    return {
        "sample": "PHerc0009B",
        "segment": "20250919125754",
        "donor": DEC,
        "villa": COMMIT,
        "recipe": params(),
        "candidate_count": candidates,
        "donor_chunks": len(used),
        "prior_fields": len(prior),
        "selection": "Geometry only. Complete stencil and 3-control padding. At least 384 pixels from 78 study and 3 pilot origins. No donor cube shared with the 78-field study or between selected boxes. Greedy maximin distance to prior and selected origins.",
        "reference": "21 pooled level-2 planes from the 2.401 micrometer historical surface. No ink labels.",
        "question": "Can one centered CPU Villa render be put into the known row-cross-column order using only the aligned reference intensities?",
        "method": "Bicubic. Compare forwards and complementary source indices. Require 64 rays and pairs, profile correlation at least 0.50, winning margin at least 0.20 and four-pixel spatial correlation at least 0.20. Otherwise abstain.",
        "endpoints": "Report correct, wrong and abstaining on all 32 input folders and fixed file order baseline. Compare volume NCC before and after. Count accepted mismatches using next reference cyclically, same field with 16-pixel sideways misplacement, and depth-symmetrized reference. No selection on results.",
        "limit": "New fields of a previously examined scan. Existing sign convention is the target. No new reading, independent labels, model holdout or statistical independence is implied.",
        "fields": selected,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    data = schedule()
    if args.out:
        with args.out.open("x") as f:
            print(json.dumps(data, sort_keys=True, indent=2), file=f)
    else:
        require(data == read(ROOT / "protocol.json"), "Different test protocol")
    print(
        data["candidate_count"],
        "candidates,",
        len(data["fields"]),
        "fields,",
        data["donor_chunks"],
        "donor chunks",
    )
