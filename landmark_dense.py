# SPDX-License-Identifier: MIT
"""Check every atlas pixel center inside the previously accepted PHerc0343 cells."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import BadZipFile

import landmark_map as base
import local_source
import numpy as np
from landmark_mesh import Mesh, complete, corners, require, valid_vertices
from numpy.linalg import norm

CELLS_PIN = "70d8f9f35a10fa14d6130fccdbfc9e70f08e61255d0c3cee45a5cc3060a149ad"
SPLITS = ("nw_se", "ne_sw")
SIZE = 20
REASONS = {
    name: bit for name, bit in base.FLAGS.items() if bit in (4, 8, 16, 32, 64, 1024)
}


def offsets(size=SIZE):
    """RC coordinates of atlas pixel centers and corresponding cyclic corner weights."""
    y, x = (np.indices((size, size), dtype=float) + 0.5) / size
    br = np.stack((np.minimum(x, y), np.maximum(0, x + y - 1)))
    return np.stack((y, x), axis=-1), np.stack(
        (1 - x - y + br, x - br, br, y - br), axis=-1
    )


def sites(target, source, old, cells):
    """Test two distinct historical interpolants against both submission triangulations."""
    rc, weights = offsets()
    xyz = old[corners(cells)].astype(float)
    p = np.einsum("snmk,bkd->bsnmd", weights, xyz)
    uv = np.broadcast_to(cells[:, None, None, None, :] + rc, p.shape[:-1] + (2,))
    result = base.project_sites(target, source, p.reshape(-1, 3), uv.reshape(-1, 2))
    shape = p.shape[:-1]
    winner = result["winner_rc"].reshape(*shape, 2, 2)
    inverse = result["inverse_rc"].reshape(*shape, 2, 2, 2)
    maxima = np.stack(
        (
            result["distance"].reshape(*shape, 2).max((2, 3, 4)),
            norm(winner[..., 0, :] - winner[..., 1, :], axis=-1).max((2, 3)),
            norm(inverse - uv[..., None, None, :], axis=-1).max((2, 3, 4, 5)),
        ),
        axis=-1,
    )
    return result["site_codes"].reshape(shape), winner, maxima


def check_inset(codes, winner, raw_xyxy):
    """Add the membership-specific 1-pixel strict inset test to common site codes."""
    xyxy = np.asarray(raw_xyxy)
    lower = xyxy[:, None, None, None, None, :2] + 1
    upper = xyxy[:, None, None, None, None, 2:] - 1
    xy = winner[..., ::-1] * base.PIXELS
    inside = ((xy > lower) & (xy < upper)).all((-1, -2))
    out = codes.copy()
    out[~inside] |= base.FLAGS["outside_inset"]
    return out


def audit(winner, old, members, boxes, *, batch=16):
    require(batch > 0, "Batch must be positive")
    cells, index = np.unique(members[:, :2], axis=0, return_inverse=True)
    index = index.ravel()
    require(
        len(cells) > 0 and complete(valid_vertices(old))[tuple(cells.T)].all(),
        "Invalid cell roster",
    )
    source, target = Mesh(old), Mesh(winner)
    rects = np.asarray([b["raw_xyxy"] for b in boxes])[members[:, 2] - 1]
    codes = np.empty((len(cells), 2, SIZE, SIZE), dtype="<u2")
    failures = np.empty((len(members), 2, SIZE, SIZE), dtype="<u2")
    peaks = np.empty((len(cells), 2, 3), dtype="<f8")
    for start in range(0, len(cells), batch):
        sl = slice(start, start + batch)
        c, uv, top = sites(target, source, old, cells[sl])
        codes[sl], peaks[sl] = c, top
        current = (index >= start) & (index < start + batch)
        j = index[current] - start
        failures[current] = check_inset(c[j], uv[j], rects[current])
    passed = ~failures.any((1, 2, 3))
    return {
        "cells": cells,
        "codes": codes,
        "members": members,
        "failures": failures,
        "maxima": peaks,
        "accepted": members[passed],
    }


def run_inputs(folder):
    winner, boxes = base.read_winner(folder)
    old, new = base.read_catalog()
    doc = json.loads(local_source.checked(base.RESULTS / "cells.json", CELLS_PIN))
    require(
        doc["boxes"] == boxes and doc["flags"] == base.FLAGS, "Incorrect map convention"
    )
    members = np.asarray(doc["accepted"], dtype="<i4")
    require(
        complete(valid_vertices(new["profile"]))[tuple(members[:, :2].T)].all(),
        "Map includes a clipped hole",
    )
    return audit(winner, old, members, boxes), boxes


def count(mask):
    return {"cells": int(mask.any((1, 2)).sum()), "sites": int(mask.sum())}


def report(codes):
    splits = {}
    for k, name in enumerate(SPLITS):
        s = codes[:, k]
        splits[name] = {
            "any": count(s != 0),
            "reasons": {
                reason: count((s & bit) != 0) for reason, bit in REASONS.items()
            },
        }
    return {
        "cells": len(codes),
        "sites_per_split": len(codes) * SIZE**2,
        "passing_cells": int((~codes.any((1, 2, 3))).sum()),
        "passing_sites_both": int((~codes.any(1)).sum()),
        "splits": splits,
    }


def summary(tables, boxes):
    members = tables["members"]
    failures = tables["failures"]
    cells = tables["cells"]
    indices = np.unique(members[:, :2], axis=0, return_inverse=True)[1].ravel()
    # A box overlap does not allow switching membership between the 400 sites.
    passed = np.zeros(len(cells), bool)
    np.logical_or.at(passed, indices, ~failures.any((1, 2, 3)))
    failed = np.count_nonzero(failures, axis=(2, 3))
    demo = (
        (cells[:, 0] >= 50)
        & (cells[:, 0] < 56)
        & (cells[:, 1] >= 146)
        & (cells[:, 1] < 152)
    )
    maxima = {}
    for j, name in enumerate(SPLITS):
        maxima[name] = {
            key: round(float(value), 7)
            for key, value in zip(
                ("distance_vox", "diagonal_rc", "roundtrip_rc"),
                tables["maxima"][:, j].max(0),
                strict=True,
            )
        }
    return {
        "format": "landmark-dense-1",
        "sample": base.SAMPLE,
        "segment": base.SEGMENT,
        "cells_sha256": CELLS_PIN,
        "reasons": REASONS,
        "split_order": list(SPLITS),
        "size": SIZE,
        "maxima": maxima,
        "geometry": report(tables["codes"]),
        "demo_geometry": report(tables["codes"][demo]),
        "boxes": [
            {"id": b["id"], **report(failures[members[:, 2] == b["id"]])} for b in boxes
        ],
        "accepted_cells": int(passed.sum()),
        "accepted_memberships": len(tables["accepted"]),
        "rows": [
            {
                "origin": [int(r), int(c)],
                "box": int(box),
                "failed": f.tolist(),
                "accepted": not f.any(),
            }
            for (r, c, box), f in zip(members, failed, strict=True)
        ],
    }


def build(folder, output=None):
    tables, boxes = run_inputs(folder)
    data = summary(tables, boxes)
    docs = {"dense.json": data}
    if output is None:
        base.verify(base.RESULTS, tables, docs, "dense.npz")
    else:
        base.save(output, tables, docs, "dense.npz")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Root of the five authenticated reference files",
    )
    choices = parser.add_mutually_exclusive_group(required=True)
    choices.add_argument(
        "--verify",
        action="store_true",
        help="Recompute and check the published dense tables",
    )
    choices.add_argument(
        "--output",
        metavar="NEW_DIR",
        type=Path,
        help="Write a new dense table directory",
    )
    args = parser.parse_args()
    try:
        data = build(args.source, args.output)
    except (ValueError, OSError, BadZipFile, KeyError) as exc:
        parser.error(str(exc))
    print(
        f"All 800 site checks passed for {data['accepted_cells']} of {data['geometry']['cells']} distinct cells."
    )


if __name__ == "__main__":
    main()
