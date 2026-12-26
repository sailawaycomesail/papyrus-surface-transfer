# SPDX-License-Identifier: MIT
"""Map the historical First Letters location boxes onto the released PHerc0343 grids."""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import local_source
import numpy as np
import tifffile
from landmark_mesh import Mesh, complete, corners, dot, require, valid_vertices
from numpy.linalg import norm
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "landmark"
BASENAME = "concat_w047-w048_R5B2_z9500-11000"
BOXES = "inputs/" + BASENAME + "_letter_boxes.json"
WINNER = "outputs/" + BASENAME + ".tifxyz/"
COMMIT = "e8370f1f88a211166056df62ea6fcfffe4a1063e"
PINS = {
    BOXES: "d431a5db05dccc811d2fbf5205c1c068c9121a46d7a676ef1967f4c192d3aad1",
    WINNER
    + "meta.json": "76dce1781a09108632d15711bc75f43ad963aeddf22b1426954b160638f87e7e",
    WINNER
    + "x.tif": "8f31c8d7bc79ef79a39677274f0f80cbcc4066b5c92b8aa47e8b938b1f9d1fc4",
    WINNER
    + "y.tif": "7d4161972cb7e90a0d6d8203040c2e515ce6fb29c172091b21facace315545fc",
    WINNER
    + "z.tif": "04feacf27806f6653d85bb10b53068f0c37cecea209dc739a3b8b3b5c4363c65",
}
KIT = "190056e34c23ce7476448052e9522ce4c4d4f985e68ff792408f00073068baee"
SAMPLE = "PHerc0343"
SEGMENT = "20261007213123"
METHODS = ("axial", "affine", "profile")
PIXELS = 20
FLAGS = {
    "source_incomplete": 1,
    "clipped_incomplete": 2,
    "distance": 4,
    "diagonal": 8,
    "roundtrip": 16,
    "forward_branch": 32,
    "inverse_branch": 64,
    "fold": 128,
    "stretch": 256,
    "physical": 512,
    "outside_inset": 1024,
}


def planes(blobs, prefix):
    layers = [
        tifffile.imread(io.BytesIO(blobs[prefix + k + ".tif"]), maxworkers=1)
        for k in "xyz"
    ]
    require(all(a.dtype == np.float32 for a in layers), "Expected float32 geometry")
    return np.stack(layers, axis=2)


def read_winner(folder):
    """Read five authenticated files. Parse none until every hash has matched."""
    blobs = {}
    for name, pin in PINS.items():
        path = Path(folder) / name
        require(
            path.is_file() and not path.is_symlink() and path.stat().st_size <= 200_000,
            "Missing or oversized source: " + name,
        )
        blobs[name] = local_source.checked(path, pin)
    grid = planes(blobs, WINNER)
    attrs = json.loads(blobs[WINNER + "meta.json"])
    doc = json.loads(blobs[BOXES])
    require(
        grid.shape == (128, 336, 3)
        and valid_vertices(grid).sum() == 27_598
        and attrs["scale"] == [0.05] * 2
        and attrs["uuid"] == BASENAME,
        "Wrong submission mesh",
    )
    boxes = [
        {"id": a["id"], "row": int(a["row"]), "raw_xyxy": a["box"]}
        for a in doc["letters"]
    ]
    require(
        doc["frame"] == "raw" and [b["id"] for b in boxes] == list(range(1, 19)),
        "Unexpected box numbering or frame",
    )
    return grid, boxes


def read_catalog():
    old = local_source.grid(SAMPLE, SEGMENT)
    require(old.shape == (133, 339, 3), "Wrong catalog grid")
    new = {}
    kit = local_source.checked(ROOT / "results/region/PHerc0343-local.zip", KIT)
    with ZipFile(io.BytesIO(kit)) as z:
        for name in METHODS:
            folder = f"input/{SEGMENT}-{name}-clipped-on-20261223155043.tifxyz/"
            new[name] = planes(
                {n: z.read(n) for n in z.namelist() if n.startswith(folder)}, folder
            )
    return old, new


def project_sites(target, source, p, rc):
    """Two forward choices and both reverse choices for each, on complete full grids."""
    forward = target.project(p)
    back = source.project(forward.xyz.reshape(-1, 3))
    n = len(p)
    inverse = back.rc.reshape(n, 2, 2, 2)
    err = norm(inverse - rc[:, None, None, :], axis=-1)
    separation = norm(forward.rc[:, 1] - forward.rc[:, 0], axis=-1)
    code = np.zeros(n, dtype="<u2")
    for key, mask in (
        ("distance", forward.distance.max(1) > 1),
        ("diagonal", separation > 0.1),
        ("roundtrip", err.max((1, 2)) > 0.1),
        ("forward_branch", forward.ambiguous.any(1)),
        ("inverse_branch", back.ambiguous.reshape(n, 4).any(1)),
    ):
        code[mask] |= FLAGS[key]
    return {
        "winner_rc": forward.rc,
        "distance": forward.distance,
        "ambiguous": forward.ambiguous,
        "inverse_rc": inverse,
        "inverse_distance": back.distance.reshape(n, 2, 2),
        "inverse_ambiguous": back.ambiguous.reshape(n, 2, 2),
        "site_codes": code,
    }


def project_grids(winner, old):
    target = Mesh(winner)
    source = Mesh(old)
    valid = valid_vertices(old)
    cells = complete(valid)
    rc = np.argwhere(valid)
    mid = source.cells + 0.5
    points = np.vstack((old[valid], source.xyz.mean(1)))
    results = project_sites(target, source, points, np.vstack((rc, mid)))
    arrays = {}
    for key, data in results.items():
        for name, mask, values in (
            (key, valid, data[: len(rc)]),
            (
                "centers" if key == "winner_rc" else "center_" + key,
                cells,
                data[len(rc) :],
            ),
        ):
            missing = np.nan if data.dtype.kind == "f" else 0
            array = np.full((*mask.shape, *data.shape[1:]), missing, dtype=data.dtype)
            array[mask] = values
            arrays[name] = array
    return arrays


def projected_quality(rc, center):
    """Require a strictly convex UV quadrilateral with center strictly inside, on both splits."""

    def cross(a, b):
        return a[..., 1] * b[..., 0] - a[..., 0] * b[..., 1]

    e = np.roll(rc, -1, axis=1) - rc
    d = norm(e, axis=-1)
    stretch = ((d < 0.5) | (d > 2)).any((1, 2))
    folded = (
        (cross(e, np.roll(e, -1, axis=1)) <= 0) | (cross(e, center[:, None] - rc) <= 0)
    ).any((1, 2))
    return folded, stretch


def physical_quality(quads):
    """Reject a degenerate face or a reversal relative to the original catalog."""
    good = np.ones(len(quads[0]), dtype=bool)
    for k, points in enumerate(quads):
        edge = np.roll(points, -1, axis=1) - points
        normals = np.cross(edge, np.roll(edge, -1, axis=1))
        good &= (dot(normals[:, :, None], normals[:, None, :]) > 0).all((1, 2))
        if k == 0:
            base = normals
        else:
            good &= (dot(base, normals) > 0).all(1)
    return good


def member_codes(old, new, tables, boxes):
    orig = valid_vertices(old)
    valid = complete(orig)
    clipped = valid_vertices(new["profile"])
    require(
        all(
            a.shape == old.shape and np.array_equal(valid_vertices(a), clipped)
            for a in new.values()
        )
        and not (clipped & ~orig).any(),
        "Inconsistent transferred support",
    )
    kept = complete(clipped)
    idx = np.argwhere(valid)
    ij = corners(idx)
    uv = tables["winner_rc"][ij]
    center = tables["centers"][valid]
    code = (
        np.bitwise_or.reduce(tables["site_codes"][ij], axis=1)
        | tables["center_site_codes"][valid]
    )
    code[~kept[valid]] |= FLAGS["clipped_incomplete"]
    fold, stretch = projected_quality(uv, center)
    code[fold] |= FLAGS["fold"]
    code[stretch] |= FLAGS["stretch"]
    live = kept[valid]
    q = corners(idx[live])
    physical = physical_quality([a[q].astype(float) for a in (old, *new.values())])
    code[np.flatnonzero(live)[~physical]] |= FLAGS["physical"]
    points = np.concatenate((uv, center[:, None]), axis=1) * PIXELS
    y0, x0 = points.min((1, 2)).T
    y1, x1 = points.max((1, 2)).T
    codes = np.full((*valid.shape, len(boxes)), FLAGS["source_incomplete"], dtype="<u2")
    for k, b in enumerate(boxes):
        left, top, right, bottom = b["raw_xyxy"]
        inside = (x0 > left + 1) & (x1 < right - 1) & (y0 > top + 1) & (y1 < bottom - 1)
        col = code.copy()
        col[~inside] |= FLAGS["outside_inset"]
        codes[..., k][valid] = col
    return codes


def compute(old, new, winner, boxes):
    tables = project_grids(winner, old)
    codes = member_codes(old, new, tables, boxes)
    selected = np.argwhere(codes == 0).astype("<i4")
    selected[:, 2] += 1
    tables.update(codes=codes, accepted=selected)
    return tables


def address_doc(tables, boxes):
    return {
        "format": "landmark-cells-1",
        "segment": SEGMENT,
        "sample": SAMPLE,
        "source": "20250521140437",
        "target": "20261223155043",
        "boxes": boxes,
        "flags": FLAGS,
        "accepted": tables["accepted"].tolist(),
    }


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def controls(cells):
    """Union of all controls touched by a cell mask."""
    result = np.zeros((cells.shape[0] + 1, cells.shape[1] + 1), bool)
    result[corners(np.argwhere(cells))] = True
    return result


def component_info(cells):
    groups, n = label(cells)
    sizes = np.bincount(groups.ravel())[1:]
    return {"components": n, "largest": int(sizes.max(initial=0))}


def stats(values):
    if not len(values):
        return None
    return {
        name: round(float(x), 7)
        for name, x in zip(
            ("median", "p95", "max"), np.percentile(values, [50, 95, 100]), strict=True
        )
    }


def errors(tables, cells):
    """Worst diagonal or pair per site. Count each distinct control or center once."""
    groups = {}
    for prefix, mask in (("", controls(cells)), ("center_", cells)):
        rc = tables["centers" if prefix else "winner_rc"][mask]
        inverse = tables[prefix + "inverse_rc"][mask]
        original = np.argwhere(mask) + (0.5 if prefix else 0)
        groups["centers" if prefix else "controls"] = {
            "n": int(mask.sum()),
            "distance_vox": stats(tables[prefix + "distance"][mask].max(1)),
            "inverse_distance_vox": stats(
                tables[prefix + "inverse_distance"][mask].max((1, 2))
            ),
            "diagonal_rc": stats(norm(rc[:, 0] - rc[:, 1], axis=-1)),
            "roundtrip_rc": stats(
                norm(inverse - original[:, None, None], axis=-1).max((1, 2))
            ),
            "near_branch": int(tables[prefix + "ambiguous"][mask].any(1).sum()),
            "inverse_near_branch": int(
                tables[prefix + "inverse_ambiguous"][mask].any((1, 2)).sum()
            ),
        }
    return groups


def summary(tables, boxes, winner, old, new):
    codes = tables["codes"]
    clipped = valid_vertices(new["profile"])
    kept = complete(clipped)
    labels, _ = label(kept)
    panel = labels == np.bincount(labels.ravel())[1:].argmax() + 1
    accepted = codes == 0
    any_box = accepted.any(2)
    inside = (codes & (FLAGS["outside_inset"] | FLAGS["source_incomplete"])) == 0

    # All flags except outside_inset are common to the boxes.
    def totals(where, passed):
        candidate = where & kept
        counts = {
            name: int(((codes[..., 0][candidate] & bit) > 0).sum())
            for name, bit in FLAGS.items()
            if 4 <= bit <= 512
        }
        return {
            "historical_inset": int(where.sum()),
            "clipped_inset": int(candidate.sum()),
            "rejected_after_clipping": int(candidate.sum() - passed.sum()),
            "rejection_counts_overlapping": counts,
            "accepted": int(passed.sum()),
            "controls": int(controls(passed).sum()),
            "accepted_on_largest_panel": int((passed & panel).sum()),
            **component_info(passed),
        }

    groups = {}
    for name, xyz in (
        ("submission", winner),
        ("historical", old),
        ("clipped", new["profile"]),
    ):
        valid = valid_vertices(xyz)
        full = complete(valid)
        groups[name] = {
            "shape": list(valid.shape),
            "valid_controls": int(valid.sum()),
            "missing_controls": int((~valid).sum()),
            "complete_cells": int(full.sum()),
            "incomplete_cells": int((~full).sum()),
            **component_info(full),
        }
    demo = np.zeros_like(kept)
    demo[50:56, 146:152] = True
    # The boxed demo has seven controls per side, hence six cells per side.
    return {
        "format": "landmark-summary-1",
        "sample": SAMPLE,
        "segment": SEGMENT,
        "submission_revision": COMMIT,
        "submission_sha256": PINS,
        "catalog_sha256": local_source.load("source")[f"{SAMPLE}/{SEGMENT}"]["sha256"],
        "clipped_archive_sha256": KIT,
        "placements": list(METHODS),
        "boxes": [
            {"id": b["id"], **totals(inside[..., k], accepted[..., k])}
            for k, b in enumerate(boxes)
        ],
        "union": totals(inside.any(2), any_box),
        "memberships": int(accepted.sum()),
        "overlap_cells": int((accepted.sum(2) > 1).sum()),
        "grids": groups,
        "accepted_site_errors": errors(tables, any_box),
        "clipped_site_errors": errors(tables, kept),
        "inset_site_errors": errors(tables, inside.any(2) & kept),
        "largest_panel": {
            "cells": int(panel.sum()),
            "controls": int(controls(panel).sum()),
            "sha256": local_source.digest(panel.astype("u1").tobytes()),
        },
        "demo": {
            "origin": [50, 146],
            "box": 5,
            "cells": int(demo.sum()),
            "accepted": int((demo & accepted[..., 4]).sum()),
            "errors": errors(tables, demo),
        },
    }


def verify(folder, tables, docs, archive="map.npz"):
    for name, data in docs.items():
        require((folder / name).read_bytes() == encoded(data), "Mismatch in " + name)
    with np.load(folder / archive, allow_pickle=False) as z:
        require(sorted(z.files) == sorted(tables), "Unexpected array inventory")
        for key, expected in tables.items():
            actual = z[key]
            require(
                actual.dtype == expected.dtype and actual.shape == expected.shape,
                "Wrong format for " + key,
            )
            if expected.dtype.kind == "f":
                same = np.allclose(actual, expected, rtol=0, atol=2e-8, equal_nan=True)
            else:
                same = np.array_equal(actual, expected)
            require(same, "Replay mismatch in " + key)


def save(output, tables, docs, archive="map.npz"):
    require(
        output.parent.is_dir() and not os.path.lexists(output),
        "Choose a new destination under an existing directory",
    )
    with TemporaryDirectory(dir=output.parent) as folder:
        temp = Path(folder) / "new"
        temp.mkdir()
        for name, data in docs.items():
            (temp / name).write_bytes(encoded(data))
        np.savez_compressed(temp / archive, **tables)
        verify(temp, tables, docs, archive)
        require(not os.path.lexists(output), "Output already exists")
        temp.rename(output)


def build(folder, output=None):
    winner, boxes = read_winner(folder)
    old, new = read_catalog()
    tables = compute(old, new, winner, boxes)
    report = summary(tables, boxes, winner, old, new)
    docs = {"cells.json": address_doc(tables, boxes), "summary.json": report}
    if output is None:
        verify(RESULTS, tables, docs)
    else:
        save(output, tables, docs)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Root of the five files obtained with landmark_fetch.py",
    )
    choices = parser.add_mutually_exclusive_group(required=True)
    choices.add_argument(
        "--verify",
        action="store_true",
        help="Recompute and compare with published tables offline",
    )
    choices.add_argument(
        "--output",
        metavar="NEW_DIR",
        type=Path,
        help="Write three files in a new directory",
    )
    args = parser.parse_args()
    try:
        report = build(args.source, args.output)
    except (ValueError, OSError, BadZipFile, KeyError) as exc:
        parser.error(str(exc))
    print(
        f"Verified {report['union']['accepted']} cells and {report['memberships']} memberships in {len(report['boxes'])} boxes."
    )


if __name__ == "__main__":
    main()
