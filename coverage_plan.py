"""Plan a fresh evaluation from frozen v2 geometry, masks and spatial exclusions.

This module never opens a full-resolution CT array. The two previously published
reference landmark sets are fetched for spatial exclusion only.
"""

import argparse
import json
from hashlib import sha256
from unittest.mock import patch
from zipfile import ZipFile

import ct
import numpy as np
from bundle_sources import EXTRA, download
from expand_measure import public_reference
from field_test import prior_centers
from mesh import CACHE, HERE, PAIRS, RESULTS, fetch, load_grid, valid_mask
from scipy.spatial import cKDTree
from selected_support import BUNDLES, load_mask, read, zip_grid
from selected_support import ROOT as COVERAGE
from transfer import mapping

ROOT = RESULTS / "prospective"
MASKS = COVERAGE / "masks.json"
EXCLUSIONS = ROOT / "prior-chunks.json"
PROTOCOL = ROOT / "protocol.json"
SEED = 26251237
PER_GRID = 24
STRESS = 8
# Distances below are between block centres in native voxels.
PREVIOUS_FIELD = 96
PREVIOUS_LANDMARKS = 320
SAMPLES = tuple(sorted(read(MASKS)["samples"]))
V2 = "e1f238bc749fc563daee66f33dd6ae10c9fb92d1"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_once(path, obj):
    """Refuse to silently replace frozen inputs."""
    raw = (json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Different frozen inputs at {path}")
    else:
        with path.open("xb") as f:
            f.write(raw)


def earlier(sample):
    if sample in PAIRS:
        old = prior_centers(sample)
    else:
        with patch.object(ct, "CACHE", HERE.parent / "work" / "expand-cache"):
            external = public_reference(sample)
        old = np.array(
            [
                p["old_xyz"]
                for p in read(RESULTS / "expansion" / (sample + ".json"))["points"]
            ]
            + external["fixed_landmarks"]
            + external["moving_landmarks"]
        )
    data = read(RESULTS / "validation" / (sample + "-plan.json"))
    field = 64 * np.array([x["block_zyx"][::-1] for x in data["sites"]]) + 31.5
    return old, field


def chunks(zyx):
    z, y, x = map(int, zyx)
    return ((z - 1, y, x), (z, y, x), (z + 1, y, x))


def candidates(grid, flags, dims, landmarks, field):
    # The central 20-voxel cube leaves room for a translation-only 19^3 texture check.
    eligible = (
        (flags > 0) & valid_mask(grid) & (np.abs(grid % 64 - 31.5) <= 10).all(axis=-1)
    )
    rc = np.argwhere(eligible)
    xyz = grid[tuple(rc.T)].astype(float)
    cells = (xyz // 64).astype(int)
    centers = cells * 64 + 31.5
    use = (
        (cells >= [0, 0, 1]).all(1)
        & ((cells + [1, 1, 2]) * 64 <= dims).all(1)
        & (landmarks.query(centers)[0] > PREVIOUS_LANDMARKS)
        & (field.query(centers)[0] > PREVIOUS_FIELD)
    )
    return rc[use], cells[use, ::-1]


def fresh(block, occupied, nearby):
    z, y, x = map(int, block)
    if any(b in occupied for b in chunks(block)):
        return False
    # Reject offsets shorter than two chunks, including diagonals.
    return all(
        (z + i, y + j, x + k) not in nearby
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
        for k in (-1, 0, 1)
    )


def plan(sample):
    reg, model, _ = mapping(sample)
    mask_data = read(MASKS)["samples"][sample]
    if (reg["old_id"], reg["new_id"], model) != (
        mask_data["source"],
        mask_data["target"],
        mask_data["method"],
    ):
        raise ValueError("Scan pair or selected model changed")
    if sample in PAIRS:
        fetch([sample])
    else:
        download({k: v for k, v in read(EXTRA).items() if k.startswith(sample + "/")})
    previous, field = map(cKDTree, earlier(sample))
    occupied = {tuple(x) for x in read(EXCLUSIONS)[sample]}
    if sample == "PHerc0139":
        # Also veto the full recorded boxes around historical ink crops.
        from itertools import product

        for entry in read(RESULTS / "ink" / "inputs.json")["tiles"]:
            lo, hi = [np.array(entry[k])[::-1] // 64 for k in ("lo", "hi")]
            occupied.update(product(*(range(i, j + 1) for i, j in zip(lo, hi))))
    nearby = set()
    dims = np.minimum(reg["source_shape_zyx"], reg["target_shape_zyx"])[::-1]
    seed = SEED + int(sample[5:], 16)
    rng = np.random.default_rng(seed)
    rows = []
    eligible = {}
    with ZipFile(BUNDLES / mask_data["archive"]) as archive:
        groups = []
        for item in sorted(mask_data["grids"], key=lambda row: row["segment"]):
            segment = item["segment"]
            flags = load_mask(item)
            src, _ = load_grid(CACHE / sample / segment)
            dst, _ = zip_grid(archive, item)
            if src.shape != dst.shape or not np.array_equal(valid_mask(dst), flags > 0):
                raise ValueError("Geometry and mask disagree")
            rc, cells = candidates(src, flags, dims, previous, field)
            eligible[segment] = len(rc)
            group = []
            for i in rng.permutation(len(rc)):
                r, c = map(int, rc[i])
                group.append(
                    dict(
                        segment=segment,
                        rc=[r, c],
                        source=src[r, c].tolist(),
                        selected=dst[r, c].tolist(),
                        block_zyx=cells[i].tolist(),
                        flags=int(flags[r, c]),
                    )
                )
            groups.append(group)
    # Draw the primary sample for ALL grids before any enrichment.
    for arm, limit in [
        ("primary", PER_GRID),
        ("signal_only", STRESS),
        ("missing_signal", STRESS),
    ]:
        for group in groups:
            count = 0
            for row in group:
                flags = row["flags"]
                if arm == "signal_only" and flags != 13:
                    continue
                if arm == "missing_signal" and flags & 12 == 12:
                    continue
                block = tuple(row["block_zyx"])
                if fresh(block, occupied, nearby):
                    rows.append(dict(arm=arm, **row))
                    occupied.update(chunks(block))
                    nearby.add(block)
                    count += 1
                    if count == limit:
                        break
    return dict(
        sample=sample,
        source=reg["old_id"],
        target=reg["new_id"],
        model=model,
        seed=seed,
        eligible_before_chunk_exclusions=eligible,
        sites=rows,
    )


def check_plan(sample, doc):
    """Offline disjointness checks against the stored chunk exclusion set."""
    if doc["sample"] != sample or not doc["sites"]:
        raise ValueError("Wrong or empty plan")
    occupied = {tuple(x) for x in read(EXCLUSIONS)[sample]}
    nearby = set()
    for row in doc["sites"]:
        block = tuple(row["block_zyx"])
        if not fresh(block, occupied, nearby):
            raise ValueError("Repeated or previously used neighbourhood")
        if (
            np.max(
                np.abs(np.array(row["source"]) - (64 * np.array(block[::-1]) + 31.5))
            )
            > 10
        ):
            raise ValueError("Wrong vertex for block")
        occupied.update(chunks(block))
        nearby.add(block)


def path_for(sample):
    return ROOT / (sample + "-plan.json")


def verify_freeze():
    lock = read(ROOT / "freeze.json")
    if lock["baseline"] != V2 or set(lock["files"]) != {
        str(p.relative_to(HERE)) for p in inputs()
    }:
        raise ValueError("Incorrect input manifest")
    for rel, h in lock["files"].items():
        if digest(HERE / rel) != h:
            raise ValueError("Changed frozen input " + rel)


def inputs():
    return [
        MASKS,
        EXCLUSIONS,
        PROTOCOL,
        ROOT / "possible-blank.json",
        RESULTS / "ink" / "inputs.json",
        HERE / "mesh_sources.json",
        EXTRA,
        RESULTS / "expansion" / "sources.json",
        HERE / "coverage_plan.py",
        HERE / "coverage_measure.py",
        HERE / "register.py",
        HERE / "field_test.py",
        HERE / "transfer.py",
        HERE / "selection.py",
        HERE / "refine.py",
        HERE / "expand_models.py",
        HERE / "probes.py",
        HERE / "selected_support.py",
        *[path_for(s) for s in SAMPLES],
        *[RESULTS / "validation" / (s + "-plan.json") for s in SAMPLES],
        *[
            RESULTS / (s + ".json")
            if s in PAIRS
            else RESULTS / "expansion" / (s + ".json")
            for s in SAMPLES
        ],
        *[
            RESULTS / "expansion" / "transforms" / (s + "-selected.json")
            for s in SAMPLES
            if s not in PAIRS
        ],
    ]


if __name__ == "__main__":
    from collections import Counter

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--freeze",
        action="store_true",
        help="Lock the protocol, evaluation code and plans before measuring",
    )
    args = ap.parse_args()
    for sample in SAMPLES:
        doc = plan(sample)
        check_plan(sample, doc)
        write_once(path_for(sample), doc)
        print(
            sample,
            len(doc["sites"]),
            dict(Counter((r["arm"], r["flags"]) for r in doc["sites"])),
            flush=True,
        )
    if args.freeze:
        write_once(
            ROOT / "freeze.json",
            dict(
                baseline=V2,
                files={str(p.relative_to(HERE)): digest(p) for p in inputs()},
            ),
        )
        verify_freeze()
