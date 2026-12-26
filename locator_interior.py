# SPDX-License-Identifier: MIT
"""Post hoc sensitivity check. Hold the rim fixed on already chosen fields.

This reads the frozen placement outcomes and replays two synthetic edits in
memory. It never chooses a replacement patch or reads CT. The whole-field
result comes from the primary benchmark, not from either of these probes.
"""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from field_locator import RADII, RESULTS, box, extent, fits
from field_project import check, read
from field_return import apply, numeric_id
from inspect_surface import (
    IN_HULL,
    LABELS,
    NEW_SIGNAL,
    OLD_SIGNAL,
    OPEN,
    REQUIRED,
    get_grid,
)
from locator_requests import save

METHODS = ("exact", "nearest", "locator")
PROBES = ("target_only", "interior_only")


def strict(q, outcome):
    """Require an eligible box and the original target strictly inside the field."""
    if not outcome or outcome[1] in ("CT limits", "Precision"):
        return False
    k, i, j = outcome[0]
    return i - k < q[0] < i + k and j - k < q[1] < j + k


def probe(info, xyz, limits, q, pick):
    k, i, j = pick
    r, c = i - k, j - k
    patch = xyz[r : i + k + 1, c : j + k + 1]
    low, size = box(patch.min((0, 1)), patch.max((0, 1)))
    local = patch - low.astype("f4")
    check(
        fits(low, size, limits) and np.array_equal(local + low.astype("f4"), patch),
        "Invalid or inexact field",
    )
    spec = {
        "sample": info["sample"],
        "segment": info["segment"],
        "target": info["target"],
        "scale": info["scale"],
        "surface": "probe",
        "volume": "crop",
        "local_shape_rc": list(patch.shape[:2]),
        "grid_origin_rc": [r, c],
        "origin_xyz": low.tolist(),
        "shape_zyx": size[::-1].tolist(),
        "parent_files": {},
    }
    meta = {
        "uuid": numeric_id(spec),
        "name": spec["surface"],
        "scale": spec["scale"],
        "coordinates": {"volume_uuid": spec["volume"], "scale_factor": 1.0},
        "tiff_dimensions": spec["local_shape_rc"][::-1],
    }
    failures = {}
    for name in PROBES:
        mask = np.zeros(local.shape[:2], dtype=bool)
        if name == "target_only":
            mask[q[0] - r, q[1] - c] = True
        else:
            mask[1:-1, 1:-1] = True
        edited = local.copy()
        edited[..., 2][mask] += np.float32(0.5)
        try:
            lifted, receipt = apply(spec, xyz, local, edited, meta, include_rim=False)
        except ValueError as exc:
            failures[name] = str(exc)
            continue
        expected = xyz.copy()
        expected[r : i + k + 1, c : j + k + 1, 2][mask] += np.float32(0.5)
        check(
            not receipt["boundary_moved"]
            and receipt["changed"] == int(mask.sum())
            and np.array_equal(lifted, expected),
            "Unexpected returned edit",
        )
    return failures


def ring(flags, codes, pick):
    """Find the first failed control or cell of the square plus one exterior step."""
    k, i, j = pick
    r, c = i - k - 1, j - k - 1
    a, b = i + k + 2, j + k + 2
    if r < 0 or c < 0 or a > flags.shape[0] or b > flags.shape[1]:
        return "bounds", None
    f = flags[r:a, c:b]
    cells = codes[r : a - 1, c : b - 1]
    if np.any(f != REQUIRED):
        y, x = np.argwhere(f != REQUIRED)[0].tolist()
        v = int(f[y, x])
        causes = [
            key
            for bit, key in (
                (IN_HULL, "outside_fit_hull"),
                (OLD_SIGNAL, "old_signal_unconfirmed"),
                (NEW_SIGNAL, "new_signal_unconfirmed"),
            )
            if not v & bit
        ]
        return "control", {
            "reason": "+".join(causes) if v else "hole",
            "control_rc": [r + y, c + x],
            "flags": v,
        }
    if np.any(cells != OPEN):
        y, x = np.argwhere(cells != OPEN)[0].tolist()
        return "cell", {
            "reason": LABELS[int(cells[y, x])],
            "cell_top_left_rc": [r + y, c + x],
        }
    return None, None


def older_only(flags, codes, q, pick, rejected):
    """Explain a prior-only return in this cohort. Keep the frozen search unchanged."""
    kind, point = ring(flags, codes, pick)
    check(kind in ("control", "cell"), "Expected an incomplete support ring")
    for k in RADII:
        for i in range(q[0] - k + 1, q[0] + k):
            for j in range(q[1] - k + 1, q[1] + k):
                problem, _ = ring(flags, codes, (k, i, j))
                check(problem is not None, "A support-only explanation is insufficient")
                rejected[problem] += 1
    return {"nearest": pick, **point}


def evaluate():
    evidence = (RESULTS / "outcomes.json").read_bytes()
    rows = json.loads(evidence)["rows"]
    requests = read(RESULTS / "requests.json")["rows"]
    counts = {key: Counter() for key in METHODS}
    rejected = Counter()
    losses, failures = [], []
    supported = 0
    for row, original in zip(rows, requests, strict=True):
        s, g = row["sample"], row["segment"]
        check((s, g) == (original["sample"], original["segment"]), "Wrong grid order")
        info, xyz, flags, codes = get_grid(s, g, cells=8)
        limits = extent(info)
        for entry, q in zip(row["records"], original["queries"], strict=True):
            check(
                entry["q"] == q and int(flags[tuple(q)]) == entry["flags"],
                "Changed query or support",
            )
            if entry["flags"] != REQUIRED:
                continue
            supported += 1
            address = {"sample": s, "segment": g, "q": q}
            tested = {}
            for key in METHODS:
                outcome = entry[key]
                if not strict(q, outcome):
                    continue
                pick, status = outcome
                counts[key]["strict"] += 1
                counts[key]["reported_whole_field"] += int(status == "OK")
                if tuple(pick) not in tested:
                    tested[tuple(pick)] = probe(info, xyz, limits, q, pick)
                refused = tested[tuple(pick)]
                for name in PROBES:
                    counts[key][name] += int(name not in refused)
                if refused:
                    failures.append({**address, "method": key, "refused": refused})
                if key == "nearest" and status == "OK" and not entry["locator"]:
                    losses.append(
                        {**address, **older_only(flags, codes, q, pick, rejected)}
                    )
    return {
        "analysis": "Post hoc. Synthetic +0.5 voxel Z edits with the rim held fixed.",
        "outcomes_sha256": sha256(evidence).hexdigest(),
        "supported_requests": supported,
        "include_rim": False,
        "methods": counts,
        "probe_failures": failures,
        "nearest_only": {
            "n": len(losses),
            "first_ring_defect": Counter(x["reason"] for x in losses),
            "all_candidate_rejections": rejected,
            "requests": losses,
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="A new JSON file")
    args = p.parse_args()
    if (
        args.output.exists()
        or args.output.is_symlink()
        or not args.output.parent.is_dir()
    ):
        p.error("Choose a new output in an existing directory")
    save(args.output, evaluate())


if __name__ == "__main__":
    main()
