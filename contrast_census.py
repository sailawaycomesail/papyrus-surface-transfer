# SPDX-License-Identifier: MIT
"""Inspect native fine CT at all 82 PHerc0343P fields flagged by paired_gap.

The default replay uses the bundled crops. --cache also compares every crop
with its original pinned byte blocks. No mode downloads data.
"""

from __future__ import annotations

import argparse
import io
import itertools
import json
import sys
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile

import fieldmap_build as build
import fieldmap_index as idx
import fine_reader as raw
import numpy as np
import paired_gap as gap
from field_return import LIMIT, require
from local_source import checked, digest

ROOT = Path(__file__).resolve().parent / "results/contrast"
PINS = {
    "inputs.json": "c181a5e0524dff436a6aa228843bc5dc202388309cc7023dec261edd5b56653b",
    "results.json": "9d43d3d3ca029536ccc026ab869302f9445afe7cdbc6c47640d7c76935bb7f2c",
    "cubes.npz": "7589e0ec9ef5f69e26b286f0c11f06a80492ff210f74d6b03f2014001022b649",
}
GAP_PIN = "6b8e08078319a00ca510326bed897cb36f7cd4b66fdb5ed667fb32b0ea6de09e"
TRIAL_PIN = "9fea7938cc1560e529adb82c9e017dbccce5d0ea32432af5bae9d1afe0670d02"
EXAMPLES_PIN = "610b91f75bf4d4131059d469a484a7b53850c8c60c315c8671221a5c923eae0e"
ROSTER_PIN = "1baaffbe6c6e87479b812c7b07dd6f8329fb95ba9655b82dee04649cf572978e"
OFF = np.indices((13, 13, 13)).reshape(3, -1).T.astype("i8") - 6
S = 2**16  # All stored control coordinates here are exact multiples of 1/S.
PITCH = 2.215


def encoded(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _prior():
    """All earlier published source hashes that can intersect the planned boxes."""
    pins = build.known_pins()
    trial = json.loads(checked(gap.REFERENCE.with_name("fine-sources.json"), TRIAL_PIN))
    for key, h in trial["sha256"].items():
        require(pins.setdefault(key, h) == h, "Incompatible earlier CT receipts")
    require(
        pins.pop(raw.HEADER) == raw.HEADER_PIN and len(pins) == 807,
        "Prior inventory mismatch",
    )
    return pins


def _keys(lo, hi):
    """Source objects for an unpadded, half-open box in the native fine volume."""
    lo, hi = np.array(lo), np.array(hi)
    require(np.all((lo >= 0) & (lo < hi) & (hi <= raw.SHAPE)), "Box leaves fine scan")
    axes = [
        range(int(a) // 128, (int(b) - 1) // 128 + 1)
        for a, b in zip(lo, hi, strict=True)
    ]
    return {raw.PREFIX + f"{z}/{y}/{x}" for z, y, x in itertools.product(*axes)}


def _costs(fields, addresses, prior):
    """Recompute the three strategies specified before the additional reads."""
    result = {}
    for mode in ("all", "unresolved", "center"):
        rows = [f for f in fields if mode != "unresolved" or f["prior_status"] == mode]
        ids = {
            k
            for f in rows
            for k in (f["addresses"][12:13] if mode == "center" else f["addresses"])
        }
        needed = {k for i in ids for k in addresses[i]["objects"]}
        boxes = [
            _keys(f["origin_zyx"], np.add(f["origin_zyx"], f["shape_zyx"]))
            for f in rows
        ]
        union = set.union(*boxes)
        new = sorted(needed - prior.keys())
        result[mode] = {
            "rows": len(rows),
            "rounded_addresses": len(ids),
            "required": sorted(needed),
            "reused": sorted(needed & prior.keys()),
            "new": new,
            "cold_bytes": raw.HEADER_BYTES + len(needed) * raw.CHUNK_BYTES,
            "target_bytes": len(new) * raw.CHUNK_BYTES,
            "crop_distinct": len(union),
            "crop_new": len(union - prior.keys()),
            "crop_naive": sum(map(len, boxes)),
            "crop_cold_bytes": raw.HEADER_BYTES + len(union) * raw.CHUNK_BYTES,
            "crop_target_bytes": len(union - prior.keys()) * raw.CHUNK_BYTES,
        }
    return result


def roster(cubes):
    """Regenerate the locked plan, reading gray levels only where previously covered."""
    require(
        cubes.shape == (223, 13, 13, 13) and cubes.dtype == np.uint8, "Wrong cube array"
    )
    prior = _prior()
    selection = json.loads(checked(gap.REFERENCE, GAP_PIN))
    centers = selection["extremes"]
    triggers = {tuple(v) for v in selection["extreme_controls"]}
    require(
        len(centers) == 82
        and len(triggers) == 12
        and selection["index_sha256"] == idx.INDEX_PIN,
        "Unexpected placement flags",
    )
    plan = idx.load()
    names = sorted(
        {
            (s, r + dr, c + dc)
            for s, r, c in centers
            for dr, dc in itertools.product(range(-2, 3), repeat=2)
        }
    )
    number = {k: i for i, k in enumerate(names)}
    grids = {s: idx.grids(s)["fine"] for s in sorted({k[0] for k in names})}
    addresses = []
    lookup = {}

    def register(zyx):
        zyx = tuple(map(int, zyx))
        if zyx not in lookup:
            lookup[zyx] = len(addresses)
            keys = _keys(np.subtract(zyx, 6), np.add(zyx, 7))
            addresses.append(
                {
                    "zyx": list(zyx),
                    "objects": sorted(keys),
                    "prior_complete": keys <= prior.keys(),
                }
            )
        return lookup[zyx]

    controls = []
    for name in names:
        s, r, c = name
        xyz = grids[s][r, c].astype(float)
        controls.append(
            {
                "name": list(name),
                "xyz": xyz.tolist(),
                "global_address": register(np.rint(xyz[::-1])),
                "trigger": name in triggers,
            }
        )
    fields = []
    for s, r, c in centers:
        require(plan["flags_" + s][r, c] == 0, "Ineligible field")
        low = plan["lower_zyx_" + s][r, c].astype(int)
        shape = plan["shape_zyx_" + s][r, c].astype(int)
        ids = [
            number[s, rr, cc]
            for rr in range(r - 2, r + 3)
            for cc in range(c - 2, c + 3)
        ]
        points = (
            grids[s][r - 2 : r + 3, c - 2 : c + 3].reshape(25, 3)[:, ::-1].astype(float)
        )
        local = (points - low).astype("<f4")
        require(
            np.array_equal(local.astype(float) + low, points)
            and np.all((local >= 6) & (local + 7 <= shape)),
            "Invalid local coordinate",
        )
        keys = [register(q) for q in np.rint(local).astype(int) + low]
        complete = [addresses[k]["prior_complete"] for k in keys]
        flat = [
            ok and bool(np.ptp(cubes[k]) == 0)
            for ok, k in zip(complete, keys, strict=True)
        ]
        fields.append(
            {
                "name": [s, r, c],
                "origin_zyx": low.tolist(),
                "shape_zyx": shape.tolist(),
                "control_ids": ids,
                "addresses": keys,
                "prior_status": "flat"
                if any(flat)
                else "varied"
                if all(complete)
                else "unresolved",
                "prior_complete_mask": "".join("1" if v else "0" for v in complete),
                "prior_flat_mask": "".join("1" if v else "0" for v in flat),
            }
        )
    costs = _costs(fields, addresses, prior)
    # The two historical digests below identify earlier, broader ledgers. Their
    # contents are unnecessary here. The prior evidence within these boxes is public.
    return {
        "base": raw.BASE,
        "prefix": raw.PREFIX,
        "volume": raw.VOLUME,
        "shape_zyx": list(raw.SHAPE),
        "header_sha256": raw.HEADER_PIN,
        "limit": LIMIT,
        "cap": 180 * 1024**2,
        "index_sha256": idx.INDEX_PIN,
        "gap_sha256": GAP_PIN,
        "credit": "Vesuvius Challenge contributors CC BY-NC 4.0. Analysis by OpenAI Codex agents.",
        "prior_ledger_sha256": "611d7379b10aadd61842ee596dc3faef918e08615a9ec2fbccddfa8151bd5cda",
        "prior_map_sha256": "0d842d7befa0497821bfcf29d65a9a64f01a3c952fc41d95951fb2d8f6be6bda",
        "fields": fields,
        "controls": controls,
        "addresses": addresses,
        "costs": costs,
        "selected": "all",
        "targets": costs["all"]["new"],
        "prior_sha256": {k: prior[k] for k in costs["all"]["reused"]},
    }


def _link(meta, cubes):
    """Bind all published coordinates, addresses and source references to the plan."""
    plan = roster(cubes)
    require(
        digest(encoded(plan)) == meta["roster_sha256"] == ROSTER_PIN,
        "Changed acquisition roster",
    )
    for k in (
        "base",
        "prefix",
        "volume",
        "shape_zyx",
        "header_sha256",
        "index_sha256",
        "gap_sha256",
        "credit",
        "limit",
        "controls",
        "fields",
    ):
        require(meta[k] == plan[k], "Inconsistent input " + k)
    require(
        meta["source_level"] == 0
        and meta["source_bytes"] == raw.CHUNK_BYTES
        and meta["pitch_um"] == PITCH
        and LIMIT == 4,
        "Wrong fine scan units",
    )
    for record, addr, cube in zip(
        plan["addresses"], meta["addresses"], cubes, strict=True
    ):
        record["objects"] = [k.removeprefix(raw.PREFIX) for k in record["objects"]]
        require(
            addr == {**record, "sha256": digest(cube.tobytes())},
            "Wrong native cube, source or address",
        )
    pins = {raw.PREFIX + k: v for k, v in meta["sha256"].items()}
    require(
        sorted(pins) == plan["costs"]["all"]["required"]
        and len(pins) == 114
        and plan["prior_sha256"].items() <= pins.items(),
        "Unverified CT inventory",
    )
    # The earlier inspection used native 13³ cubes at two of these same fields.
    samples = json.loads(checked(gap.REFERENCE.with_name("samples.json"), EXAMPLES_PIN))
    matched = 0
    for f in meta["fields"]:
        key = "-".join(map(str, f["name"])) + "/base-cubes.u8"
        if key in samples["files"]:
            data = cubes[f["addresses"]].tobytes()
            require(
                samples["files"][key] == {"size": len(data), "sha256": digest(data)},
                "Earlier inspection differs",
            )
            matched += 1
    require(matched == 2, "Missing paired examples")


def from_cache(meta, cache):
    """Reconstruct every neighborhood by reading each native block exactly once."""
    cache = Path(cache)
    require(cache.is_dir(), "Supply an existing fine CT cache")
    pins = {raw.PREFIX + k: v for k, v in meta["sha256"].items()}
    pins[raw.HEADER] = raw.HEADER_PIN
    reader = raw.Reader(cache, workers=1, budget=0, pins=pins)
    centers = np.array([a["zyx"] for a in meta["addresses"]], dtype=int)
    coords = (centers[:, None, :] + OFF).reshape(-1, 3)
    require(np.all((coords >= 0) & (coords < raw.SHAPE)), "Unsupported sample")
    shape = tuple((np.asarray(raw.SHAPE) + 127) // 128)
    codes = np.ravel_multi_index(tuple((coords // 128).T), shape)
    order = np.argsort(codes, kind="stable")
    result = np.empty(len(order), "u1")
    for group in np.split(order, np.flatnonzero(np.diff(codes[order])) + 1):
        start = (coords[group[0]] // 128) * 128
        chunk = reader.read(start, start + 128)
        result[group] = chunk[tuple((coords[group] % 128).T)]
    require(reader.reads == pins, "Incomplete source cache verification")
    return result.reshape(-1, 13, 13, 13)


def motion_masks(center_zyx, pos_xyz):
    """Return positive trilinear support and attainable integer points in a 13³ crop.

    At integer v the separable tent weight is positive on v+(-1,1)^3.
    Its support intersects the ball iff the squared distance to that box is
    strictly below 4^2. All coordinates in this trial are exact multiples of 1/S.
    """
    center_zyx = np.asarray(center_zyx)
    p = np.asarray(pos_xyz, dtype=float)
    require(
        center_zyx.shape == p.shape == (3,)
        and center_zyx.dtype.kind in "iu"
        and np.isfinite(p).all(),
        "Expected one native XYZ and integer ZYX address",
    )
    p = p[::-1]
    residual = p - center_zyx
    require(
        np.max(abs(residual)) <= 0.5 and np.array_equal(np.rint(S * p), S * p),
        "Wrong native center or precision",
    )
    d = abs(OFF * S - np.rint(S * residual).astype("i8"))
    hit = (np.maximum(d - S, 0) ** 2).sum(1) < (4 * S) ** 2
    within = (d**2).sum(1) <= (4 * S) ** 2
    require(np.max(abs(OFF[hit])) <= 5 and np.all(hit[within]), "Bad support radius")
    return hit.reshape(13, 13, 13), within.reshape(13, 13, 13)


def signature(center_zyx, pos_xyz, cube):
    """Bound samples throughout the four-voxel ball. Keep inconclusive cases explicit."""
    require(
        isinstance(cube, np.ndarray)
        and cube.shape == (13,) * 3
        and cube.dtype == np.uint8,
        "Expected a 13³ byte array",
    )
    hit, within = (mask.ravel() for mask in motion_masks(center_zyx, pos_xyz))
    a = cube.ravel()
    reachable = a[hit]
    sampled = a[within]

    def bounds(x):
        return [int(x.min()), int(x.max())]

    full = bounds(a)
    h = bounds(reachable)
    w = bounds(sampled)
    proof = "fixed" if h[0] == h[1] else "variable" if w[0] != w[1] else "undetermined"
    # Distinct accessible integer values are constructive witnesses. They do
    # not imply that the complete mesh would satisfy geometric edit constraints.
    witnesses = []
    if proof == "variable":
        for k in (sampled.argmin(), sampled.argmax()):
            witnesses.append(
                {
                    "xyz": (np.array(center_zyx) + OFF[within][k])[::-1].tolist(),
                    "value": int(sampled[k]),
                }
            )
    return {
        "minmax": full,
        "flat": full[0] == full[1],
        "positive_corner_bounds": h,
        "corners": int(hit.sum()),
        "integer_bounds": w,
        "motion": proof,
        "witnesses": witnesses,
    }


def marks(a):
    return {
        "n": len(a),
        "flat": sum(q["flat"] for q in a),
        "varying": sum(not q["flat"] for q in a),
        "unknown": 0,
        "flat_values": dict(Counter(str(q["minmax"][0]) for q in a if q["flat"])),
        "motion": dict(Counter(q["motion"] for q in a)),
    }


def field_counts(rows):
    out = {"fields": len(rows), "fully_known": len(rows), "unknown": 0}
    for label, k in [("flat", "flat_slots"), ("fixed_motion", "fixed_slots")]:
        a = [len(r[k]) for r in rows]
        out[label] = {
            "any": sum(v > 0 for v in a),
            "all": sum(v == 25 for v in a),
            "none": a.count(0),
            "center": sum(12 in r[k] for r in rows),
            "slots": sum(a),
            "histogram": dict(Counter(str(v) for v in a)),
        }
    return out


def analyze(m, box):
    require(
        box.shape == (len(m["addresses"]), 13, 13, 13) and box.dtype == np.uint8,
        "Invalid CT cubes",
    )
    for a, cube in zip(m["addresses"], box, strict=True):
        require(a["sha256"] == digest(cube.tobytes()), "Cube bytes differ")
    ctrl = []
    fields = []
    seen = {}
    for c in m["controls"]:
        k = c["global_address"]
        require(
            np.array_equal(np.rint(c["xyz"][::-1]), m["addresses"][k]["zyx"]),
            "Global rounding mismatch",
        )
        q = signature(m["addresses"][k]["zyx"], c["xyz"], box[k])
        q.update(
            name=c["name"],
            trigger=c["trigger"],
            prior=m["addresses"][k]["prior_complete"],
        )
        ctrl.append(q)
    for f in m["fields"]:
        s, r, c = f["name"]
        origin = np.array(f["origin_zyx"])
        slots = []
        for j, (i, k) in enumerate(zip(f["control_ids"], f["addresses"], strict=True)):
            raw = m["controls"][i]
            a = m["addresses"][k]
            require(
                raw["name"] == [s, r + j // 5 - 2, c + j % 5 - 2], "Wrong grid address"
            )
            local = np.array(raw["xyz"][::-1]) - origin
            require(
                np.array_equal(np.rint(local) + origin, a["zyx"]), "Wrong crop rounding"
            )
            if (i, k) not in seen:
                seen[i, k] = signature(a["zyx"], raw["xyz"], box[k])
            q = seen[i, k]
            require(
                q["motion"] == ctrl[i]["motion"]
                and q["positive_corner_bounds"] == ctrl[i]["positive_corner_bounds"],
                "Inconsistent motion certificate",
            )
            if a["prior_complete"]:
                require(
                    f["prior_complete_mask"][j] == "1"
                    and bool(int(f["prior_flat_mask"][j])) == q["flat"],
                    "Changed earlier evidence",
                )
            else:
                require(f["prior_complete_mask"][j] == "0", "Lost prior coverage")
            slots.append(q)
        fields.append(
            {
                "name": f["name"],
                "prior_status": f["prior_status"],
                "flat_slots": [j for j, q in enumerate(slots) if q["flat"]],
                "fixed_slots": [
                    j for j, q in enumerate(slots) if q["motion"] == "fixed"
                ],
                "varied_slots": [
                    j for j, q in enumerate(slots) if q["motion"] == "variable"
                ],
                "unresolved_motion": [
                    j for j, q in enumerate(slots) if q["motion"] == "undetermined"
                ],
            }
        )
    require(
        len(ctrl) == 222 and len(fields) == 82 and len(seen) == len(box) == 223,
        "Unexpected roster",
    )
    result = {}
    for name in ["all", *sorted({q["name"][0] for q in ctrl})]:
        cs = [q for q in ctrl if name == "all" or q["name"][0] == name]
        fs = [q for q in fields if name == "all" or q["name"][0] == name]
        result[name] = {
            "controls": marks(cs),
            "triggers": marks([q for q in cs if q["trigger"]]),
            "previously_observed": marks([q for q in cs if q["prior"]]),
            "newly_complete": marks([q for q in cs if not q["prior"]]),
            "fields": field_counts(fs),
            "previously_unresolved": field_counts(
                [q for q in fs if q["prior_status"] == "unresolved"]
            ),
        }
    return {"summary": result, "controls": ctrl, "fields": fields}


def cell_support(center_zyx, pos_xyz):
    """Independent check. Find open unit cells meeting the ball, then mark their corners."""
    p = np.array(pos_xyz, float)[::-1] - center_zyx + 6
    cells = np.indices((12, 12, 12)).reshape(3, -1).T
    distance = np.clip(p, cells, cells + 1) - p
    touched = cells[np.einsum("ij,ij->i", distance, distance) < LIMIT**2]
    active = np.zeros((13, 13, 13), bool)
    for corner in np.ndindex(2, 2, 2):
        active[tuple((touched + corner).T)] = True
    return active


def _crosscheck(meta, cubes, result):
    """Recheck every distinct rounded case and both integer witnesses where applicable."""
    cases = {(i, c["global_address"]) for i, c in enumerate(meta["controls"])}
    for f in meta["fields"]:
        cases.update(zip(f["control_ids"], f["addresses"], strict=True))
    require(len(cases) == 223, "Unexpected number of local rounding cases")
    for i, k in sorted(cases):
        point = np.array(meta["controls"][i]["xyz"], float)
        center = np.array(meta["addresses"][k]["zyx"])
        hits = cell_support(center, point)
        actual, integer = motion_masks(center, point)
        pts = np.moveaxis(np.indices((13,) * 3), 0, -1) + center - 6
        direct = np.sum((pts - point[::-1]) ** 2, axis=-1) <= LIMIT**2
        require(
            np.array_equal(hits, actual) and np.array_equal(integer, direct),
            "Motion masks differ",
        )
        values = cubes[k][hits]
        measured = result["controls"][i]
        require(
            [int(cubes[k][direct].min()), int(cubes[k][direct].max())]
            == measured["integer_bounds"]
            and int(hits.sum()) == measured["corners"]
            and [int(values.min()), int(values.max())]
            == measured["positive_corner_bounds"],
            "Cell enumeration disagrees with point support",
        )
        # Integer-voxel witnesses give the actual signal at those points.
        if measured["motion"] == "fixed":
            require(
                np.ptp(values) == 0 and not measured["witnesses"],
                "Invalid fixed-value proof",
            )
            continue
        samples = measured["witnesses"]
        require(
            len(samples) == 2 and samples[0]["value"] != samples[1]["value"],
            "Unresolved motion",
        )
        for w in samples:
            xyz = np.asarray(w["xyz"], int)
            q = tuple(xyz[::-1] - center + 6)
            require(
                np.linalg.norm(xyz - point) <= LIMIT
                and hits[q]
                and cubes[k][q] == w["value"],
                "Unreachable witness",
            )


def load(cache=None):
    """Load and check the manifest, native crops and recomputed report, in that order."""

    def artifact(name):
        return checked(ROOT / name, PINS[name])

    meta = json.loads(artifact("inputs.json"))
    with np.load(io.BytesIO(artifact("cubes.npz")), allow_pickle=False) as z:
        require(z.files == ["cubes"], "Unexpected archive members")
        cubes = z["cubes"]
    _link(meta, cubes)
    if cache is not None:
        require(
            np.array_equal(from_cache(meta, cache), cubes),
            "Native cache differs from crops",
        )
    result = analyze(meta, cubes)
    require(
        encoded(result) == artifact("results.json"),
        "Changed measurement or control order",
    )
    _crosscheck(meta, cubes, result)
    return meta, cubes, result


def verify(cache=None):
    """Recompute all eight segments' placement warnings and the targeted CT census."""
    selection = gap.verify()
    meta, cubes, result = load(cache)
    observed = result["summary"]["all"]
    fields = observed["fields"]["flat"]
    return {
        "verified": True,
        "volume": meta["volume"],
        "planner_centers": selection["centers"],
        "fields": len(meta["fields"]),
        "field_slots": 25 * len(meta["fields"]),
        "controls": len(meta["controls"]),
        "native_cubes": len(cubes),
        "source_blocks_read": len(meta["sha256"]) if cache is not None else 0,
        "flat_controls": observed["controls"]["flat"],
        "flat_centers": fields["center"],
        "fields_with_flat_control": fields["any"],
        "fields_flat_everywhere": fields["all"],
        "motion": observed["controls"]["motion"],
    }


def field_text(result, segment, row, column):
    """Read a field by absolute parent address. Slots run in row-major order."""
    field = next(
        (f for f in result["fields"] if f["name"] == [segment, row, column]), None
    )
    require(
        field is not None,
        "Outside the 82-field roster. See --list for available centers.",
    )
    grid = np.full((5, 5), "?", dtype="<U3")
    grid.flat[field["fixed_slots"]] = "31"
    grid.flat[field["varied_slots"]] = "+"
    lines = [
        f"{segment}  ({row}, {column})    {len(field['flat_slots'])} of 25 flat",
        "     " + "".join(f"{c:5}" for c in range(column - 2, column + 3)),
    ]
    for r, entries in enumerate(grid, row - 2):
        lines.append(f"{r:4} " + "".join(f"{v:>5}" for v in entries))
    lines.extend(
        [
            "31   Constant sample for every point displacement up to four voxels.",
            " +   Two integer locations in that ball have different CT values.",
            "This does not establish tissue identity or predict whether a mesh edit will pass.",
        ]
    )
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument(
        "--verify",
        action="store_true",
        help="Rebuild the placement flags and verify all measurements (default)",
    )
    group.add_argument(
        "--field",
        nargs=3,
        metavar=("SEGMENT", "ROW", "COLUMN"),
        help="Show a 5 × 5 table of control results",
    )
    group.add_argument(
        "--list",
        action="store_true",
        help="List every study field, center and flat-control count",
    )
    group.add_argument(
        "--roster",
        action="store_true",
        help="Reconstruct the original acquisition roster as JSON on stdout",
    )
    cli.add_argument(
        "--cache",
        type=Path,
        metavar="DIR",
        help="Also compare all cubes with the original native blocks in an existing fine_reader cache",
    )
    args = cli.parse_args()
    try:
        if not (args.field or args.list or args.roster):
            print(json.dumps(verify(args.cache), indent=2))
            return
        _, cubes, result = load(args.cache)
        if args.roster:
            sys.stdout.buffer.write(encoded(roster(cubes)))
        elif args.field:
            s, r, c = args.field
            print(field_text(result, s, int(r), int(c)))
        else:
            print("Segment         Row  Col  Flat/25  Center  Prior field finding")
            for f in result["fields"]:
                s, r, c = f["name"]
                status = "flat" if 12 in f["flat_slots"] else "varied"
                print(
                    f"{s} {r:4d} {c:4d} {len(f['flat_slots']):7d}  {status:>7}  {f['prior_status']}"
                )
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
