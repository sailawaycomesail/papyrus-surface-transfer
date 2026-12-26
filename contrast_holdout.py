# SPDX-License-Identifier: MIT
"""Replay eight geometry-selected PHerc0343P constant-cube checks. Offline by default."""

import argparse
import hashlib
import json
import zipfile
from io import BytesIO
from itertools import product
from pathlib import Path

import fieldmap_index as index
import fine_reader as raw
import numpy as np
from field_return import require

ROOT = Path(__file__).resolve().parent / "results/contrast/holdout"
GAPS = Path(index.__file__).resolve().parent / "results/paired/gap.json"
SEED = "pherc0343p-contrast-holdout-1"
CAP = 20
RESERVED = ("20250511003658", 131, 78)
SHAPE = (25, 13, 13, 13)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def chunks(lo, hi):
    """128-cube keys intersecting a nonempty, half-open box in ZYX."""
    return set(
        product(
            *(
                range(int(a) // 128, (int(b) - 1) // 128 + 1)
                for a, b in zip(lo, hi, strict=True)
            )
        )
    )


def halo(keys):
    return {
        (z + a, y + b, x + c)
        for z, y, x in keys
        for a, b, c in product(range(-1, 2), repeat=3)
    }


def crop(d, s, r, c):
    lo = d["lower_zyx_" + s][r, c]
    shape = d["shape_zyx_" + s][r, c]
    return lo, shape, chunks(lo, lo + shape)


def centers(original, lo, shape):
    """Round the unedited float32 TIFXYZ after subtracting the crop origin."""
    xyz = original.astype(np.float64).reshape(25, 3)
    origin = lo[::-1]
    local = (xyz - origin).astype("<f4")
    require(
        np.array_equal(local.astype(float) + origin, xyz), "Loss in local conversion"
    )
    zyx = np.rint(local).astype(int)[:, ::-1] + lo
    require(
        (zyx - 6 >= lo).all() and (zyx + 7 <= lo + shape).all(), "Cube outside crop"
    )
    return zyx


def boxes(rows):
    return [
        [(p - 6).tolist(), (p + 7).tolist()]
        for row in rows
        for p in np.asarray(row["rounded_zyx"])
    ]


def distance(a, b):
    """Minimum Chebyshev distance between source chunk indices."""
    return int(
        np.abs(np.array(sorted(a))[:, None, :] - np.array(sorted(b))).max(axis=2).min()
    )


def make_plan(history):
    d = index.load()
    old = set(map(tuple, history["chunks_zyx"]))
    require(
        history["sample"] == "PHerc0343P"
        and history["volume"] == raw.VOLUME
        and history["chunk_edge"] == raw.SIDE == 128
        and history["level"] == 0
        and len(old) == 885
        and sorted(old) == list(map(tuple, history["chunks_zyx"])),
        "Wrong history",
    )
    reserve_lo, reserve_shape, reserve = crop(d, *RESERVED)
    blocked = halo(old | reserve)
    warnings = set(map(tuple, json.loads(GAPS.read_bytes())["extremes"]))
    require(len(warnings) == 82, "Unexpected warning count")
    rows = []
    chosen = set()
    for s in sorted(map(str, d["segments"])):
        fine = index.grids(s)["fine"]
        ok = (d["flags_" + s] == 0) & (d["caution_" + s] == 0)
        order = sorted(
            (sha(f"{SEED}/{s}/{r}/{c}".encode()), r, c)
            for r, c in np.argwhere(ok).tolist()
            if (s, r, c) not in warnings
        )
        for rank, (ticket, r, c) in enumerate(order, 1):
            lo, shape, whole = crop(d, s, r, c)
            if not blocked.isdisjoint(whole):
                continue
            zyx = centers(fine[r - 2 : r + 3, c - 2 : c + 3], lo, shape)
            needed = set().union(*(chunks(p - 6, p + 7) for p in zyx))
            require(needed <= whole, "Incomplete envelope")
            if len(needed) > CAP:
                continue
            rows.append(
                {
                    "segment": s,
                    "center_rc": [r, c],
                    "ticket": ticket,
                    "rank": rank,
                    "candidates": len(order),
                    "lower_zyx": lo.tolist(),
                    "shape_zyx": shape.tolist(),
                    "rounded_zyx": zyx.tolist(),
                    "full_chunks": len(whole),
                    "support_chunks": len(needed),
                    "chunks_zyx": [list(v) for v in sorted(needed)],
                    "distance_prior": distance(whole, old),
                    "distance_reserved": distance(whole, reserve),
                    "distance_previous_selection": distance(whole, chosen)
                    if chosen
                    else None,
                }
            )
            blocked.update(halo(whole))
            chosen.update(whole)
            break
        else:
            raise ValueError(f"No qualifying crop for {s}")
    request = raw.prepare(boxes(rows))
    require(
        len(rows) == 8
        and request["chunk_count"] == sum(x["support_chunks"] for x in rows),
        "Not eight separate fields",
    )
    return {
        "seed": SEED,
        "history_chunks": len(old),
        "reserved": list(RESERVED),
        "reserved_chunks": len(reserve),
        "reserved_lower_zyx": reserve_lo.tolist(),
        "reserved_shape_zyx": reserve_shape.tolist(),
        "reserved_additional": len(reserve - old),
        "history_and_reserved": len(old | reserve),
        "full_chunks": len(chosen),
        "support_chunks": request["chunk_count"],
        "request_sha256": sha(pack(request)),
        "rows": rows,
    }


def pack(obj):
    return (
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("utf-8")


def support(rounded):
    """Account for every voxel of every cube in native integer coordinates."""
    points = np.asarray(rounded)
    require(
        points.shape == (25, 3) and points.dtype.kind in "iu",
        "Need 25 integer ZYX addresses",
    )
    require(
        (points >= 6).all() and (points <= np.asarray(raw.SHAPE) - 7).all(),
        "Cube at scan boundary",
    )
    delta = np.indices(SHAPE[1:]).reshape(3, -1).T - 6
    parts = {}
    for j, p in enumerate(points.astype(np.int64)):
        coords = (delta + p) // 128
        for key in chunks(p - 6, p + 7):
            locations = np.flatnonzero((coords == key).all(axis=1))
            parts.setdefault(key, {})[j] = locations
    return parts


def greedy(cubes, rounded, *, limit=None):
    """Simulate cold, complete source availability with an optional chunk budget."""
    require(
        cubes.shape == SHAPE and cubes.dtype == np.uint8, "Wrong cube type or shape"
    )
    require(limit is None or (type(limit) is int and limit >= 0), "Invalid limit")
    parts = support(rounded)
    order = []
    observed = [None] * 25
    values = cubes.reshape(25, -1)
    while True:
        left = [sum(j in slots for slots in parts.values()) for j in range(25)]
        decision = [
            "varying"
            if bounds and bounds[1] > bounds[0]
            else "unknown"
            if count
            else "flat"
            for bounds, count in zip(observed, left, strict=True)
        ]
        if "flat" in decision:
            status, stop = "flat present", "constant witness"
            break
        if "unknown" not in decision:
            status, stop = "variation throughout", "all"
            break
        if len(order) == limit:
            status, stop = "unresolved", "budget"
            break

        def priority(k, decision=decision, left=left):
            active = [j for j in parts[k] if decision[j] == "unknown"]
            return (
                -sum(left[j] == 1 for j in active),
                -len(active),
                -sum(parts[k][j].size for j in active),
                k,
            )

        choice = min(parts, key=priority)
        order.append(list(choice))
        for j, indices in parts.pop(choice).items():
            read = values[j, indices]
            lo, hi = observed[j] or (256, -1)
            observed[j] = [min(lo, int(read.min())), max(hi, int(read.max()))]

    return {
        "status": status,
        "stop": stop,
        "decision": decision,
        "observed_range": observed,
        "inspected_zyx": order,
    }


def score(row, cubes):
    """Independent complete-byte reference and two screens on exactly that field."""
    outcome = greedy(cubes, row["rounded_zyx"])
    ranges = [[int(x.min()), int(x.max())] for x in cubes]
    constant = [j for j, (lo, hi) in enumerate(ranges) if lo == hi]
    oracle = bool(constant)
    mid = np.array(row["rounded_zyx"][12])
    needs = len(chunks(mid - 6, mid + 7))
    greedy_cost = len(outcome["inspected_zyx"])
    any_flat = outcome["status"] == "flat present"
    whole = row["full_chunks"]
    return {
        "segment": row["segment"],
        "center_rc": row["center_rc"],
        "raw_sha256": sha(cubes.tobytes()),
        "ranges": ranges,
        "constant_indices": constant,
        "constant_zero": sum(ranges[j][0] == 0 for j in constant),
        "oracle_flat": oracle,
        "center_flat": 12 in constant,
        "greedy": outcome,
        "greedy_correct": outcome["status"] != "unresolved" and any_flat == oracle,
        "greedy_final_control_errors": [
            j
            for j, answer in enumerate(outcome["decision"])
            if answer != "unknown" and (answer == "flat") != (j in constant)
        ],
        "center_correct": (12 in constant) == oracle,
        "chunks": {
            "full": whole,
            "all_cubes": row["support_chunks"],
            "greedy": greedy_cost,
            "center_only": needs,
            "full_if_greedy_passes": greedy_cost if any_flat else whole,
            "full_if_center_passes": needs if 12 in constant else whole,
        },
    }


def summarize(rows, arrays):
    scores = [score(r, arrays[r["segment"]]) for r in rows]
    total = {k: sum(v["chunks"][k] for v in scores) for k in scores[0]["chunks"]}
    return {
        "fields": len(scores),
        "controls": len(scores) * 25,
        "constant_fields": sum(v["oracle_flat"] for v in scores),
        "constant_controls": sum(len(v["constant_indices"]) for v in scores),
        "constant_zero": sum(v["constant_zero"] for v in scores),
        "center_misses": sum(not v["center_correct"] for v in scores),
        "greedy_wrong_or_unresolved": sum(not v["greedy_correct"] for v in scores),
        "greedy_control_errors": sum(
            len(v["greedy_final_control_errors"]) for v in scores
        ),
        "greedy_undetermined_controls": sum(
            v["greedy"]["decision"].count("unknown") for v in scores
        ),
        "chunks": total,
        "chunk_bytes": raw.CHUNK_BYTES,
        "header_bytes_once": raw.HEADER_BYTES,
        "rows": scores,
    }


PROTOCOL = {
    "question": "With every requested block available, does greedy first-flat screening agree with the all-25 reference? How many native chunks are needed, versus center only and the entire field?",
    "sample": "PHerc0343P. One field per mesh, zero flags and caution, excluding all 82 paired warnings, ascending mesh order. No choices from bytes.",
    "selection": "Increasing SHA-256 of UTF-8 seed/segment/row/column (plain decimal). First field of each mesh with at most 20 cube chunks and every full-crop block at Chebyshev index distance >=2 from recorded exposures, reserved crop and earlier picks.",
    "support": "All 25 unedited controls in row-major order. Round float32 crop-local XYZ to nearest even, then restore crop origin. Native +/-6 inclusive on each axis.",
    "reference": "Field flagged if ANY complete 13x13x13 cube has identical bytes, including zero. Report count, value and location of every constant cube. No image-quality or ink label.",
    "greedy": "Among unresolved cubes maximize completions, then intersections, then voxels. Prefer lowest ZYX chunk on ties. Look at ALL intersecting voxels in each read. Stop for first complete constant witness or when all 25 vary.",
    "center": "Flag if the complete center cube (index 12) is constant. Count every block it needs. Report misses against the same reference.",
    "cost": "Count each uncompressed 128^3 native block once per cold field. Count .zarray separately, once overall. Also simulate filling a cached crop only if the screen finds no flat cube.",
    "acquisition": "Read only union of cube chunks serially from public masked fine level zero, at most 320 MiB of new CT payload. Header already pinned locally. No candidate substitution. Mark acquisition gaps as unresolved and stop complete-case release if any occur.",
    "scope": "Eight geometry- and cost-constrained fields of one reconstruction, conditional on recorded history. No population prevalence, sensitivity estimate from empty classes, cross-scan independence or recommendation to discard a site.",
}


def methods_sha256():
    """Normalize checkout line endings. Freeze the methods and protocol above."""
    code = Path(__file__).read_text(encoding="utf-8")
    return sha(code.split("\ndef methods_sha256():", 1)[0].encode("utf-8"))


def load(name):
    return json.loads((ROOT / name).read_bytes())


def replay_plan():
    lock = load("lock.json")
    require(
        lock["protocol"] == PROTOCOL and lock["methods_sha256"] == methods_sha256(),
        "Unexpected protocol or methods",
    )
    for name in ("history.json", "plan.json"):
        require(
            lock["inputs"][name] == sha((ROOT / name).read_bytes()),
            f"Wrong hash for {name}",
        )
    require(
        sha(GAPS.read_bytes()) == lock["inputs"]["gap.json"],
        "Different paired warning list",
    )
    history = load("history.json")
    plan = make_plan(history)
    require(pack(plan) == (ROOT / "plan.json").read_bytes(), "Selection replay differs")
    return plan


CREDIT = (
    """PHerc0343P, Vesuvius Challenge - CT Scans of Herculaneum Papyri.
Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà,
Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik
Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker,
W. Brent Seales and the Vesuvius Challenge segmentation contributors.
https://scrollprize.org/data#how-to-cite
Data and derivatives under CC BY-NC 4.0
https://creativecommons.org/licenses/by-nc/4.0/
Source at """
    + raw.BASE
    + raw.PREFIX
    + """
Native unsigned bytes copied without rescaling from the masked 2.215 µm scan.
Per-segment .u8 files in C order [25,13,13,13], control then Z,Y,X.
Controls are a 5 by 5 row-major lattice. Offsets run from -6 to +6 inclusive
around absolute rounded_zyx in plan.json. Index 12 is the center control.
See CONTRAST_HOLDOUT.md for results and caveats. Independent analysis by
OpenAI Codex agents. No endorsement or human interpretive review implied.
"""
)


def archive(plan, arrays):
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        files = {"README.txt": CREDIT.encode("utf-8"), "plan.json": pack(plan)}
        for row in plan["rows"]:
            s = row["segment"]
            files[s + ".u8"] = arrays[s].tobytes()
        for name, data in sorted(files.items()):
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, data)
    return buf.getvalue()


def unpack(plan, payload):
    """Store raw bytes with fixed dimensions, no pickle or filesystem extraction."""
    require(len(payload) < 1024**2, "Unexpected archive size")
    with zipfile.ZipFile(BytesIO(payload)) as z:
        require(
            len(z.infolist()) == len(plan["rows"]) + 2
            and all(
                e.compress_type == zipfile.ZIP_STORED and e.file_size <= 1024**2
                for e in z.infolist()
            ),
            "Unexpected ZIP contents",
        )
        arrays = {
            r["segment"]: np.frombuffer(z.read(r["segment"] + ".u8"), np.uint8).reshape(
                SHAPE
            )
            for r in plan["rows"]
        }
    require(
        archive(plan, arrays) == payload,
        "Archive does not match plan, credits or canonical form",
    )
    return arrays


def read_all(reader, rows):
    return {
        row["segment"]: np.stack([reader.read(*b) for b in boxes([row])])
        for row in rows
    }


def report(plan, arrays, objects):
    return {
        **summarize(plan["rows"], arrays),
        "cubes_sha256": sha(archive(plan, arrays)),
        "objects_sha256": sha(pack(objects)),
        "lock_sha256": sha((ROOT / "lock.json").read_bytes()),
    }


def verify(cache=None, *, fetch=False, max_mib=None):
    plan = replay_plan()
    rows = plan["rows"]
    planned = boxes(rows)
    objects = load("objects.json")
    pins = objects["sha256"]
    require(
        objects["plan"] == raw.prepare(planned)
        and set(pins) == set(objects["plan"]["objects"])
        and all(
            isinstance(h, str)
            and len(h) == 64
            and all(c in "0123456789abcdef" for c in h)
            for h in pins.values()
        )
        and pins[raw.HEADER] == raw.HEADER_PIN,
        "Unexpected objects",
    )
    data = (ROOT / "cubes.zip").read_bytes()
    arrays = unpack(plan, data)
    summary = report(plan, arrays, objects)
    require(pack(summary) == (ROOT / "report.json").read_bytes(), "Result mismatch")
    if fetch:
        require(
            cache is not None and type(max_mib) is int and 1 <= max_mib <= 320,
            "Use --cache DIR --fetch --max-mib N (1..320)",
        )
    else:
        require(max_mib is None, "--max-mib requires --fetch")
    if cache is not None:
        reader = raw.Reader(
            cache, workers=1, budget=(max_mib or 0) * 1024**2, pins=pins
        )
        receipt = reader.fetch(planned) if fetch else reader.verify(planned)
        require(receipt == objects, "Native input mismatch")
        require(archive(plan, read_all(reader, rows)) == data, "Native cubes differ")
    return {k: v for k, v in summary.items() if k != "rows"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--verify",
        action="store_true",
        required=True,
        help="Replay the selection, archive and all decisions.",
    )
    p.add_argument(
        "--cache",
        type=Path,
        help="Also check all pinned source chunks against this cache.",
    )
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Explicitly permit missing input downloads.",
    )
    p.add_argument(
        "--max-mib",
        type=int,
        help="Hard payload limit for --fetch in MiB, at most 320.",
    )
    a = p.parse_args()
    print(json.dumps(verify(a.cache, fetch=a.fetch, max_mib=a.max_mib), indent=2))


if __name__ == "__main__":
    main()
