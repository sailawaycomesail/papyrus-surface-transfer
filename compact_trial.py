# SPDX-License-Identifier: MIT
"""Reproduce the separated PHerc0343P even-shift crop experiment."""

import argparse
import json
import re
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import fieldmap_index as index
import fine_reader as raw
import numpy as np
import paired_review as paired
from contrast_holdout import chunks, distance, halo, pack, sha
from field_return import require

ROOT = Path(__file__).resolve().parent / "results/compact/trial"
BUDGET = 185
SCAN = np.array(raw.SHAPE)
GRID = np.indices((5, 5)).reshape(2, -1) - 2


def read(name):
    return json.loads((ROOT / name).read_bytes())


def intervals(origins, shapes):
    return (origins + shapes - 1) // 128 - origins // 128 + 1


def independent(points, origin, shape):
    """Check all possible even translations under the same 24-voxel guard."""
    low = np.floor(points.min(axis=1)).astype(int) - 24
    high = np.ceil(points.max(axis=1)).astype(int) + 25
    expected = ((high - low + 15) // 16) * 16
    require(
        np.array_equal(expected, shape)
        and np.array_equal(low - (expected - (high - low)) // 2, origin),
        "Unexpected canonical box",
    )
    # At most 15 spare voxels, split around the canonical origin. Thus every
    # feasible shift has magnitude <=8. The priority formula breaks both ties.
    delta = np.arange(-8, 9, 2)
    trial = origin[..., None] + delta
    end = trial + shape[..., None]
    valid = (
        (trial >= 0)
        & (trial <= low[..., None])
        & (end >= high[..., None])
        & (end <= SCAN[None, :, None])
    )
    rank = intervals(trial, shape[..., None]) * 1024 + abs(delta) * 32 + delta
    move = delta[np.where(valid, rank, 1 << 26).argmin(axis=-1)]
    require(valid[:, :, 4].all(), "Invalid canonical crop")
    return origin + move


def choose(history):
    prior = set(map(tuple, history["verified_zyx"]))
    failed = set(map(tuple, history["failed_zyx"]))
    require(
        len(prior) == 1158 and failed == {(103, 46, 57)} and prior.isdisjoint(failed),
        "Wrong prior history",
    )
    old = prior | failed
    excluded = halo(old)
    data = index.load()
    rows = []
    selected = set()
    for s in sorted(map(str, data["segments"])):
        r, c = np.nonzero(data["flags_" + s] == 0)
        g = index.grids(s)["fine"]
        points = g[r[:, None] + GRID[0], c[:, None] + GRID[1], ::-1].astype(float)
        lower = data["lower_zyx_" + s][r, c].astype(int)
        shape = data["shape_zyx_" + s][r, c].astype(int)
        other = independent(points, lower, shape)
        before = intervals(lower, shape).prod(axis=1)
        after = intervals(other, shape).prod(axis=1)
        require(
            np.all(before == data["chunks_" + s][r, c]) and np.all(after <= before),
            "Wrong chunk counts",
        )
        candidates = np.flatnonzero(after < before)
        order = sorted(candidates, key=lambda i: (before[i], after[i], r[i], c[i]))
        for rank, i in enumerate(order, 1):
            base = chunks(lower[i], lower[i] + shape[i])
            if not excluded.isdisjoint(base) or len(base | selected) > BUDGET:
                continue
            compact = chunks(other[i], other[i] + shape[i])
            require(
                compact < base and len(compact) == after[i] and len(base) == before[i],
                "Unexpected compact footprint",
            )
            row = {
                "segment": s,
                "center_rc": [int(r[i]), int(c[i])],
                "rank": rank,
                "improvements": len(order),
                "canonical_zyx": lower[i].tolist(),
                "compact_zyx": other[i].tolist(),
                "shape_zyx": shape[i].tolist(),
                "shift_zyx": (other[i] - lower[i]).tolist(),
                "canonical_chunks": len(base),
                "compact_chunks": len(compact),
                "cautions": int(data["caution_" + s][r[i], c[i]]),
                "distance_history": distance(base, old),
                "distance_selected": distance(base, selected) if selected else None,
            }
            rows.append(row)
            selected.update(base)
            excluded.update(halo(base))
            break
    request = raw.prepare(boxes(rows, "canonical"))
    require(
        len(rows) == 8 and request["chunk_count"] == len(selected) <= BUDGET,
        "Unexpected selection or budget",
    )
    return {
        "sample": "PHerc0343P",
        "volume": raw.VOLUME,
        "pitch_um": 2.215,
        "history": len(old),
        "rows": rows,
        "request_sha256": sha(pack(request)),
        "canonical_chunks": len(selected),
        "compact_chunks": sum(r["compact_chunks"] for r in rows),
    }


def boxes(rows, mode):
    return [
        [r[mode + "_zyx"], np.add(r[mode + "_zyx"], r["shape_zyx"]).tolist()]
        for r in rows
    ]


MODES = ("canonical", "compact")
SHAPES = {"cubes": (25, 13, 13, 13), "zero": (312, 312)}
PROTOCOL = {
    "objective": "Test unedited geometry, byte equality on the shared volume, all 25 native 13-cubes and the portable zero-offset 312-square surface under the even-shift rule.",
    "geometry": "All eligible controls. Preserve canonical lengths, integer scan bounds and the 24-voxel guard. Per axis minimize 128-cube count, then shift magnitude, then signed shift, among even translations.",
    "selection": "One improvement per mesh, segment IDs in ascending order. Minimize canonical block count, then maximize reduction, then lowest row and column. Full canonical sets must have Chebyshev chunk distance >=2 from all prior attempts and earlier selections. No CT values enter the choice.",
    "inputs": "Masked native PHerc0343P 2.215 micrometre level zero. Verified prior header. At most 185 serialized whole chunk request attempts, no redirects. One scheduled request per block followed by at most one retry of a transient failure within the cap. No retry of a 404.",
    "missing": "No replacements or inferred bytes. Mark every missing key and each unavailable view. Compare only complete pairs, preserving all selected fields and failures.",
    "comparisons": "Count any differing byte, no tolerances. Canonical and compact project costs are native object counts. Compare overlapping voxels by global address, all 25 cubes at crop-local round-to-even centers, and portable unedited zero-offset rasters. Record all losses.",
    "limits": "Prescreened cost improvements in one reconstruction. No claim about edited surfaces, native desktop behavior, elapsed time, physical accuracy or frequency of missing objects.",
}


def addresses(row, mode):
    return raw.prepare(boxes([row], mode))["objects"][1:]


def geometry(row):
    r, c = row["center_rc"]
    grid = index.grids(row["segment"])["fine"][r - 2 : r + 3, c - 2 : c + 3]
    grids = {}
    rounded = {}
    for mode in MODES:
        origin = np.array(row[mode + "_zyx"])
        local = (grid.astype(float) - origin[::-1]).astype("<f4")
        require(
            np.array_equal(local.astype(float) + origin[::-1], grid), "Coordinate drift"
        )
        grids[mode] = local
        rounded[mode] = np.rint(local).astype(int)[..., ::-1] + origin
    require(np.array_equal(*rounded.values()), "Rounded control drift")
    return grids, rounded["canonical"].reshape(25, 3).tolist()


def intersection(row):
    start, end = zip(*(boxes([row], k)[0] for k in MODES), strict=True)
    low = np.maximum(*start)
    high = np.minimum(*end)
    require((high > low).all(), "Empty crop intersection")
    return low, high


def overlap(ct, row, mode):
    low, high = intersection(row)
    origin = row[mode + "_zyx"]
    require(
        list(ct.shape) == row["shape_zyx"] and ct.dtype == np.uint8, "Unexpected crop"
    )
    return ct[
        tuple(
            slice(int(a), int(b))
            for a, b in zip(low - origin, high - origin, strict=True)
        )
    ]


def signature(a):
    return {
        "sha256": sha(a.tobytes()),
        "min": int(a.min()),
        "max": int(a.max()),
        "nonzero": int(np.count_nonzero(a)),
    }


def difference(a, b):
    require(a.shape == b.shape and a.dtype == b.dtype == np.uint8, "Unexpected pair")
    return {"bytes": int(a.size), "different": int(np.count_nonzero(a != b))}


def extract(plan, reader, missing):
    """Check every native crop, saving small direct outputs and overlap evidence."""
    evidence = {}
    arrays = {}
    for row in plan["rows"]:
        s = row["segment"]
        grids, _ = geometry(row)
        common = {}
        entry = {"inputs": {}}
        for mode in MODES:
            bad = sorted(set(addresses(row, mode)) & set(missing))
            if bad:
                entry["inputs"][mode] = {"unavailable": bad}
                continue
            ct = reader.read(*boxes([row], mode)[0])
            common[mode] = overlap(ct, row, mode)
            entry["inputs"][mode] = {
                "crop": signature(ct),
                "overlap": signature(common[mode]),
            }
            arrays[s, mode, "cubes"] = paired.cubes(ct, grids[mode])
            arrays[s, mode, "zero"] = paired.surface_image(ct, grids[mode])
        if len(common) == 2:
            entry["shared"] = difference(*common.values())
        evidence[s] = entry
    return evidence, arrays


def compare(row, evidence, arrays, failed):
    s = row["segment"]
    grids, rounded = geometry(row)
    low, high = intersection(row)
    entry = evidence[s]
    report = {
        "segment": s,
        "center_rc": row["center_rc"],
        "shared_box_zyx": [low.tolist(), high.tolist()],
        "views": {},
        "rounded_zyx": rounded,
    }
    successful = []
    for mode in MODES:
        unavailable = sorted(set(addresses(row, mode)) & set(failed))
        saved = entry["inputs"][mode]
        if unavailable:
            require(
                saved == {"unavailable": unavailable}, "Missing source not recorded"
            )
            report["views"][mode] = saved
            continue
        successful.append(mode)
        measured = {"local_xyz_sha256": sha(grids[mode].tobytes())}
        for kind, shape in SHAPES.items():
            values = arrays[s, mode, kind]
            require(
                values.shape == shape and values.dtype == np.uint8,
                "Unexpected archive member",
            )
            measured[kind] = signature(values)
        require("crop" in saved and "overlap" in saved, "Missing volume checks")
        report["views"][mode] = measured
    report["paired"] = len(successful) == 2
    if report["paired"]:
        common = entry["shared"]
        require(
            common["bytes"] == int(np.prod(high - low))
            and 0 <= common["different"] <= common["bytes"],
            "Overlap accounting",
        )
        both = [entry["inputs"][k]["overlap"] for k in MODES]
        require(
            (common["different"] == 0) == (both[0]["sha256"] == both[1]["sha256"]),
            "Overlap hash disagreement",
        )
        report["overlap"] = common
        for kind in SHAPES:
            a, b = [arrays[s, k, kind] for k in MODES]
            report[kind] = difference(a, b)
        report["changed_controls"] = np.flatnonzero(
            (arrays[s, "canonical", "cubes"] != arrays[s, "compact", "cubes"]).any(
                axis=(1, 2, 3)
            )
        ).tolist()
    return report


def summarize(plan, evidence, arrays, missing):
    records = [compare(r, evidence, arrays, missing) for r in plan["rows"]]
    good = [r for r in records if r["paired"]]
    return {
        "selected": len(records),
        "complete_pairs": len(good),
        "available": {
            mode: sum("unavailable" not in r["views"][mode] for r in records)
            for mode in MODES
        },
        "missing_chunks": len(missing),
        "planned_chunks": {mode: plan[mode + "_chunks"] for mode in MODES},
        "controls": 25 * len(good),
        "changed_controls": sum(len(r["changed_controls"]) for r in good),
        "totals": {
            kind: {
                key: sum(r[kind][key] for r in good) for key in ("bytes", "different")
            }
            for kind in ("overlap", "cubes", "zero")
        },
        "rows": records,
    }


def methods_sha():
    return sha(
        Path(__file__)
        .read_text(encoding="utf-8")
        .split("\ndef methods_sha():", 1)[0]
        .encode()
    )


def check_api(plan):
    """Reconcile the exhaustive selection with the actual field builder."""
    import compact_field

    for row in plan["rows"]:
        s = row["segment"]
        r, c = row["center_rc"]
        patch = index.grids(s)["fine"][r - 2 : r + 3, c - 2 : c + 3]
        chosen = compact_field.plan(s, [r, c])
        require(
            chosen["shape_zyx"] == row["shape_zyx"]
            and chosen["origin_xyz"] == row["compact_zyx"][::-1],
            "Planner geometry mismatch",
        )
        for mode, key in (("canonical", "canonical_box_zyx"), ("compact", "box_zyx")):
            require(chosen[key] == boxes([row], mode)[0], "Planner box mismatch")
        delta = compact_field.shift(row["canonical_zyx"], row["shape_zyx"], patch)
        require(
            list(delta) == row["shift_zyx"] == chosen["shift_zyx"]
            and chosen["chunks"] == row["compact_chunks"]
            and chosen["canonical_chunks"] == row["canonical_chunks"],
            "Planner choice mismatch",
        )


def replay():
    lock = read("lock.json")
    require(
        lock["protocol"] == PROTOCOL and lock["methods_sha256"] == methods_sha(),
        "Methods changed",
    )
    history = read("history.json")
    import compact_field

    earlier = compact_field.history()
    require(
        sha(pack(earlier["sha256"])) == lock["verified_key_map_sha256"],
        "Prior ledger changed",
    )
    require(
        set(earlier["sha256"]) == {raw._key(k) for k in history["verified_zyx"]}
        and earlier["failed"]["key"] == raw._key(history["failed_zyx"][0])
        and earlier["failed"]["status"] == 404,
        "Exposure mismatch",
    )
    require(sha(pack(history)) == lock["history_sha256"], "Changed prior coordinates")
    plan = choose(history)
    require(
        pack(plan) == (ROOT / "plan.json").read_bytes()
        and sha(pack(plan)) == lock["plan_sha256"],
        "Roster mismatch",
    )
    check_api(plan)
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
Native source at """
    + raw.BASE
    + raw.PREFIX
    + """
Each available unedited field has two unsigned byte arrays in C order.
cubes.u8: [25,13,13,13] raw CT, control then Z,Y,X, offsets -6..6.
Controls in 5 by 5 row-major order, crop-local ties to even.
zero.u8: [312,312], portable zero-offset bilinear surface raster,
trilinear CT sampling, nearest-even grayscale rounding.
See COMPACT_TRIAL.md for phase, checks and limitations.
Independent analysis by OpenAI Codex agents. No endorsement implied.
"""
)


def members(plan, missing):
    return {
        (r["segment"], mode, kind): f"{r['segment']}/{mode}/{kind}.u8"
        for r in plan["rows"]
        for mode in MODES
        if not set(addresses(r, mode)).intersection(missing)
        for kind in SHAPES
    }


def archive(plan, missing, arrays):
    names = members(plan, missing)
    require(set(names) == set(arrays), "Unmatched array keys")
    files = {name: arrays[k].tobytes() for k, name in names.items()}
    files.update({"README.txt": CREDIT.encode("utf-8"), "plan.json": pack(plan)})
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        for name, body in sorted(files.items()):
            f = ZipInfo(name)
            f.create_system = 3
            f.external_attr = 0o100644 << 16
            z.writestr(f, body)
    return buf.getvalue()


def unpack(plan, missing, body):
    names = members(plan, missing)
    require(len(body) < 4 * 1024**2, "Unexpected archive size")
    with ZipFile(BytesIO(body)) as z:
        require(
            len(z.infolist()) == len(names) + 2
            and all(
                k.compress_type == ZIP_STORED and k.file_size <= 100000
                for k in z.infolist()
            ),
            "Unexpected ZIP members",
        )
        arrays = {
            k: np.frombuffer(z.read(n), np.uint8).reshape(SHAPES[k[2]])
            for k, n in names.items()
        }
    require(archive(plan, missing, arrays) == body, "Archive mismatch")
    return arrays


def report(plan, objects, evidence, arrays):
    failed = objects["unavailable"]
    return {
        **summarize(plan, evidence, arrays, failed),
        "sha256": {
            "lock.json": sha((ROOT / "lock.json").read_bytes()),
            "checks.json": sha(pack(evidence)),
            "samples.zip": sha(archive(plan, failed, arrays)),
            "objects.json": sha(pack(objects)),
        },
    }


def check_receipt(plan, objects):
    pins = objects["sha256"]
    failed = objects["unavailable"]
    canonical = raw.prepare(boxes(plan["rows"], "canonical"))
    require(
        set(pins).isdisjoint(failed)
        and set(pins) | set(failed) == set(canonical["objects"])
        and pins.get(raw.HEADER) == raw.HEADER_PIN,
        "Inconsistent object inventory",
    )
    require(
        all(re.fullmatch("[0-9a-f]{64}", v) for v in pins.values()),
        "Invalid source pin",
    )
    require(sha(pack(canonical)) == plan["request_sha256"], "Changed source footprint")
    order = []
    for row in plan["rows"]:
        tight = addresses(row, "compact")
        order.extend(tight + [k for k in addresses(row, "canonical") if k not in tight])
    attempts = objects["attempts"]
    lock = read("lock.json")
    require(
        len(order) <= len(attempts) <= BUDGET
        and sha(pack(order)) == lock["fetch_order_sha256"]
        and [x["key"] for x in attempts[: len(order)]] == order,
        "Different request sequence",
    )
    seen = {}
    then = lock["local_utc"]
    for attempt in attempts:
        key = attempt["key"]
        require(
            key in order and attempt["utc"] > then, "Unexpected request time or key"
        )
        records = seen.setdefault(key, [])
        require(
            not records
            or (
                len(records) == 1
                and records[0] in (None, 200, 408, 425, 429, 500, 502, 503, 504)
            ),
            "Unexpected retry",
        )
        records.append(attempt["status"])
        then = attempt["utc"]
    require(
        all(seen[k][-1] == 200 for k in pins if k != raw.HEADER),
        "Missing successful response",
    )
    # One address per available object. Never retry a failed study key on replay.
    return [
        [p, p + 1]
        for k in canonical["chunks_zyx"]
        if raw._key(k) in pins
        for p in [np.multiply(128, k)]
    ]


# The release pin and the cross-check below are post-measurement checks.
REPORT_PIN = "0123c90a7fff162bbf5da351646ca952923a953add1d780670146a97143eb409"


def direct_samples(shared, origin, xyz, rounded):
    """Reconstruct both outputs from just the common volume in global coordinates."""
    from itertools import product

    delta = np.indices((13, 13, 13)).reshape(3, -1).T - 6
    local = np.asarray(rounded)[:, None, :] + delta - origin
    require((local >= 0).all() and (local < shared.shape).all(), "Incomplete cubes")
    cubes = shared[tuple(local.transpose(2, 0, 1))].reshape(SHAPES["cubes"])

    # Rebuild the portable renderer's phase and physical sampling independently.
    scale = float(np.float32(2.215 / (20 * 8.64)))
    phase = float(np.float32(2.5 / scale)) - (390 - 1) / 2
    axis = (np.arange(312) + phase) * scale
    u, v = np.meshgrid(axis, axis)
    i, j = v.astype(int), u.astype(int)
    absolute = np.zeros((312, 312, 3))
    for dy, dx in product(range(2), repeat=2):
        weight = (1 - abs(i + dy - v)) * (1 - abs(j + dx - u))
        absolute += xyz[i + dy, j + dx] * weight[..., None]
    zyx = absolute[..., ::-1] - origin
    corners = np.floor(zyx).astype(int)
    require(
        (corners >= 0).all() and (corners + 1 < shared.shape).all(),
        "Incomplete trilinear stencil",
    )
    values = np.zeros((312, 312))
    fraction = zyx - corners
    for edge in product(range(2), repeat=3):
        weight = np.where(edge, fraction, 1 - fraction).prod(axis=-1)
        values += weight * shared[tuple(np.moveaxis(corners + edge, -1, 0))]
    return cubes, np.rint(values).astype("u1")


def check_intersection(reader, plan, arrays, evidence):
    """Independently address shared voxels, without the reader's crop assembler."""
    for row in plan["rows"]:
        segment = row["segment"]
        if "shared" not in evidence[segment]:
            continue
        low, high = intersection(row)
        shared = np.empty(high - low, np.uint8)
        # The clipped blocks tile the box. Count assignments separately so
        # an unfilled region cannot silently act as data.
        count = 0
        for key in sorted(chunks(low, high)):
            data, _ = reader._load(raw._key(key))
            block = np.frombuffer(data, np.uint8).reshape((128,) * 3)
            origin = np.multiply(key, 128)
            a, b = np.maximum(low, origin), np.minimum(high, origin + 128)
            src = tuple(
                slice(i, j) for i, j in zip(a - origin, b - origin, strict=True)
            )
            dst = tuple(slice(i, j) for i, j in zip(a - low, b - low, strict=True))
            shared[dst] = block[src]
            count += block[src].size
        require(count == shared.size, "Incomplete shared volume")
        r, c = row["center_rc"]
        xyz = index.grids(segment)["fine"][r - 2 : r + 3, c - 2 : c + 3].astype(float)
        _, rounded = geometry(row)
        cubes, zero = direct_samples(shared, low, xyz, rounded)
        expected = signature(shared)
        for mode in MODES:
            require(
                expected == evidence[segment]["inputs"][mode]["overlap"],
                "Shared volume differs",
            )
            require(
                np.array_equal(cubes, arrays[segment, mode, "cubes"])
                and np.array_equal(zero, arrays[segment, mode, "zero"]),
                "Direct native sample mismatch",
            )


def verify(cache=None, *, fetch=False, max_mib=None):
    require(
        sha((ROOT / "report.json").read_bytes()) == REPORT_PIN, "Changed trial report"
    )
    plan = replay()
    objects = read("objects.json")
    evidence = read("checks.json")
    keys = check_receipt(plan, objects)
    failed = objects["unavailable"]
    arrays = unpack(plan, failed, (ROOT / "samples.zip").read_bytes())
    result = report(plan, objects, evidence, arrays)
    require(pack(result) == (ROOT / "report.json").read_bytes(), "Result mismatch")
    if fetch:
        require(
            cache is not None and type(max_mib) is int and 1 <= max_mib <= 370,
            "Use --cache DIR --fetch --max-mib N (1..370)",
        )
    else:
        require(max_mib is None, "--max-mib requires --fetch")
    if cache is not None:
        reader = raw.Reader(
            cache, workers=1, budget=(max_mib or 0) * 1024**2, pins=objects["sha256"]
        )
        receipt = reader.fetch(keys) if fetch else reader.verify(keys)
        require(receipt["sha256"] == objects["sha256"], "Native pins changed")
        direct, cubes = extract(plan, reader, failed)
        require(
            direct == evidence
            and all(np.array_equal(a, cubes[k]) for k, a in arrays.items()),
            "Native replay differs",
        )
        check_intersection(reader, plan, arrays, evidence)
    return {k: v for k, v in result.items() if k != "rows"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true", required=True)
    p.add_argument("--cache", type=Path, help="Also re-read all pinned native volumes")
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Explicitly permit public native data downloads",
    )
    p.add_argument(
        "--max-mib", type=int, help="Hard source payload cap for --fetch in MiB"
    )
    a = p.parse_args()
    print(json.dumps(verify(a.cache, fetch=a.fetch, max_mib=a.max_mib), indent=2))


if __name__ == "__main__":
    main()
