# SPDX-License-Identifier: MIT
"""Reproduce the pre-acquisition PHerc0343P deep-render support trial."""

import json
from pathlib import Path

import compact_field
import fieldmap_geometry as geo
import fieldmap_index as index
import fine_reader as raw
import fine_view
import numpy as np
from contrast_holdout import chunks, distance, halo, pack, sha
from field_return import require
from local_source import checked

ROOT = Path(__file__).resolve().parent / "results/support/trial"
PILOTS = (
    ("20250902170435", 116, 97),
    ("20250905172054", 45, 25),
    ("20250511003658", 131, 78),
)
BUDGET = 240
MODES = ("original", "reference", "expanded")
PROTOCOL = {
    "population": "Ascending PHerc0343P meshes, ascending source count, row, column. One standard 5 x 5 field per mesh with neither caution, an even Y origin, a valid four-frame surround and both translated geometry returns.",
    "history": "Entire canonical, alternative and recovered block sets must be separated by at least two Chebyshev chunk steps from all 1327 known attempts, three prior pilot fields and each earlier selection.",
    "geometry": "Five signed normal offsets at -51.84, -25.92, 0, +25.92 and +51.84 micrometres on the existing linear 312 x 312 footprint. Move all controls three fine voxels toward the nearer Y face by full-precision original ray extrema, choosing low on a tie.",
    "selection": "Require at least one negative margin on the first six meshes. On the last two selection controls, ignore the original-box outside count after motion. Require original support before motion and shifted and expanded support after motion in all eight fields. Require margins above 0.001 for these supported checks.",
    "views": "Shift reference origin four voxels along signed Y at unchanged shape. Independently expand both Y bounds to the original source block boundaries, at most 64 MiB logical. All three origins distinct. Preserve absolute and rounded control locations.",
    "source": "Pinned cached fine level-zero header and at most 240 whole 2 MiB S3 requests including retries. Sequential, sorted by segment then numeric ZYX. One retry at most on interrupted or transient errors. No substitutions or retry on HTTP 404.",
    "missing": "No replacement fields. Record every unavailable key and mark incomplete views.",
    "checks": "Compare native arrays by absolute voxel address with a second independent reconstruction. Keep all measured failures. Later desktop edits do not determine inclusion and are distinct from translations.",
    "limits": "Engineering check of prescreened simulated translations on one scan, not evidence of a typical failure rate or anatomical accuracy.",
}


def read(name):
    return json.loads((ROOT / name).read_bytes())


def box(row, mode="original"):
    require(mode in MODES, "Unknown view")
    start = row["origin_zyx" if mode == "original" else mode + "_zyx"]
    shape = row["expanded_shape_zyx" if mode == "expanded" else "shape_zyx"]
    return [start, np.add(start, shape).tolist()]


def addresses(row, mode="original"):
    return raw.prepare([box(row, mode)])["objects"][1:]


def route(plan):
    return [k for row in plan["rows"] for k in addresses(row)]


def prior():
    obj = compact_field.history()
    trial = json.loads(
        checked(compact_field.ROOT / "trial/objects.json", compact_field.TRIAL)
    )
    keys = set(obj["sha256"]) | set(trial["sha256"])
    keys.remove(raw.HEADER)
    failed = obj["failed"]["key"]
    require(
        not trial["unavailable"] and len(keys) == 1326 and failed not in keys,
        "Wrong trial history",
    )
    keys.add(failed)
    known = {tuple(map(int, s.removeprefix(raw.PREFIX).split("/"))) for s in keys}
    require(
        len(known) == 1327 and all(raw._key(v) in keys for v in known),
        "Invalid exposed key",
    )
    return known


def rebased(patch, origin):
    xyz = patch - origin[::-1]
    local = xyz.astype("<f4")
    require(
        np.array_equal(local.astype(float) + origin[::-1], patch),
        "Local precision loss",
    )
    return local


def assess(world, start, shape, challenge):
    # Only the first and last depths can set the minimum margin, since
    # positions at a fixed (row,column) are affine in signed depth.
    upper = start + shape
    expanded = start.copy()
    end = upper.copy()
    expanded[1] = start[1] // 128 * 128
    end[1] = (upper[1] + 127) // 128 * 128
    extent = end - expanded
    if np.any(end > raw.SHAPE) or np.prod(extent) > 64 * 1024**2:
        return
    # Exclude impossible challenges using a coarse maximum normal displacement.
    base = rebased(world, start)
    if (
        challenge
        and min(base[..., 1].min(), shape[1] - 1 - base[..., 1].max())
        > 3 + 51.84 / 2.215
    ):
        return
    _, pos = fine_view.rays(base.astype(float))
    y = pos[..., 1]
    lower = float(y.min())
    higher = float(shape[1] - 1 - y.max())
    sign = -1 if lower <= higher else 1
    if np.minimum(pos, shape[::-1] - 1 - pos).min() <= 0.001:
        return
    ref = start + [0, sign * 4, 0]
    if (
        np.any(ref < expanded)
        or np.any(ref + shape > end)
        or expanded[1] == start[1]
        or expanded[1] == ref[1]
    ):
        return
    edited = world + [0, sign * 3, 0]
    shifted = pos + [0, sign * 3, 0]
    margins = np.minimum(shifted, shape[::-1] - 1 - shifted).min(axis=-1)
    outside = int((margins < 0).sum())
    if challenge and outside == 0:
        return
    for origin, size in ((expanded, extent), (ref, shape)):
        delta = (start - origin)[::-1]
        loc = shifted + delta
        if np.minimum(loc, size[::-1] - 1 - loc).min() <= 0.001:
            return
        for g in (world, edited):
            q = rebased(g, origin)
            if not np.array_equal(
                np.rint(q) + origin[::-1], np.rint(rebased(g, start)) + start[::-1]
            ):
                return
    return {
        "motion_y": sign * 3,
        "shift_y": sign * 4,
        "reference_zyx": ref.tolist(),
        "expanded_zyx": expanded.tolist(),
        "expanded_shape_zyx": extent.tolist(),
        "outside": outside,
    }


def choose():
    data = index.load()
    old = prior()
    pilots = set()
    for s, r, c in PILOTS:
        o = data["lower_zyx_" + s][r, c].astype(int)
        pilots.update(chunks(o, o + data["shape_zyx_" + s][r, c]))
    excluded = halo(old | pilots)
    used = set()
    rows = []
    for i, s in enumerate(geo.SEGMENTS):
        challenge = i < 6
        geom = geo.geometry(geo.ROOT, s)
        g = geom.original["fine"]
        locs = np.argwhere((data["flags_" + s] == 0) & (data["caution_" + s] == 0))
        counts = data["chunks_" + s][tuple(locs.T)]
        for rank, j in enumerate(np.argsort(counts, kind="stable"), 1):
            r, c = locs[j].tolist()
            o = data["lower_zyx_" + s][r, c].astype(int)
            size = data["shape_zyx_" + s][r, c].astype(int)
            keys = chunks(o, o + size)
            if (
                len(used) + len(keys) > BUDGET
                or not excluded.isdisjoint(keys)
                or o[1] % 2
            ):
                continue
            window = np.s_[r - 2 : r + 3, c - 2 : c + 3]
            rec = assess(g[window].astype(float), o, size, challenge)
            if rec is None:
                continue
            edited = g.copy()
            edited[window][..., 1] += rec["motion_y"]
            try:
                for m in geo.METHODS:
                    geo.project(geom, [r, c], edited, m)
            except ValueError:
                continue
            row = dict(
                segment=s,
                center_rc=[r, c],
                group="challenge" if challenge else "control",
                origin_zyx=o.tolist(),
                shape_zyx=size.tolist(),
                chunks=len(keys),
                rank=rank,
                distance_history=distance(keys, old),
                distance_selected=distance(keys, used) if used else None,
                **rec,
            )
            rows.append(row)
            used.update(keys)
            excluded.update(halo(keys))
            verify_case(geom, row)
            break
    request = raw.prepare([box(r) for r in rows])
    require(
        len(rows) == 8 and request["chunk_count"] == len(used) <= BUDGET,
        "Incomplete selection",
    )
    return {
        "rows": rows,
        "chunks": len(used),
        "history": len(old),
        "sample": geo.SAMPLE,
        "volume": raw.VOLUME,
        "pitch_um": 2.215,
        "request_sha256": sha(pack(request)),
    }


def verify_case(geom, row):
    """Recompute positions from each rebased float32 grid, including signed normal offsets."""
    origin, shape = geom.envelope(row["center_rc"])
    require(
        origin[::-1] == row["origin_zyx"] and shape == row["shape_zyx"],
        "Wrong canonical crop",
    )
    g = geom.original["fine"][geo.square(geom.shape, row["center_rc"], 2)].astype(float)
    source = set(addresses(row))
    require(
        len(source) == row["chunks"]
        and set(addresses(row, "expanded")) == source
        and set(addresses(row, "reference")) <= source,
        "Unexpected additional keys",
    )
    original = None
    for mode in MODES:
        lo, hi = np.asarray(box(row, mode))
        points = rebased(g + [0, row["motion_y"], 0], lo)
        _, xyz = fine_view.rays(points.astype(float))
        gap = np.minimum(xyz, (hi - lo)[::-1] - 1 - xyz).min(axis=-1)
        if mode == "original":
            require(
                int(np.count_nonzero(gap < 0)) == row["outside"],
                "Wrong footprint count",
            )
            original = xyz + lo[::-1]
        else:
            require(
                gap.min() > 0.001 and np.abs(xyz + lo[::-1] - original).max() < 1e-8,
                "Insufficient support or changed physical position",
            )


def methods_sha():
    return sha(
        Path(__file__)
        .read_text(encoding="utf-8")
        .split("\ndef methods_sha():", 1)[0]
        .encode()
    )


def replay():
    lock = read("lock.json")
    plan = choose()
    require(
        lock["protocol"] == PROTOCOL and lock["methods_sha256"] == methods_sha(),
        "Trial method differs",
    )
    require(
        pack(plan) == (ROOT / "plan.json").read_bytes()
        and sha(pack(plan)) == lock["plan_sha256"],
        "Roster differs",
    )
    require(
        lock["request_sha256"] == plan["request_sha256"]
        and sha(pack(route(plan))) == lock["fetch_order_sha256"],
        "Request order differs",
    )
    require(
        lock["attempted_before"] == len(prior())
        and lock["history_sha256"] == sha(pack(sorted(prior()))),
        "Different prior attempts",
    )
    return plan


# Acquisition receipts and independent reconstruction were added after selection.
LOCK_PIN = "27cc4e8064009b23f759b03af68fbb808b9570122ca9a5e8a9a1aa5bbaa994ce"
OBJECT_PIN = "7a0218aa5afa8ef67088c7383364c7d0d54c6299bbb2a30d5c2f53c2d6c34d38"
CHECK_PIN = "65f1c7fb513db7c2364b8f2a3ea9fdbe338792d8ad1b1ae336ae21eef69dc34f"
CREDIT = "PHerc0343P CT and surfaces, Vesuvius Challenge and contributors, CC BY-NC 4.0. Crops, analysis and checks by OpenAI Codex agents."


def check_receipt(plan, objects, lock):
    """Validate the route, the attempt sequence and all successful source pins."""
    import re

    order = route(plan)
    attempts = objects["attempts"]
    pins = objects["sha256"]
    failed = objects["unavailable"]
    require(
        lock["maximum_requests"] == BUDGET
        and lock["new_payload_cap"] == BUDGET * raw.CHUNK_BYTES
        and len(order) == len(set(order)) == plan["chunks"] == lock["planned_requests"]
        and len(order) <= len(attempts) <= BUDGET
        and lock["source"] == raw.BASE + raw.PREFIX
        and [x["key"] for x in attempts[: len(order)]] == order,
        "Wrong acquisition order or budget",
    )
    require(
        set(pins).isdisjoint(failed)
        and set(pins) | set(failed) == set(order) | {raw.HEADER}
        and pins.get(raw.HEADER) == raw.HEADER_PIN
        and all(re.fullmatch(r"[0-9a-f]{64}", v) for v in pins.values()),
        "Missing, unplanned or conflicting source",
    )
    groups = {}
    previous = lock["local_utc"]
    for entry in attempts:
        key = entry["key"]
        group = groups.setdefault(key, [])
        require(
            key in order and previous < entry["utc"], "Unexpected attempt key or time"
        )
        require(
            not group
            or (
                len(group) == 1
                and group[0] in (None, 200, 408, 425, 429, 500, 502, 503, 504)
            ),
            "Unexpected retry",
        )
        group.append(entry["status"])
        previous = entry["utc"]
    require(
        all(groups[k][-1] == 200 for k in pins if k != raw.HEADER),
        "No successful response",
    )
    require(
        all(groups[k][-1] == v["status"] for k, v in failed.items()),
        "Inconsistent missing response",
    )
    # One address per verified block. A later replay never requests unavailable keys.
    return [
        [p, p + 1]
        for k in order
        if k in pins
        for p in [np.multiply(raw.SIDE, list(map(int, k.split("/")[-3:])))]
    ]


def reconstruct(reader, lo, hi):
    """Assemble an entire native cut without using Reader.read's box code."""
    lower = np.asarray(lo)
    upper = np.asarray(hi)
    require(
        lower.shape == upper.shape == (3,)
        and lower.dtype.kind in "iu"
        and upper.dtype.kind in "iu"
        and (lower >= 0).all()
        and (upper <= raw.SHAPE).all()
        and (lower < upper).all()
        and np.prod(upper - lower, dtype=np.int64) <= 64 * 1024**2,
        "Expected an in-scan native box of at most 64 MiB",
    )
    out = np.empty(upper - lower, dtype=np.uint8)
    count = 0
    for idx in sorted(chunks(lower, upper)):
        data, _ = reader._load(raw._key(idx))
        unit = np.frombuffer(data, dtype=np.uint8).reshape((128,) * 3)
        start = np.multiply(128, idx)
        a, b = np.maximum(start, lower), np.minimum(start + 128, upper)
        src = tuple(slice(i, j) for i, j in zip(a - start, b - start, strict=True))
        dst = tuple(slice(i, j) for i, j in zip(a - lower, b - lower, strict=True))
        out[dst] = unit[src]
        count += unit[src].size
    require(count == out.size, "Native block tiling incomplete")
    return out


def reconstruct_case(reader, row, missing):
    """Read each available view and compare it against a direct integer source cut."""
    views = {}
    keys = set(addresses(row))
    expanded = None
    if keys.isdisjoint(missing):
        expanded = reconstruct(reader, *box(row, "expanded"))
    for mode in MODES:
        unavailable = sorted(set(addresses(row, mode)) & set(missing))
        if unavailable:
            views[mode] = {"unavailable": unavailable}
            continue
        lo, hi = np.asarray(box(row, mode))
        primary = reader.read(lo, hi)
        if expanded is None:
            direct = reconstruct(reader, lo, hi)
        else:
            start = row["expanded_zyx"]
            direct = expanded[
                tuple(slice(a, b) for a, b in zip(lo - start, hi - start, strict=True))
            ]
        require(
            primary.shape == direct.shape and primary.dtype == direct.dtype == np.uint8,
            "Mismatched native arrays",
        )
        views[mode] = {
            "voxels": primary.size,
            "sha256": sha(primary.tobytes()),
            "direct_sha256": sha(direct.tobytes()),
            "different": int(np.count_nonzero(primary != direct)),
        }
    return {"segment": row["segment"], "views": views}


def evidence(reader, plan, missing):
    return {
        "rows": [reconstruct_case(reader, r, missing) for r in plan["rows"]],
        "credit": CREDIT,
    }


def summarize(plan, objects, checks):
    import re

    totals = {m: {"complete": 0, "voxels": 0, "different": 0} for m in MODES}
    for row, saved in zip(plan["rows"], checks["rows"], strict=True):
        require(
            saved["segment"] == row["segment"] and set(saved["views"]) == set(MODES),
            "Unmatched field",
        )
        for mode in MODES:
            result = saved["views"][mode]
            missing = sorted(set(addresses(row, mode)) & set(objects["unavailable"]))
            if missing:
                require(result == {"unavailable": missing}, "Unreported missing source")
                continue
            lo, hi = np.asarray(box(row, mode))
            require(
                result["voxels"] == int(np.prod(hi - lo))
                and 0 <= result["different"] <= result["voxels"]
                and all(
                    re.fullmatch("[0-9a-f]{64}", result[k])
                    for k in ("sha256", "direct_sha256")
                )
                and (result["sha256"] == result["direct_sha256"])
                == (result["different"] == 0),
                "Inconsistent comparison",
            )
            totals[mode]["complete"] += 1
            for key in ("voxels", "different"):
                totals[mode][key] += result[key]
    return {
        "fields": len(plan["rows"]),
        "prior_attempted_keys": plan["history"],
        "requested_keys": plan["chunks"],
        "requests": len(objects["attempts"]),
        "unavailable": len(objects["unavailable"]),
        "verified_payload_bytes": raw.CHUNK_BYTES * (len(objects["sha256"]) - 1),
        "modeled_outside": sum(r["outside"] for r in plan["rows"]),
        "views": totals,
    }


def verify(cache=None, *, fetch=False, max_mib=None):
    """Replay geometry and receipts. Optionally reconstruct from verified blocks."""
    require(
        not fetch
        or (cache is not None and type(max_mib) is int and 1 <= max_mib <= 480),
        "Use --cache DIR --fetch --max-mib N (1..480)",
    )
    require(fetch or max_mib is None, "--max-mib requires --fetch")
    lock = json.loads(checked(ROOT / "lock.json", LOCK_PIN))
    objects = json.loads(checked(ROOT / "objects.json", OBJECT_PIN))
    checks = json.loads(checked(ROOT / "checks.json", CHECK_PIN))
    plan = replay()
    available = check_receipt(plan, objects, lock)
    totals = summarize(plan, objects, checks)
    if cache is not None:
        reader = raw.Reader(
            cache, pins=objects["sha256"], workers=1, budget=(max_mib or 0) * 1024**2
        )
        receipt = reader.fetch(available) if fetch else reader.verify(available)
        require(receipt["sha256"] == objects["sha256"], "Source hashes changed")
        require(
            evidence(reader, plan, objects["unavailable"]) == checks,
            "Native replay differs",
        )
    return {**totals, "reconstructed": cache is not None}


def main():
    import argparse

    import requests

    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--verify", action="store_true", required=True)
    cli.add_argument(
        "--cache",
        type=Path,
        help="Also verify and reconstruct every crop from a local fine cache",
    )
    cli.add_argument(
        "--fetch", action="store_true", help="Allow missing, pinned source downloads"
    )
    cli.add_argument(
        "--max-mib", type=int, help="Source payload cap, including retries (MiB)"
    )
    args = cli.parse_args()
    try:
        result = verify(args.cache, fetch=args.fetch, max_mib=args.max_mib)
    except (ValueError, OSError, TypeError, KeyError, requests.RequestException) as exc:
        cli.error(str(exc))
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
