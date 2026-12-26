# SPDX-License-Identifier: MIT
"""Replay the targeted extension around previously observed constant CT cubes."""

import argparse
import json
from io import BytesIO
from itertools import product
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import contrast_census as census
import contrast_holdout as h
import contrast_probe as probe
import numpy as np
from field_return import require
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent / "results/contrast/enriched"
PINS = "4fa52f70f400c2fa93773a451b27f62a92286480158974c01576955968fecdcf"
COUNT = 9
PROTOCOL = {
    "design": "Exploratory enrichment. Fixed after the first eight all-varying fields were known, before requesting any new cube. One reconstruction, spatial dependence expected.",
    "primary": "Count among all nine selected fields with one or more exactly constant 13^3 cubes in the 25-control reference. Count all byte values including zero.",
    "secondary": "Report constant controls, center-only misses and greedy first-flat agreement, unresolved controls and independent cold chunk counts per field. Retain zero effects. No rate extrapolation.",
    "screen": h.PROTOCOL["greedy"],
    "support": h.PROTOCOL["support"],
    "selection": "Zero flags and cautions, exclude the previous 82 warnings. Forbid any 13-cube payload intersecting any of 1,030 cumulative chunks. Full project margins may overlap prior data.",
    "order": "Rank by floor(1000 * minimum Euclidean fine-voxel distance from any of the 25 unrounded positions to any of the 19 prior flat controls), then segment, row and column.",
    "constraints": "First nine with <=24 cube chunks per field and <=120 in union, no repeated control or overlapping 13-cube. Different fields can share new native chunks.",
    "acquisition": "At most 128 serialized requests of 2 MiB each including retries. Cached pinned header. Do not replace fields on missing data. An incomplete reference blocks full-case reporting.",
}


def read(name):
    return json.loads((ROOT / name).read_bytes())


def prior():
    """Join three reported source inventories, requiring agreement on overlaps."""
    pins = probe.known_pins()
    route = json.loads((h.ROOT.parent / "route.json").read_bytes())
    inventories = [h.load("objects.json")["sha256"]] + [
        r["fine"]["sha256"] for r in route["sites"].values()
    ]
    for more in inventories:
        for k, v in more.items():
            require(pins.setdefault(k, v) == v, "Conflicting prior source pins")
    require(
        h.sha(h.pack(pins)) == PINS and len(pins) == 1031,
        "Different exposure inventory",
    )
    require(pins.pop(h.raw.HEADER) == h.raw.HEADER_PIN, "Header mismatch")
    return pins


def collision(centers, blocked):
    """A side-13 cube touches at most two chunks per axis. Test all corners."""
    low = (centers - 6) // 128
    high = (centers + 6) // 128
    require(np.all((high - low) <= 1), "Unexpected support span")
    mask = np.zeros(len(low), bool)
    for z, y, x in product([low, high], repeat=3):
        mask |= blocked[z[..., 0], y[..., 1], x[..., 2]].any(axis=1)
    return mask


def ranking(idx, pins, flat):
    blocked = np.zeros(tuple((x + 127) // 128 for x in h.raw.SHAPE), bool)
    keys = np.array(
        [[int(k) for k in path.removeprefix(h.raw.PREFIX).split("/")] for path in pins]
    )
    blocked[tuple(keys.T)] = True
    tree = cKDTree(flat)
    excluded = set(map(tuple, json.loads(h.GAPS.read_bytes())["extremes"]))
    require(len(excluded) == 82, "Changed prior fields")
    ranked = []
    stats = {}
    for s in sorted(map(str, idx["segments"])):
        rr, cc = np.nonzero((idx["flags_" + s] == 0) & (idx["caution_" + s] == 0))
        grid = h.index.grids(s)["fine"]
        shift = np.indices((5, 5)).reshape(2, -1) - 2
        src = grid[rr[:, None] + shift[0], cc[:, None] + shift[1]].astype(float)
        lo = idx["lower_zyx_" + s][rr, cc].astype(int)
        local = (src[..., ::-1] - lo[:, None, :]).astype("<f4")
        require(
            np.array_equal(local.astype(float) + lo[:, None, :], src[..., ::-1]),
            "Translation loss",
        )
        rounded = np.rint(local).astype(np.int64) + lo[:, None, :]
        eligible = np.flatnonzero(~collision(rounded, blocked))
        d = tree.query(src[eligible], workers=1)[0].min(axis=1)
        candidates = [
            (int(np.floor(1000 * dist)), s, int(rr[i]), int(cc[i]))
            for i, dist in zip(eligible, d, strict=True)
            if (s, int(rr[i]), int(cc[i])) not in excluded
        ]
        ranked.extend(candidates)
        stats[s] = len(candidates)
    return sorted(ranked), stats


def make_plan():
    meta, _, results = census.load()
    flat = np.array(
        [
            pos["xyz"]
            for pos, result in zip(meta["controls"], results["controls"], strict=True)
            if result["flat"]
        ]
    )
    require(flat.shape == (19, 3), "Unexpected seed count")
    idx = h.index.load()
    pins = prior()
    choices, stats = ranking(idx, pins, flat)
    rows = []
    allkeys = set()
    points = []
    lattice = set()
    for rank, (small, s, r, c) in enumerate(choices, 1):
        names = {(s, r + a, c + b) for a, b in product(range(-2, 3), repeat=2)}
        if not names.isdisjoint(lattice):
            continue
        xyz = h.index.grids(s)["fine"][r - 2 : r + 3, c - 2 : c + 3]
        lo, shape, full = h.crop(idx, s, r, c)
        centered = h.centers(xyz, lo, shape)
        pieces = set().union(*(h.chunks(p - 6, p + 7) for p in centered))
        if len(pieces) > 24 or len(allkeys | pieces) > 120:
            continue
        if (
            points
            and np.abs(np.asarray(points)[:, None, :] - centered).max(axis=2).min()
            <= 12
        ):
            continue
        a = np.abs(centered[:, None, :] - centered).max(axis=2)
        require(
            a[np.triu_indices(25, 1)].min() > 12
            and all(h.raw._key(k) not in pins for k in pieces),
            "Unexpected cube or history overlap",
        )
        distances = np.linalg.norm(
            xyz.astype(float).reshape(-1, 3)[:, None, :] - flat, axis=2
        )
        require(int(np.floor(1000 * distances.min())) == small, "Rank drift")
        i, j = np.unravel_index(distances.argmin(), distances.shape)
        rows.append(
            {
                "id": f"{s}-r{r}-c{c}",
                "segment": s,
                "center_rc": [r, c],
                "rank": rank,
                "nearest_millivoxels": small,
                "nearest_slot": int(i),
                "positive_xyz": flat[j].tolist(),
                "rounded_zyx": centered.tolist(),
                "lower_zyx": lo.tolist(),
                "shape_zyx": shape.tolist(),
                "support_chunks": len(pieces),
                "full_chunks": len(full),
                "chunks_zyx": list(map(list, sorted(pieces))),
                "additional_chunks": len(pieces - allkeys),
                "previously_touched_full": sum(h.raw._key(k) in pins for k in full),
            }
        )
        allkeys.update(pieces)
        lattice.update(names)
        points.extend(centered.tolist())
        if len(rows) == COUNT:
            break
    require(
        len(rows) == COUNT and len(lattice) == COUNT * 25 and len(allkeys) <= 120,
        "No valid roster",
    )
    request = h.raw.prepare(h.boxes(rows))
    require(
        set(request["objects"]) == {h.raw.HEADER} | {h.raw._key(k) for k in allkeys}
        and not set(request["objects"]).intersection(pins),
        "Outside acquisition plan",
    )
    return {
        "candidates": stats,
        "prior": len(pins),
        "fields": len(rows),
        "controls": len(lattice),
        "all_cubes": len(allkeys),
        "per_field_cold": sum(r["support_chunks"] for r in rows),
        "sample": "PHerc0343P",
        "volume": h.raw.VOLUME,
        "request_sha256": h.sha(h.pack(request)),
        "rows": rows,
    }


def grade(plan, arrays):
    rows = [{**row, "segment": row["id"]} for row in plan["rows"]]
    totals = h.summarize(rows, arrays)
    for record, row in zip(totals["rows"], plan["rows"], strict=True):
        record["id"] = record["segment"]
        record["segment"] = row["segment"]
    totals["cold_chunk_sum"] = totals.pop("chunks")
    totals["reference_union"] = plan["all_cubes"]
    return totals


def methods_sha():
    return h.sha(
        Path(__file__)
        .read_text(encoding="utf-8")
        .split("\ndef methods_sha():", 1)[0]
        .encode()
    )


def replay():
    lock = read("lock.json")
    require(
        lock["methods"] == methods_sha() and lock["protocol"] == PROTOCOL,
        "Changed targeted methods",
    )
    require(
        lock["holdout_methods"] == h.methods_sha256(), "Different witness algorithm"
    )
    plan = make_plan()
    require(
        h.pack(plan) == (ROOT / "plan.json").read_bytes()
        and h.sha(h.pack(plan)) == lock["plan_sha256"],
        "Different roster",
    )
    return plan


def archive(plan, arrays):
    buf = BytesIO()
    files = {
        "README.txt": h.CREDIT.replace("Per-segment", "Per-field")
        .replace("CONTRAST_HOLDOUT", "CONTRAST_ENRICHED")
        .encode("utf-8"),
        "plan.json": h.pack(plan),
    }
    for row in plan["rows"]:
        files[row["id"] + ".u8"] = arrays[row["id"]].tobytes()
    with ZipFile(buf, "w") as z:
        for name, data in sorted(files.items()):
            entry = ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, data)
    return buf.getvalue()


def unpack(plan, payload):
    require(len(payload) < 1024**2, "Unexpected archive size")
    with ZipFile(BytesIO(payload)) as z:
        require(
            len(z.infolist()) == COUNT + 2
            and all(
                e.compress_type == ZIP_STORED and e.file_size <= 1024**2
                for e in z.infolist()
            ),
            "Unexpected ZIP members",
        )
        arrays = {
            r["id"]: np.frombuffer(z.read(r["id"] + ".u8"), np.uint8).reshape(h.SHAPE)
            for r in plan["rows"]
        }
    require(archive(plan, arrays) == payload, "Archive mismatch")
    return arrays


def extract(reader, rows):
    return {
        row["id"]: np.stack([reader.read(*b) for b in h.boxes([row])]) for row in rows
    }


def report(plan, arrays, objects):
    return {
        **grade(plan, arrays),
        "cubes_sha256": h.sha(archive(plan, arrays)),
        "objects_sha256": h.sha(h.pack(objects)),
        "lock_sha256": h.sha((ROOT / "lock.json").read_bytes()),
    }


def verify(cache=None, *, fetch=False, max_mib=None):
    plan = replay()
    boxes = h.boxes(plan["rows"])
    objects = read("objects.json")
    pins = objects["sha256"]
    require(
        objects["plan"] == h.raw.prepare(boxes)
        and set(pins) == set(objects["plan"]["objects"])
        and pins[h.raw.HEADER] == h.raw.HEADER_PIN,
        "Unexpected object list",
    )
    data = (ROOT / "cubes.zip").read_bytes()
    result = report(plan, unpack(plan, data), objects)
    require(
        h.pack(result) == (ROOT / "report.json").read_bytes(),
        "Different targeted result",
    )
    if fetch:
        require(
            cache is not None and type(max_mib) is int and 1 <= max_mib <= 256,
            "Use --cache DIR --fetch --max-mib N (1..256)",
        )
    else:
        require(max_mib is None, "--max-mib requires --fetch")
    if cache is not None:
        reader = h.raw.Reader(
            cache, workers=1, budget=(max_mib or 0) * 1024**2, pins=pins
        )
        receipt = reader.fetch(boxes) if fetch else reader.verify(boxes)
        require(
            receipt == objects and archive(plan, extract(reader, plan["rows"])) == data,
            "Native replay mismatch",
        )
    return {k: v for k, v in result.items() if k != "rows"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", required=True)
    parser.add_argument(
        "--cache",
        type=Path,
        help="Also verify original chunk bytes against source pins",
    )
    parser.add_argument(
        "--fetch", action="store_true", help="Allow missing public CT downloads"
    )
    parser.add_argument(
        "--max-mib", type=int, help="Payload limit for --fetch, at most 256 MiB"
    )
    a = parser.parse_args()
    print(json.dumps(verify(a.cache, fetch=a.fetch, max_mib=a.max_mib), indent=2))


if __name__ == "__main__":
    main()
