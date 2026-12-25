"""Check the frozen index, selected rays at all depths, and optional local history.

With no arguments, only public geometry and manifests are needed. Supplying
--cache roots additionally compares an exact historical cache snapshot. The
latter is machine-specific. No voxel payload, ink mask or score is decoded.
"""

import argparse
import json
import struct
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path

import google_crc32c
import numpy as np

import pooled_grid as pg
from continuous_plan import FLAGS, RES, ROOT, history, read, sha
from ink_patch import released


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def scan(folder, shape, payload, fill):
    """Read cached Zarr metadata, range names/sizes and shard tables only."""
    header = read(folder / "zarr.json")
    cfg = header["codecs"][0]["configuration"]
    require(
        header["shape"] == list(shape)
        and header["chunk_grid"]["configuration"]["chunk_shape"] == [1024] * 3
        and cfg["chunk_shape"] == [64] * 3
        and cfg["index_location"] == "end"
        and [x["name"] for x in cfg["index_codecs"]] == ["bytes", "crc32c"]
        and cfg["index_codecs"][0]["configuration"]["endian"] == "little",
        "Unexpected array format",
    )
    tables = {}
    ranges = defaultdict(list)
    for f in (folder / "c").glob("*/*/*"):
        x, ext = f.name.split(".", 1)
        require(f.is_file() and not f.is_symlink(), "Expected a local file")
        block = tuple(map(int, (f.parent.parent.name, f.parent.name, x)))
        if ext == "-65540":
            require(f.stat().st_size in (0, 65540), "Wrong table length")
            tables[block] = f
        else:
            lo, hi = map(int, ext.split("-"))
            n = f.stat().st_size
            require(n == hi - lo + 1 > 0, "Wrong payload size")
            ranges[block].append((lo, n))
    require(ranges.keys() <= tables.keys(), "Missing shard table")
    stats = Counter(
        roots=1, index_files=len(tables), range_files=sum(map(len, ranges.values()))
    )
    dims = (np.asarray(shape) + 63) // 64
    for block, f in tables.items():
        base = np.asarray(block) * 16
        length = np.minimum(dims - base, 16)
        require((base >= 0).all() and (length > 0).all(), "Out-of-range shard")
        sl = tuple(slice(b, b + n) for b, n in zip(base, length, strict=True))
        raw = f.read_bytes()
        if not raw:
            require(not ranges[block], "Missing shard with payload")
            fill[sl] = True
            stats["missing_shards"] += 1
            continue
        require(
            len(raw) == 65540
            and google_crc32c.value(raw[:-4]) == struct.unpack("<I", raw[-4:])[0],
            "Bad shard index CRC32C",
        )
        t = np.frombuffer(raw[:-4], dtype="<u8").reshape(-1, 2)
        absent = t == np.iinfo(np.uint64).max
        require(np.array_equal(absent[:, 0], absent[:, 1]), "Partially absent cell")
        fill[sl] |= absent[:, 0].reshape(16, 16, 16)[tuple(map(slice, length))]
        by_range = {tuple(t[i]): i for i in np.flatnonzero(~absent[:, 0])}
        require(len(by_range) == int((~absent[:, 0]).sum()), "Ambiguous byte range")
        for loc in ranges[block]:
            ijk = base + np.unravel_index(by_range[loc], (16, 16, 16))
            require((ijk < dims).all(), "Out-of-range chunk")
            payload[tuple(ijk)] = True
    return stats


def reconstruct(case, actual, receipt, folders):
    _, sample, _ = pg.CASES[case]
    reg = read(RES / f"{sample}.json")
    for ident, shape, bit in [
        (reg["old_id"], reg["source_shape_zyx"], 1),
        (reg["new_id"], reg["target_shape_zyx"], 2),
    ]:
        payload = np.zeros_like(actual, bool)
        fill = np.zeros_like(actual, bool)
        stats = Counter()
        for root in folders:
            for f in (root / sample / "volumes").glob(ident + "-*/0/zarr.json"):
                stats.update(scan(f.parent, shape, payload, fill))
        require(dict(stats) == receipt["volumes"][ident], "Different cache inventory")
        require(
            np.array_equal(payload, actual & bit > 0)
            and np.array_equal(fill, actual & (bit * 4) > 0),
            "Snapshot differs",
        )


def full_depth(g, row, shape):
    """Compute all rays on the whole rectangle, then split the bounding boxes."""
    y, x, h, w = row["context_rc"]
    size = (h + 2, w + 2)
    q, off = pg.patch(g, (y - 1, x - 1), size)
    xyz, n, ok = pg.lattice(q, off, size)
    require(ok.all() and h % 64 == w % 64 == 0, "Incomplete geometry")
    covered = set()
    for i, j in product(range(1, h + 1, 64), range(1, w + 1, 64)):
        sl = np.s_[i : i + 64, j : j + 64]
        p = pg.points(xyz[sl], n[sl], ok[sl]).reshape(-1, 3)
        low = np.floor(p.min(0)).astype(int)[::-1]
        high = np.ceil(p.max(0)).astype(int)[::-1]
        require((low >= 0).all() and (high < shape).all(), "Out-of-bounds rays")
        covered.update(
            product(
                *(range(i // 64, j // 64 + 1) for i, j in zip(low, high, strict=True))
            )
        )
    return covered


def check(folders=()):
    plan = read(ROOT / "plan.json")
    meta = read(ROOT / "history.json")
    require(
        meta["flags"] == FLAGS
        and plan["history"] == sha256((ROOT / "history.npz").read_bytes()).hexdigest(),
        "Changed history",
    )
    result = {}
    with np.load(ROOT / "history.npz", allow_pickle=False) as z:
        for case in ("46527", "w016"):
            record = meta["cases"][case]
            mask = z[case]
            require(
                sha(mask) == record["sha256"]
                and list(mask.shape) == record["shape_zyx"],
                "Wrong index digest or dimensions",
            )
            bits = {**FLAGS, "either_payload": 3, "any_history": 255}
            require(
                {k: int(np.count_nonzero(mask & b)) for k, b in bits.items()}
                == record["counts"],
                "Bad history counts",
            )
            rebuilt, uv, shape = history(case, mask & 15)
            require(np.array_equal(mask, rebuilt), "Different reservations")
            if folders:
                reconstruct(case, mask, record, folders)
            g = released(case)
            used = set()
            for row in plan["rows"]:
                if row["case"] != case:
                    continue
                chunks = full_depth(g, row, shape)
                require(
                    np.array(sorted(chunks)).tolist() == row["chunks_zyx"]
                    and len(chunks) == row["total_chunks"],
                    "Different full-depth footprint",
                )
                require(chunks.isdisjoint(used), "Overlapping windows")
                used.update(chunks)
                flags = mask[tuple(np.array(sorted(chunks)).T)]
                require(
                    not np.any(flags & (255 if row["group"] == "fresh" else 224)),
                    "Forbidden historical overlap",
                )
                hits = {k: int(np.count_nonzero(flags & b)) for k, b in bits.items()}
                require(hits == row["overlap"], "Different overlap receipt")
                r, c, h, w = row["context_rc"]
                lo = np.array([r - 1, c - 1]) * 9596
                hi = np.array([r + h + 1, c + w + 1]) * 9596
                gaps = np.maximum(uv[:, 0] - hi, lo - uv[:, 1]).max(1)
                require(gaps.min() >= 0, "Old UV overlap")
                result[row["id"]] = {
                    "chunks": len(chunks),
                    "prior_payloads": hits["either_payload"],
                    "min_prior_uv_gap_nm": int(gaps.min()),
                }
    require(len(result) == len(plan["rows"]) == 5, "Incomplete roster")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache",
        nargs="+",
        type=Path,
        default=(),
        help="Optional historical SCROLL_CACHE roots to verify",
    )
    print(json.dumps(check(p.parse_args().cache), indent=2))
