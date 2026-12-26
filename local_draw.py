"""Geometry-only sampling from original TIFXYZ. No image requests or registration."""

import argparse
import json
from collections import Counter, deque
from pathlib import Path

import numpy as np
from local_source import PINS, ROOT, SAMPLES, checked, digest, grid, load, scan
from local_v2 import sizes


def sample_for(sample):
    info = [scan(sample, side) for side in ("old", "new")]
    old, new = (x["id"] for x in info)
    bounds = np.minimum(*[x["header"]["shape"] for x in info])
    sources = load("source")
    groups = {s: {} for s in ("train", "test")}
    counts = {}
    for key in sorted(sources):
        s, segment = key.split("/")
        if sample != s:
            continue
        zyx = grid(sample, segment)[..., ::-1]
        ok = (zyx >= 0).all(axis=2)
        ijk = np.floor(zyx / 64).astype(int)
        near = ok & (np.abs(zyx - (ijk * 64 + 31.5)) <= 14).all(axis=2)
        room = (
            near
            & ((ijk - [1, 0, 0]) >= 0).all(axis=2)
            & ((ijk + [2, 1, 1]) * 64 <= bounds).all(axis=2)
        )
        usable = room & (ijk[..., 0] % 16 != 0) & (ijk[..., 0] % 16 != 15)
        rows = {"train": [], "test": []}
        for r, c in np.argwhere(usable):
            pos = tuple(map(int, ijk[r, c]))
            z, y, x = (v // 16 for v in pos)
            split = "test" if (2 * z + y + x) % 3 == 0 else "train"
            priority = digest(f"surface-shards-v1|{s}|{segment}|{r}|{c}".encode())
            rows[split].append((priority, int(r), int(c), pos))
        counts[segment] = {
            "valid": int(ok.sum()),
            "near": int(near.sum()),
            "in_bounds": int(room.sum()),
            "qualified": int(usable.sum()),
            "available": {k: len(v) for k, v in rows.items()},
        }
        for k, v in rows.items():
            groups[k][segment] = deque(sorted(v))
    picked = []
    report = {}
    old_blocks = set()
    new_blocks = set()
    for split, limit in [("train", 128), ("test", 64)]:
        chosen = []
        while len(chosen) < limit:
            count = len(chosen)
            for segment, options in groups[split].items():
                if len(chosen) == limit:
                    break
                while options:
                    order, r, c, pos = options.popleft()
                    orig = tuple(v // 2 for v in pos)
                    z, y, x = pos
                    target = {(z + d, y, x) for d in (-1, 0, 1)}
                    if orig in old_blocks or new_blocks.intersection(target):
                        continue
                    old_blocks.add(orig)
                    new_blocks.update(target)
                    chosen.append(
                        {
                            "segment": segment,
                            "rc": [r, c],
                            "ijk": list(pos),
                            "split": split,
                            "order_sha256": order,
                        }
                    )
                    break
            if count == len(chosen):
                break
        keys = [tuple(v // 16 for v in k["ijk"]) for k in chosen]
        tally = Counter("/".join(map(str, index)) for index in keys)
        summary = {
            "n": len(chosen),
            "shards": len(tally),
            "shard_counts": dict(tally),
            "segments": dict(Counter(k["segment"] for k in chosen)),
        }
        if sample == "PHerc0343P":
            inventory = sizes()
            native = Counter(
                int(inventory[tuple(v // 2 for v in k["ijk"])]) for k in chosen
            )
            if set(native) - {0, 128**3}:
                raise ValueError("Selected a malformed object")
            summary["source_sizes"] = {str(k): v for k, v in native.items()}
        report[split] = summary
        picked.extend(chosen)
    if len(picked) != len(old_blocks) or len(new_blocks) != 3 * len(picked):
        raise ValueError("Duplicated source or target")
    if report["train"]["shard_counts"].keys() & report["test"]["shard_counts"].keys():
        raise ValueError("Shard leakage")
    return {"old": old, "new": new, "counts": counts, "summary": report, "rows": picked}


def draw():
    protocol = checked(ROOT / "protocol.md", PINS["protocol.md"])
    return {
        "format": "surface-shards-v1",
        "protocol_sha256": digest(protocol),
        "samples": {s: sample_for(s) for s in SAMPLES},
    }


def verify():
    observed = draw()
    raw = (
        json.dumps(observed, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    if raw != checked(ROOT / "roster.json", PINS["roster.json"]):
        raise ValueError("Geometry draw differs from frozen roster")
    return observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group()
    args.add_argument("--out", type=Path, help="Write a new verified roster")
    args.add_argument(
        "--verify", action="store_true", help="Verify without writing (default)"
    )
    opt = parser.parse_args()
    roster = verify()
    if opt.out:
        with opt.out.open("x", encoding="utf-8", newline="\n") as file:
            file.write(
                json.dumps(roster, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
    for sample, record in roster["samples"].items():
        print(sample, len(record["rows"]), "sites, exact roster match")


if __name__ == "__main__":
    main()
