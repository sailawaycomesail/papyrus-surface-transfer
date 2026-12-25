"""Re-render all fixed PHerc0009B fields and compare exact CT and geometry."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from nine_render import (
    DEC,
    OLD,
    ORDER,
    ROOT,
    SIDE,
    access,
    case,
    chunks,
    digest,
    grids,
    layer,
    require,
    scan,
)


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    with path.open("x") as f:
        print(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), file=f)


def pinned(path):
    return sha256(path.read_bytes()).hexdigest()


def check(name):
    for key, h in read(ROOT / name).items():
        require(pinned(ROOT.parents[1] / key) == h, "Changed frozen input " + key)


def verify(folder=ROOT):
    check("freeze.json")
    plan = read(ROOT / "plan.json")
    record = read(folder / "study.json")
    require(record["order"] == plan["order"] == list(ORDER), "Method order")
    valid = []
    for f, p in zip(record["fields"], plan["fields"], strict=True):
        require(
            f["origin"] == p["origin"] and f["file"] == p["file"], "Different field"
        )
        path = folder / f["file"]
        require(pinned(path) == f["sha256"], "Field file hash")
        with np.load(path, allow_pickle=False) as data:
            require(set(data) == {"ct", "valid"}, "Unknown field member")
            a, v = data["ct"], data["valid"]
        require(
            v.dtype == bool
            and v.shape == (len(ORDER), SIDE, SIDE)
            and digest(v) == p["valid"] == f["valid"],
            "Geometry mask changed",
        )
        require(
            a.dtype == np.uint8
            and a.shape == (len(ORDER), 21, SIDE, SIDE)
            and digest(a) == f["ct"],
            "CT changed",
        )
        require(
            not np.any(a * (~v[:, None])) and np.array_equal(a[4], a[-1] * v[4]),
            "Invalid gated pixels",
        )
        valid.append(v)
    for key, n in plan["unique_chunks"].items():
        require(len(record["inputs"][key]) == n, "Scan count changed")
    require(
        len(record["inputs"]["layers"]) == len(plan["fields"]), "Layer count changed"
    )
    return np.stack(valid)


def warm(vol, point):
    vol.chunk(point)


def run(out, fetch, workers):
    check("freeze.json")
    plan = read(ROOT / "plan.json")
    g = grids(fetch)
    (out / "fields").mkdir(parents=True, exist_ok=False)
    heights = {OLD: {}, DEC: {}, "layers": {}}
    record = {"order": list(ORDER), "fields": [], "inputs": heights}
    with access(fetch), ThreadPoolExecutor(workers) as pool:
        volumes = {k: scan(k) for k in (OLD, DEC)}
        pending = {}
        refs = []
        # Queue each unique scan chunk once, in order of first use.
        for p in plan["fields"]:
            refs.append(pool.submit(layer, p["origin"]))
            for key, box in p["boxes"].items():
                for pt in chunks(box):
                    if (key, pt) not in pending:
                        pending[key, pt] = pool.submit(warm, volumes[key], pt)
        for i, p in enumerate(plan["fields"]):
            refs[i].result()
            for key, box in p["boxes"].items():
                for pt in chunks(box):
                    pending[key, pt].result()
            stacks, support, _, inputs = case(
                g, p["origin"], volumes, workers, p["boxes"]
            )
            ct = np.stack([stacks[name] for name in ORDER])
            valid = np.stack([support[name] for name in ORDER])
            require(digest(valid) == p["valid"], "Changed geometry")
            for key, raw in inputs.items():
                for addr, h in raw.items():
                    require(
                        heights[key].setdefault(addr, h) == h,
                        "Chunk changed during study",
                    )
            target = out / p["file"]
            with target.open("xb") as f:
                np.savez_compressed(f, ct=ct, valid=valid)
            record["fields"].append(
                {
                    "origin": p["origin"],
                    "file": p["file"],
                    "sha256": pinned(target),
                    "ct": digest(ct),
                    "valid": digest(valid),
                }
            )
            print(i + 1, p["file"], digest(ct)[:12], flush=True)
    write(out / "study.json", record)
    verify(out)
    return record


def compare(result):
    original = read(ROOT / "study.json")

    def scientific(data):
        return {
            "inputs": data["inputs"],
            "order": data["order"],
            "fields": [
                {k: v for k, v in f.items() if k != "sha256"} for f in data["fields"]
            ],
        }

    require(
        scientific(result) == scientific(original),
        "Changed input chunks, CT or validity masks",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replay", type=Path)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = ap.parse_args()
    if args.replay:
        compare(run(args.replay, args.fetch, args.workers))
    else:
        require(not args.fetch, "Use --replay NEW with --fetch")
        verify()
    print("All fields verified")
