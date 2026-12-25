"""Materialize the fixed native training set or five paired test views from public CT."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from ct import fetch
from ink import (
    CACHE,
    HERE,
    MANIFEST,
    PLANES,
    SIZE,
    digest,
    render,
    sampling_points,
)
from ink_split import (
    METHODS,
    OUT,
    REG,
    SEGMENTS,
    actual_chunks,
    freeze,
    geometry,
    historic,
    lock_or_compare,
    read,
    sha,
    slices,
    training,
    verify,
)

TEMP = Path(os.environ.get("INK_TRANSFER_CACHE", HERE.parent / "work" / "ink-transfer"))


def patch_truth(record, sup, ink, origin):
    sl = slices(origin)
    y = np.where(sup[sl], ink[sl].astype(np.int8), -1).astype(np.int8)
    if y.shape != (SIZE, SIZE) or int((y >= 0).sum()) != record["n_supervised"]:
        raise ValueError("Supervision mismatch")
    return y


def native_file(row, expected):
    s = row["segment"]
    path = (
        MANIFEST["segments"][s]["layers_path"]
        + "0/0/"
        + "/".join(map(str, row["tile"]))
    )
    if expected is None:
        raw = (CACHE / path).read_bytes() if (CACHE / path).is_file() else fetch(path)
    else:
        dest = CACHE / path
        if dest.is_file() and sha(dest) == expected:
            raw = dest.read_bytes()
        else:
            raw = fetch(path)
    if (
        len(raw) != 28 * SIZE * SIZE
        or expected is not None
        and digest(np.frombuffer(raw, "u1")) != expected
    ):
        raise ValueError("Source surface chunk mismatch")
    return raw


def pack(path, records):
    values = {k: np.stack([r[k] for r in records]) for k in records[0]}
    hashes = {k: digest(x) for k, x in values.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez(f, **values)
    temp.replace(path)
    return hashes


def make_training(workers):
    rows = read(OUT / "train.json")
    tests = read(OUT / "test.json")
    verify(tests)
    if rows != training(tests):
        raise ValueError("Unexpected roster")
    expected = read(OUT / "training.json") if (OUT / "training.json").exists() else None
    report = {}
    for s in SEGMENTS:
        _, sup, ink = historic(s, classes=True)
        batch = [x for x in rows if x["segment"] == s]
        hashes = expected[s]["source_sha256"] if expected else [None] * len(batch)
        result = []
        pins = []
        with ThreadPoolExecutor(workers) as pool:
            for row, raw in zip(
                batch, pool.map(native_file, batch, hashes), strict=True
            ):
                pins.append(digest(np.frombuffer(raw, "u1")))
                o = np.array(row["tile"], dtype=np.int32) * SIZE
                result.append(
                    dict(
                        native=np.frombuffer(raw, "u1").reshape(28, SIZE, SIZE)[PLANES],
                        truth=patch_truth(row, sup, ink, o),
                        origin_rc=o,
                    )
                )
        report[s] = dict(
            source_sha256=pins, arrays=pack(TEMP / "train" / (s + ".npz"), result)
        )
        print(s, len(batch), "native training patches", flush=True)
    lock_or_compare(OUT / "training.json", report)


def make_test(workers):
    freeze()
    rows = read(OUT / "test.json")
    verify(rows)
    report = {}
    for s in SEGMENTS:
        grid, sup, ink = historic(s, classes=True)

        def sample(row, grid=grid, sup=sup, ink=ink):
            origin = np.array(row["origin_rc"], dtype=np.int32)
            g, off = geometry(grid, origin)
            used = set()
            out = dict(truth=patch_truth(row, sup, ink, origin), origin_rc=origin)
            for key in METHODS:
                xyz = sampling_points(g["identity" if key == "native" else key], off)
                chunks = actual_chunks(xyz)
                used.update(chunks)
                if not used <= set(map(tuple, row["all_ct_chunks_zyx"])):
                    raise ValueError("Unplanned input")
                out[key] = render(REG["old_id" if key == "native" else "new_id"], xyz)
            if sorted(map(list, used)) != row["all_ct_chunks_zyx"]:
                raise ValueError("Incomplete footprint")
            return out

        with ThreadPoolExecutor(workers) as pool:
            result = list(pool.map(sample, [r for r in rows if r["segment"] == s]))
        report[s] = pack(TEMP / "test" / (s + ".npz"), result)
        print(s, len(result), "matched test patches", flush=True)
    lock_or_compare(OUT / "testing.json", report)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("part", choices=["train", "test"])
    a.add_argument("--workers", type=int, choices=range(1, 7), default=3)
    args = a.parse_args()
    (make_training if args.part == "train" else make_test)(args.workers)
