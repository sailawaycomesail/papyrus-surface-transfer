"""Post-measurement audit of pixel placement and depth direction on held-out CT.

The archival tiles never enter inference. This compares the independently sampled
source CT with the organizer's tiled 28-layer surface volume.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

import numpy as np
from ct import fetch
from ink import MANIFEST, PLANES, SIZE, digest
from ink_split import OUT, SEGMENTS, boxes, freeze, lock_or_compare, read
from probes import ncc


def assemble(origin, chunks):
    result = np.empty((21, SIZE, SIZE), np.uint8)
    start = np.asarray(origin)
    for k in boxes(start, start + 127, 128):
        base = np.array(k) * 128
        lo = np.maximum(base, start)
        hi = np.minimum(base + 128, start + 128)

        def region(p, lo=lo, hi=hi):
            return tuple(slice(i, j) for i, j in zip(lo - p, hi - p, strict=True))

        result[(slice(None), *region(start))] = chunks[k][(PLANES, *region(base))]
    return result


def read_chunk(item):
    key, path, expected = item
    raw = fetch(path)
    h = sha256(raw).hexdigest()
    if expected is not None and expected != h:
        raise ValueError("Changed archived layer chunk")
    return key, h, np.frombuffer(raw, "u1").reshape(28, 128, 128)


def check(workers):
    freeze()
    dest = OUT / "source-check.json"
    prior = read(dest)["chunk_hashes"] if dest.is_file() else {}
    pins = {}
    results = []
    for s in SEGMENTS:
        rows = [r for r in read(OUT / "test.json") if r["segment"] == s]
        keys = {tuple(k) for r in rows for k in r["legacy_surface_tile_rc"]}
        prefix = MANIFEST["segments"][s]["layers_path"] + "0/0/"
        work = [(k, prefix + f"{k[0]}/{k[1]}") for k in sorted(keys)]
        chunks = {}
        with ThreadPoolExecutor(workers) as pool:
            for key, h, arr in pool.map(
                read_chunk, [(k, p, prior.get(p)) for k, p in work]
            ):
                pins[prefix + f"{key[0]}/{key[1]}"] = h
                chunks[key] = arr
        with np.load(OUT / "test" / (s + ".npz"), allow_pickle=False) as z:
            source = z["native"]
        if digest(source) != read(OUT / "testing.json")[s]["native"]:
            raise ValueError("Wrong native stack")
        for r, x in zip(rows, source, strict=True):
            y = assemble(r["origin_rc"], chunks)
            results.append(
                dict(
                    segment=s,
                    origin_rc=r["origin_rc"],
                    archived_stack_sha256=digest(y),
                    ncc=round(float(ncc(x, y)), 7),
                    reversed_ncc=round(float(ncc(x[::-1], y)), 7),
                    mae=round(float(np.abs(x.astype(float) - y).mean()), 7),
                )
            )
        print(s, len(keys), "chunks", flush=True)
    summary = {"chunk_hashes": pins, "sites": results}
    lock_or_compare(dest, summary)
    for k in ("ncc", "reversed_ncc", "mae"):
        print(k, np.percentile([r[k] for r in results], [0, 50, 100]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=3)
    check(parser.parse_args().workers)
