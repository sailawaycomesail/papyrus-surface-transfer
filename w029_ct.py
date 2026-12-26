"""Fetch and prepare exactly the 42 PHerc1667 fields. No mark values."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import requests
from nine_labels import BASE, require
from nine_overlap import digest, windows
from w029_support import ROOT, SAMPLE, SEGMENT, VOLUME

SOURCE = f"{SAMPLE}/segments/{SEGMENT}/surface-volumes/2.399um-0.22m-78keV-volume-{VOLUME}.zarr/2/"
HEADER = "6e33b6b5d93db9cc803d66590a5a41efd960abeb46281f5595b6b7f1dc5a8b9a"


def plan():
    protocol = json.loads((ROOT / "protocol.json").read_bytes())
    raw = (ROOT / "support.json").read_bytes()
    require(sha256(raw).hexdigest() == protocol["support_sha256"], "Support changed")
    origins = [tuple(f["origin"]) for f in json.loads(raw)["fields"]]
    require(
        len(origins) == protocol["fields"]
        and len(windows(origins)) == protocol["windows"],
        "Different roster",
    )
    return origins


def get(cache, key, expected, length, fetch):
    path = cache / key
    existing = path.is_file()
    if existing:
        raw = path.read_bytes()
    else:
        if not fetch:
            raise FileNotFoundError(key)
        for attempt in range(4):
            try:
                r = requests.get(BASE + key, allow_redirects=False, timeout=35)
                r.raise_for_status()
                require(r.status_code == 200, "Expected complete CT download")
                raw = r.content
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    stamp = sha256(raw).hexdigest()
    require(
        (not length or length == len(raw)) and (expected is None or stamp == expected),
        "Changed source " + key,
    )
    if not existing:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(raw)
        os.replace(tmp.name, path)
    return raw, stamp


def pool(raw):
    """21 four-layer means on the native level-2 XY lattice."""
    require(len(raw) == 109 * 128 * 128, "Wrong layer extent")
    planes = np.frombuffer(raw, "u1").reshape(109, 128, 128)
    return np.rint(
        planes[13:97].reshape(21, 4, 128, 128).mean(1, dtype=np.float32)
    ).astype("u1")


def build(cache, out, fetch=False):
    known = ROOT / "ct.json"
    previous = json.loads(known.read_bytes()) if known.is_file() else None
    origins = plan()
    header = SOURCE + ".zarray"
    get(cache, header, HEADER, None, fetch)

    def tile(o):
        r, c = o
        key = SOURCE + f"0/{r // 128}/{c // 128}"
        raw, stamp = get(
            cache,
            key,
            previous["sources"][key] if previous else None,
            109 * 128 * 128,
            fetch,
        )
        return pool(raw), key, stamp

    with ThreadPoolExecutor(max_workers=3) as workers:
        rows = list(workers.map(tile, origins))
    ct = np.stack([x[0] for x in rows])
    valid = ct[:, 2:19].any(axis=1)
    require(valid.any((1, 2)).all(), "Empty CT field")
    result = {
        "sources": {header: HEADER, **{k: h for _, k, h in rows}},
        "ct": digest(ct),
        "valid": digest(valid),
        "origins": [list(o) for o in origins],
        "signal": int(valid.sum()),
    }
    require(previous is None or previous == result, "Different pooled CT")
    with out.open("xb") as f:
        np.savez(f, ct=ct, valid=valid, origins=np.array(origins, dtype="<i8"))
    return result


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--cache", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--fetch", action="store_true")
    a.add_argument("--record", type=Path)
    args = a.parse_args()
    receipt = build(args.cache, args.out, args.fetch)
    if args.record:
        with args.record.open("x") as f:
            print(json.dumps(receipt, sort_keys=True, indent=2), file=f)
    print("CT", receipt["ct"], "signal", receipt["signal"])
