"""Check the 40 earlier crops against the documented public 9 µm training masks."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import requests
from ink_split import MANIFEST, OUT, SEGMENTS, read, sha
from numcodecs import blosc

BASE = "https://huggingface.co/buckets/scrollprize/datasets/resolve/ink_9um/labels/native9-scrollprizeorg-21slices/"


def decode(raw, expected):
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Changed training mask")
    a = np.frombuffer(blosc.decompress(raw), np.uint8).reshape(28, 128, 128)
    if a[:14].any() or a[15:].any():
        raise ValueError("Wrong annotation plane")
    return a[14] != 0


def check(cache=None, online=False):
    pins = read(OUT / "native-overlap.json")
    if [(r["segment"], r["tile"]) for r in pins] != [
        (r["segment"], r["tile"]) for r in MANIFEST["tiles"]
    ]:
        raise ValueError("Incorrect prior sample")
    totals = dict(ink=0, supervision=0)
    paired = OUT.parent / "paired"
    manifest = read(paired / "sha256.json")
    for s in SEGMENTS:
        wrap = (
            MANIFEST["segments"][s]["label_path"]
            .split("/")[2]
            .split("-")[1]
            .split("_")[0]
        )
        pack = paired / (s + ".npz")
        if sha(pack) != manifest[pack.name]:
            raise ValueError("Changed previous crop archive")
        with np.load(pack, allow_pickle=False) as p:
            coords = p["tile_rc"].tolist()
            masks = {k: p[k] for k in totals}
        for row in [r for r in pins if r["segment"] == s]:
            i = coords.index(row["tile"])
            r, c = row["tile"]
            for key, field in [
                ("ink", "inklabels"),
                ("supervision", "supervision_mask"),
            ]:
                m = row[key]
                url = BASE + f"{wrap}/{wrap}_{field}.zarr/0/0.{r}.{c}"
                left = masks[key][i] != 0
                count = int(left.sum())
                if (
                    m["url"] != url
                    or m["delta"]
                    or m["original"] != count
                    or m["hf_count"] != count
                ):
                    raise ValueError("Inconsistent mask counts")
                if cache or online:
                    path = cache / f"{wrap}_{field}-{r}-{c}" if cache else None
                    if path and path.is_file():
                        raw = path.read_bytes()
                    elif online:
                        response = requests.get(url, timeout=(10, 40))
                        response.raise_for_status()
                        raw = response.content
                    else:
                        raise FileNotFoundError(path)
                    right = decode(raw, m["digest"])
                    if not np.array_equal(left, right):
                        raise ValueError("Training labels differ")
                    if path and not path.exists():
                        cache.mkdir(parents=True, exist_ok=True)
                        with path.open("xb") as f:
                            f.write(raw)
                totals[key] += count
    return totals


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--fetch",
        action="store_true",
        help="Read public label chunks and compare every bit.",
    )
    ap.add_argument(
        "--cache",
        type=Path,
        help="Use a folder of verified compressed training mask chunks.",
    )
    args = ap.parse_args()
    print(
        "Mask comparisons" if args.fetch or args.cache else "Recorded counts only",
        check(args.cache, args.fetch),
    )
