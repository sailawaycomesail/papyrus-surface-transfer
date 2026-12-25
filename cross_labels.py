"""Rebuild the PHerc0139 w016 validation labels without reading any CT or surface layers.

The default build reads only a local pin-checked cache. The optional fetch command
contacts the original publisher for the three annotation arrays and no other data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from numcodecs import blosc
from scipy.ndimage import maximum_filter

SOURCE = Path(__file__).with_name("w016_sources.json")
CASE = "pherc0139-w016"
FOLDER = "ink_9um/labels/aligned-scrollprizeorg-21slices/" + CASE + "/" + CASE + "_"
API = "https://huggingface.co/api/buckets/scrollprize/datasets/tree/"
FILES = "https://huggingface.co/buckets/scrollprize/datasets/resolve/"
LAYERS = ("validation_mask", "supervision_mask", "inklabels")
SUFFIX = {".zattrs": ".zattrs", ".zgroup": ".zgroup", "0/.zarray": "0_.zarray"}
HEIGHT, WIDTH, SIDE = 7020, 7220, 128
PLANE, DEPTH = 10, 21
RADIUS = SIDE - 1
EMPTY = np.zeros((SIDE, SIDE), dtype=bool)
EMPTY.flags.writeable = False


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(
        obj, separators=(",", ":"), sort_keys=True, allow_nan=False
    ).encode()


def metadata(raw, expected):
    require(
        set(raw) == set(SUFFIX)
        and {k: sha(v) for k, v in raw.items()} == expected["metadata_sha256"],
        "Changed annotation metadata",
    )
    attrs = json.loads(raw[".zattrs"])
    z = json.loads(raw["0/.zarray"])
    require(
        attrs["case"] == CASE
        and attrs["online_validation"] is True
        and attrs["annotation_center_channel"] == PLANE
        and attrs["source_surface_volume_level"] == 2
        and attrs["source_z_slice"] == [13, 97]
        and attrs["output_resolution_um_zyx"] == [9.596] * 3
        and z["shape"] == [DEPTH, HEIGHT, WIDTH]
        and z["chunks"] == [DEPTH, SIDE, SIDE]
        and z["order"] == "C"
        and z["dtype"] == "|u1"
        and z["fill_value"] == 0
        and z["zarr_format"] == 2
        and z["compressor"]["id"] == "blosc"
        and z["filters"] is None,
        "Wrong w016 canvas or label convention",
    )


def validate_index(index, pin):
    # Check the entire logical 55 x 57 chunk lattice, including all-zero blocks.
    names = {
        f"0.{r}.{c}"
        for r in range((HEIGHT + SIDE - 1) // SIDE)
        for c in range((WIDTH + SIDE - 1) // SIDE)
    }
    require(
        set(index) == names
        and len(index) == pin["chunk_count"]
        and sha(canonical(index)) == pin["index_sha256"],
        "Missing, extra or modified annotation chunk",
    )
    sizes = {}
    for length, xid in index.values():
        require(
            re.fullmatch("[a-f0-9]{64}", xid)
            and 0 < length < 1_000_000
            and sizes.setdefault(xid, length) == length,
            "Invalid object reference",
        )
    require(
        len(sizes) == pin["unique_content_count"], "Number of unique blocks changed"
    )
    return sizes


def decode(raw):
    # Uint8 Zarr v2, one complete 21 x 128 x 128 chunk. Only the centre has annotations.
    require(
        len(raw) >= 16
        and int.from_bytes(raw[4:8], "little") == DEPTH * SIDE * SIDE
        and int.from_bytes(raw[12:16], "little") == len(raw),
        "Invalid Blosc lengths",
    )
    block = np.frombuffer(blosc.decompress(raw), np.uint8).reshape(DEPTH, SIDE, SIDE)
    require(
        not block[:PLANE].any()
        and not block[PLANE + 1 :].any()
        and block[PLANE].max() <= 1,
        "Expected binary labels confined to channel 10",
    )
    return block[PLANE].astype(bool) if block[PLANE].any() else None


def read_layer(cache, name, pin, decoded):
    root = Path(cache)
    metadata(
        {k: (root / (name + suffix)).read_bytes() for k, suffix in SUFFIX.items()}, pin
    )
    index = json.loads((root / (name + ".all.json")).read_bytes())
    sizes = validate_index(index, pin)
    objects = {xid: (root / "w016-label-files" / xid).read_bytes() for xid in sizes}
    require(
        all(len(raw) == sizes[xid] for xid, raw in objects.items())
        and sha(canonical({xid: sha(raw) for xid, raw in objects.items()}))
        == pin["object_hashes_sha256"],
        "Compressed annotation bytes differ from the pinned source",
    )
    tiles = {}
    for key, (_, xid) in index.items():
        if xid not in decoded:
            decoded[xid] = decode(objects[xid])
        block = decoded[xid]
        if block is None:
            continue
        _, r, c = map(int, key.split("."))
        require(
            not block[HEIGHT - r * SIDE :, :].any()
            and not block[:, WIDTH - c * SIDE :].any(),
            "Unexpected nonzero annotation beyond canvas",
        )
        tiles[r, c] = block
    return tiles


def conservative(valid, train, key):
    """Keep validation pixels at least 128 pixels from all training supervision in L∞."""
    r, c = key
    # 127 pixels along each axis fit entirely within one tile of neighbours.
    nearby = np.block(
        [
            [train.get((i, j), EMPTY) for j in (c - 1, c, c + 1)]
            for i in (r - 1, r, r + 1)
        ]
    )
    blocked = maximum_filter(nearby, size=2 * RADIUS + 1, mode="constant", cval=0)
    return valid & ~blocked[SIDE : 2 * SIDE, SIDE : 2 * SIDE]


def origins(valid):
    keys = sorted(k for k, v in valid.items() if v.any())
    return np.asarray(keys, np.int32).reshape(-1, 2) * SIDE


def plan(cache, source=SOURCE):
    """Derive the complete row-major tile roster using only the validation mask."""
    pins = json.loads(Path(source).read_bytes())
    valid = read_layer(cache, LAYERS[0], pins["arrays"][LAYERS[0]], {})
    coords = origins(valid)
    require(
        sha(canonical(coords.tolist()) + b"\n") == pins["origin_rc_file_sha256"],
        "Unexpected validation roster",
    )
    return coords


def build(cache, source=SOURCE):
    """Return arrays and an aggregate receipt. No implicit reads outside cache and pins."""
    pins = json.loads(Path(source).read_bytes())
    require(
        pins["schema"] == 1
        and pins["case"] == CASE
        and set(pins["arrays"]) == set(LAYERS),
        "Wrong pins",
    )
    decoded = {}
    valid, train, ink = (
        read_layer(cache, name, pins["arrays"][name], decoded) for name in LAYERS
    )
    rc = origins(valid)
    require(
        sha(canonical(rc.tolist()) + b"\n") == pins["origin_rc_file_sha256"],
        "Unexpected validation roster",
    )
    n_training = n_training_ink = n_ink = 0
    for k in set(valid) | set(train) | set(ink):
        v, t, i = [a.get(k, EMPTY) for a in (valid, train, ink)]
        require(not np.any(v & t), "Training and validation masks overlap")
        require(not np.any(i & ~(t | v)), "Marked ink outside both sets")
        n_training += int(t.sum())
        n_training_ink += int(np.count_nonzero(i & t))
        n_ink += int(i.sum())
    truth = []
    strict = []
    for k in sorted(valid):
        v = valid[k]
        keep = conservative(v, train, k)
        ink_tile = ink.get(k, EMPTY)
        truth.append(np.where(v, ink_tile.astype(np.int8), -1))
        strict.append(np.where(keep, ink_tile.astype(np.int8), -1))
    arrays = {
        "origin_rc": rc.astype("<i4"),
        "truth": np.stack(truth),
        "strict_truth": np.stack(strict),
    }
    require(
        all(a.dtype == np.int8 for a in (arrays["truth"], arrays["strict_truth"])),
        "Truth array dtype changed",
    )
    tile, row, col = np.where(arrays["truth"] >= 0)
    r, c = rc[tile, 0] + row, rc[tile, 1] + col
    report = {
        "case": CASE,
        "segment": pins["segment"],
        "source_sha256": sha(Path(source).read_bytes()),
        "validation_bounds_rc_inclusive": [
            [int(r.min()), int(c.min())],
            [int(r.max()), int(c.max())],
        ],
        "n_tiles": len(rc),
        "n_logical_chunks": sum(p["chunk_count"] for p in pins["arrays"].values()),
        "n_unique_objects": len(decoded),
        "training_supervision": n_training,
        "training_marked_ink": n_training_ink,
        "validation_training_overlap": 0,
        "total_marked_ink": n_ink,
        "min_chebyshev_distance": RADIUS + 1,
        "array_sha256": {k: sha(np.ascontiguousarray(a)) for k, a in arrays.items()},
    }
    for k, field in (("validation", "truth"), ("conservative", "strict_truth")):
        a = arrays[field]
        pos = (a == 1).sum(axis=(1, 2))
        neg = (a == 0).sum(axis=(1, 2))
        report[k] = {
            "pixels": int(pos.sum() + neg.sum()),
            "marked_ink": int(pos.sum()),
            "background": int(neg.sum()),
            "nonempty_tiles": int(np.count_nonzero(pos + neg)),
            "two_class_tiles": int(np.count_nonzero((pos > 0) & (neg > 0))),
        }
    require(
        (
            report["validation"]["pixels"],
            report["validation"]["marked_ink"],
            report["conservative"]["pixels"],
            report["conservative"]["marked_ink"],
        )
        == (178146, 41253, 56085, 15300),
        "Unexpected validation counts",
    )
    return arrays, report


def online_index(session, prefix):
    url = API + prefix + "0"
    entries = {}
    visited = set()
    while url:
        parts = urlsplit(url)
        require(
            url not in visited
            and len(visited) < 64
            and parts.scheme == "https"
            and parts.netloc == "huggingface.co"
            and parts.path.rstrip("/") == urlsplit(API + prefix + "0").path,
            "Unexpected pagination link",
        )
        visited.add(url)
        response = session.get(url, timeout=(10, 45))
        response.raise_for_status()
        for record in response.json():
            parent, _, name = record["path"].rpartition("/")
            require(
                record["type"] == "file" and parent == prefix + "0",
                "Unexpected bucket entry",
            )
            if name == ".zarray":
                continue
            require(name not in entries, "Duplicate source entry")
            entries[name] = [record["size"], record["xetHash"]]
        url = response.links.get("next", {}).get("url")
    return entries


def fetch(cache, source=SOURCE, *, session=None):
    """Populate a new local cache directly from the publisher. Only fetch label objects."""
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    cache = Path(cache)
    require(not cache.exists() and not cache.is_symlink(), "Use a new cache directory")
    pins = json.loads(Path(source).read_bytes())
    own = session is None
    if own:
        session = requests.Session()
        retry = Retry(
            total=3, backoff_factor=0.4, status_forcelist=(429, 500, 502, 503, 504)
        )
        session.mount("https://", HTTPAdapter(max_retries=retry))

    def get(key):
        response = session.get(FILES + key, timeout=(10, 45))
        response.raise_for_status()
        return response.content

    try:
        cache.mkdir(mode=0o700, parents=True)
        blocks = cache / "w016-label-files"
        blocks.mkdir()
        for name in LAYERS:
            pin = pins["arrays"][name]
            prefix = FOLDER + name + ".zarr/"
            raw = {k: get(prefix + k) for k in SUFFIX}
            metadata(raw, pin)
            for k, data in raw.items():
                (cache / (name + SUFFIX[k])).write_bytes(data)
            index = online_index(session, prefix)
            validate_index(index, pin)
            (cache / (name + ".all.json")).write_bytes(canonical(index))
            for key, (size, xid) in sorted(index.items()):
                path = blocks / xid
                if not path.exists():
                    data = get(prefix + "0/" + key)
                    require(len(data) == size, "Wrong compressed block size")
                    with path.open("xb") as f:
                        f.write(data)
        return build(cache, source)
    finally:
        if own:
            session.close()


def verify(path, arrays):
    with np.load(path, allow_pickle=False) as z:
        require(sorted(z.files) == sorted(arrays), "Unexpected mask archive members")
        for k, ref in arrays.items():
            stored = z[k]
            require(
                stored.dtype == ref.dtype and np.array_equal(stored, ref),
                "Different data in " + k,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Download only annotations into a new cache",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--origins",
        action="store_true",
        help="Offline, validation mask only. Print compact origins.",
    )
    group.add_argument(
        "--write", type=Path, help="Create private local arrays in a new NPZ"
    )
    group.add_argument("--verify", type=Path, help="Check existing local NPZ arrays")
    a = parser.parse_args()
    try:
        if a.origins:
            require(not a.fetch, "The origins-only mode reads a local validation mask")
            print(canonical(plan(a.cache, a.source).tolist()).decode())
            return
        arrays, report = (fetch if a.fetch else build)(a.cache, a.source)
        if a.write:
            with os.fdopen(
                os.open(a.write, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
            ) as f:
                np.savez_compressed(f, **arrays)
            verify(a.write, arrays)
        if a.verify:
            verify(a.verify, arrays)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
