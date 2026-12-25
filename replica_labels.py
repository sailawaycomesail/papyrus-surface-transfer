"""Reconstruct PHerc0814 case 46527. Only explicit --classes reads ink values.

The default reproduces the class-free support receipt. The --origins path reads
only the validation mask. Network access requires --fetch. No image layers or CT.
"""

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

from cross_labels import (
    DEPTH,
    EMPTY,
    FILES,
    LAYERS,
    PLANE,
    SIDE,
    SUFFIX,
    canonical,
    conservative,
    decode,
    online_index,
    origins,
    require,
    sha,
    verify,
)

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "46527_sources.json"
INK = HERE / "46527_ink.json"
CASE = "pherc0814-46527"
PREFIX = f"ink_9um/labels/aligned-scrollprizeorg-21slices/{CASE}/{CASE}_"
HEIGHT, WIDTH = 2130, 3455
SHAPE = [DEPTH, HEIGHT, WIDTH]
BLOCKS = "46527-label-files"


def read(path):
    return json.loads(path.read_bytes())


def metadata(raw, pin):
    require(
        {k: sha(v) for k, v in raw.items()} == pin["metadata_sha256"],
        "Changed annotation metadata",
    )
    a, z = json.loads(raw[".zattrs"]), json.loads(raw["0/.zarray"])
    require(
        a["case"] == CASE
        and a["online_validation"] is True
        and a["annotation_center_channel"] == PLANE
        and a["source_shape_zyx"] == [109, HEIGHT, WIDTH]
        and a["source_surface_volume_level"] == 2
        and a["source_z_slice"] == [13, 97]
        and a["output_resolution_um_zyx"] == [9.596] * 3
        and z["shape"] == SHAPE
        and z["chunks"] == [DEPTH, SIDE, SIDE]
        and z["dtype"] == "|u1"
        and z["order"] == "C"
        and z["fill_value"] == 0
        and z["zarr_format"] == 2
        and z["compressor"]["id"] == "blosc"
        and z["filters"] is None,
        "Wrong 46527 canvas or label convention",
    )


def validate_index(index, pin):
    keys = {f"0.{i}.{j}" for i in range(17) for j in range(27)}
    require(
        set(index) == keys
        and len(index) == pin["chunk_count"]
        and sha(canonical(index)) == pin["index_sha256"],
        "Changed annotation index",
    )
    objects = {}
    for key, (size, xid) in index.items():
        require(
            re.fullmatch("[0-9a-f]{64}", xid)
            and 0 < size < 1_000_000
            and objects.setdefault(xid, (size, key))[0] == size,
            "Invalid object reference",
        )
    require(len(objects) == pin["unique_content_count"], "Wrong object count")
    return objects


def layer(cache, name, pin, session=None):
    """Pin the full geometry, byte sizes and compressed content before decoding."""
    cache = Path(cache)
    prefix = PREFIX + name + ".zarr/"

    def item(filename, key):
        path = cache / filename
        require(not path.is_symlink(), "Unexpected cache symlink")
        if session is not None and not path.exists():
            if key is None:
                data = canonical(online_index(session, prefix))
            else:
                response = session.get(FILES + prefix + key, timeout=(10, 45))
                response.raise_for_status()
                data = response.content
            with path.open("xb") as f:
                f.write(data)
        return path.read_bytes()

    metadata({k: item(name + suffix, k) for k, suffix in SUFFIX.items()}, pin)
    index = json.loads(item(name + ".all.json", None))
    objects = validate_index(index, pin)
    raw = {x: item(Path(BLOCKS) / x, "0/" + key) for x, (_, key) in objects.items()}
    require(
        all(len(raw[x]) == n for x, (n, _) in objects.items())
        and sha(canonical({x: sha(v) for x, v in raw.items()}))
        == pin["object_hashes_sha256"],
        "Changed compressed annotation bytes",
    )
    data = {x: decode(v) for x, v in raw.items()}
    result = {}
    for k, (_, x) in index.items():
        if data[x] is not None:
            _, r, c = map(int, k.split("."))
            a = data[x]
            require(
                not a[HEIGHT - r * SIDE :, :].any()
                and not a[:, WIDTH - c * SIDE :].any(),
                "Label beyond canvas edge",
            )
            result[r, c] = a
    return result


def _validation(cache, session):
    pins = read(SOURCE)
    require(
        pins["case"] == CASE
        and pins["shape_zyx"] == SHAPE
        and set(pins["arrays"]) == set(LAYERS[:2]),
        "Wrong support manifest",
    )
    v = layer(cache, LAYERS[0], pins["arrays"][LAYERS[0]], session)
    rc = origins(v).astype("<i4")
    require(
        sha(canonical(rc.tolist()) + b"\n") == pins["origin_rc_file_sha256"],
        "Changed validation roster",
    )
    return pins, v, rc


def plan(cache, *, session=None):
    return _validation(cache, session)[2]


def hashes(arrays):
    return {k: sha(np.ascontiguousarray(a)) for k, a in arrays.items()}


def _support(cache, session):
    pins, v, rc = _validation(cache, session)
    t = layer(cache, LAYERS[1], pins["arrays"][LAYERS[1]], session)
    require(
        not any((a & t.get(k, EMPTY)).any() for k, a in v.items()), "Overlapping masks"
    )
    valid = np.stack([v[k] for k in sorted(v)])
    strict = np.stack([conservative(v[k], t, k) for k in sorted(v)])
    arrays = {"origin_rc": rc, "validation": valid, "strict": strict}
    k, r, c = np.where(valid)
    yx = rc[k] + np.column_stack([r, c])
    report = {
        "case": CASE,
        "shape_rc": [HEIGHT, WIDTH],
        "validation_bounds_rc_inclusive": [yx.min(0).tolist(), yx.max(0).tolist()],
        "origins_sha256": pins["origin_rc_file_sha256"],
        "training_pixels": sum(int(a.sum()) for a in t.values()),
        "overlap": 0,
        "partial_canvas_tiles": [
            p.tolist() for p in rc if np.any(p + SIDE > [HEIGHT, WIDTH])
        ],
        "minimum_chebyshev_distance": SIDE,
        "tile_count": len(rc),
        "validation_pixels": int(valid.sum()),
        "strict_pixels": int(strict.sum()),
        "strict_nonempty_tiles": int(strict.any(axis=(1, 2)).sum()),
        "arrays": hashes(arrays),
        "validation_pixels_per_tile": valid.sum((1, 2)).tolist(),
        "strict_pixels_per_tile": strict.sum((1, 2)).tolist(),
    }
    require(
        sha(json.dumps(report, indent=2).encode() + b"\n")
        == pins["support_receipt_sha256"],
        "Changed mask geometry",
    )
    return arrays, report, t


def support(cache, *, session=None):
    """Return origin_rc and two boolean masks without opening ink or its index."""
    return _support(cache, session)[:2]


def build(cache, *, session=None):
    """Explicit class stage. Recheck class-free support before opening the ink index."""
    arrays, coverage, t = _support(cache, session)
    pins = read(INK)
    require(
        pins["case"] == CASE
        and pins["support_source_sha256"] == sha(SOURCE.read_bytes()),
        "Mismatched ink manifest",
    )
    ink = layer(cache, LAYERS[2], pins["inklabels"], session)
    rc = arrays["origin_rc"]
    keys = [tuple(p // SIDE) for p in rc]
    v = dict(zip(keys, arrays["validation"], strict=True))
    require(
        not any(
            (a & ~(t.get(k, EMPTY) | v.get(k, EMPTY))).any() for k, a in ink.items()
        ),
        "Ink outside supervision",
    )
    flags = np.stack([ink.get(k, EMPTY) for k in keys]).astype(np.int8)
    result = {"origin_rc": rc}
    report = {
        "case": CASE,
        "n_tiles": len(rc),
        "training_supervision": coverage["training_pixels"],
        "training_marked_ink": sum(
            int((a & t.get(k, EMPTY)).sum()) for k, a in ink.items()
        ),
    }
    for name, field, kind in [
        ("validation", "truth", "validation"),
        ("strict", "strict_truth", "conservative"),
    ]:
        a = np.where(arrays[name], flags, -1).astype(np.int8)
        result[field] = a
        pos = (a == 1).sum((1, 2))
        neg = (a == 0).sum((1, 2))
        report[kind] = {
            "pixels": int(pos.sum() + neg.sum()),
            "marked_ink": int(pos.sum()),
            "background": int(neg.sum()),
            "nonempty_tiles": int(np.count_nonzero(pos + neg)),
            "two_class_tiles": int(((pos > 0) & (neg > 0)).sum()),
        }
    report["array_sha256"] = hashes(result)
    return result, report


def fetch(cache, action=support):
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    cache = Path(cache)
    require(
        not cache.is_symlink() and not (cache / BLOCKS).is_symlink(),
        "Choose a local cache",
    )
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    (cache / BLOCKS).mkdir(mode=0o700, exist_ok=True)
    with requests.Session() as session:
        session.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=3,
                    backoff_factor=0.5,
                    status_forcelist=(429, 500, 502, 503, 504),
                )
            ),
        )
        return action(cache, session=session)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Read missing objects directly from the publisher",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--origins", action="store_true", help="Read the validation mask only"
    )
    mode.add_argument(
        "--classes",
        action="store_true",
        help="Explicitly load the ink class annotation",
    )
    out = p.add_mutually_exclusive_group()
    out.add_argument("--write", type=Path, help="Write a new private local NPZ")
    out.add_argument("--verify", type=Path, help="Check an existing private NPZ")
    a = p.parse_args()
    try:
        require(
            not a.origins or not (a.write or a.verify), "Origins are printed directly"
        )
        action = plan if a.origins else build if a.classes else support
        result = fetch(a.cache, action) if a.fetch else action(a.cache)
        if a.origins:
            print(canonical(result.tolist()).decode())
            return
        arrays, report = result
        if a.write:
            with os.fdopen(
                os.open(a.write, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
            ) as f:
                np.savez_compressed(f, **arrays)
        if a.write or a.verify:
            verify(a.write or a.verify, arrays)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
