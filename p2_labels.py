"""PHerc0500P2 support census. This CLI never requests class payloads."""

from __future__ import annotations

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import requests
from scipy.ndimage import find_objects, label

from eight_labels import census, field_report
from nine_labels import BASE, SUPPORT, boolean, dimensions, require, strided

ROOT = Path(__file__).resolve().parent / "results" / "p2"
PREFIX = (
    "PHerc0500P2/segments/20250825181859--1/ink-labels/"
    "2.215um-volume-20250526151718/20260918/"
)
SOURCES = "19f79a944dcb88b8aa11a2121a52febec2067a4f0ef38f9b56e524325d0994d7"
SHAPE = (6190, 3470)
PITCH = (2.215, 4.43, 8.86)
OFFSET = (32.4, 34.0)
GROUPS = {PREFIX + a + ".zarr/zarr.json": a for a in (*SUPPORT, "inklabels")}
CLASS_KEY = PREFIX + "inklabels.zarr/2/c/0/0"


def pins():
    raw = (ROOT / "label_sources.json").read_bytes()
    require(sha256(raw).hexdigest() == SOURCES, "Changed support source list")
    return json.loads(raw)


def _get(key):
    response = requests.get(BASE + key, timeout=30, allow_redirects=False)
    response.raise_for_status()
    require(response.status_code == 200, "Expected a complete object")
    return response.content


def _save(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(raw)
    os.replace(tmp.name, path)


def _schema(raw, asset):
    """Validate the pinned group in memory. Retain no source paths or credits."""
    group = json.loads(raw)
    attrs = group["attributes"]
    rep = attrs["ink_republish"]
    require(
        group["node_type"] == "group"
        and group["zarr_format"] == 3
        and attrs["canvas_size"] == [4 * n for n in SHAPE]
        and rep["asset"] == asset
        and rep["atlas_sample"] == "PHerc0500P2"
        and rep["atlas_segment"] == "20250825181859--1"
        and rep["resolution_um"] == PITCH[0]
        and rep["canvas_offset_yx"] == list(OFFSET),
        "Unexpected annotation canvas",
    )
    multi = attrs["ome"]["multiscales"][0]
    require(
        multi["axes"]
        == [{"name": a, "type": "space", "unit": "micrometer"} for a in "yx"],
        "Unexpected annotation axes",
    )
    for level, pitch in enumerate(PITCH):
        require(
            multi["datasets"][level]
            == {
                "path": str(level),
                "coordinateTransformations": [
                    {"type": "scale", "scale": [pitch, pitch]}
                ],
            },
            "Unexpected annotation scale",
        )


def read(directory, key, fetch=False):
    """Return pinned binary data or a group verification receipt, never a class shard."""
    pin = pins().get(key)
    require(pin is not None and key != CLASS_KEY, "Unknown support object")
    path = Path(directory) / key
    if key in GROUPS:
        # Cache a verification stamp instead of upstream ancillary path metadata.
        path = path.with_name("zarr.json.checked")
    require(not path.is_symlink(), "Unexpected cache symlink")
    if path.is_file():
        raw = path.read_bytes()
        actual = raw if key in GROUPS else sha256(raw).hexdigest().encode()
        require(actual == pin.encode(), "Changed support object " + key)
        return raw
    if not fetch:
        raise FileNotFoundError(key)
    raw = _get(key)
    require(sha256(raw).hexdigest() == pin, "Unexpected public object " + key)
    if key in GROUPS:
        _schema(raw, GROUPS[key])
        raw = pin.encode()
    _save(path, raw)
    return raw


def _header(directory, asset, level, fetch):
    key = PREFIX + f"{asset}.zarr/{level}/zarr.json"
    raw = read(directory, key, fetch)
    require(
        dimensions(raw)[0] == tuple(n * (4 >> level) for n in SHAPE)
        and json.loads(raw)["dimension_names"] == ["y", "x"],
        "Wrong mask geometry",
    )
    return raw


def source(directory, asset, level, fetch=False):
    require(
        asset in SUPPORT and type(level) is int and level in range(3),
        "Expected a support mask and level 0, 1 or 2",
    )
    return (
        _header(directory, asset, level, fetch),
        read(directory, PREFIX + f"{asset}.zarr/{level}/c/0/0", fetch),
    )


def masks(directory, fetch=False):
    """Boolean level-2 (validation, supervision), YX. Score only their intersection."""
    return tuple(boolean(strided(*source(directory, a, 2, fetch))) for a in SUPPORT)


def classes(directory, *, allow_classes=False, fetch=False, expected_sha256=None):
    """Explicit post-freeze API. Return native uint8 level-2 marks and their receipt."""
    require(allow_classes is True, "Class access requires allow_classes=True")
    if expected_sha256 is not None:
        require(
            isinstance(expected_sha256, str)
            and len(expected_sha256) == 64
            and all(c in "0123456789abcdef" for c in expected_sha256),
            "Expected a lowercase SHA-256 digest",
        )
    hdr = _header(directory, "inklabels", 2, fetch)
    path = Path(directory) / CLASS_KEY
    require(not path.is_symlink(), "Unexpected class symlink")
    cached = path.is_file()
    if not cached and not fetch:
        raise FileNotFoundError(CLASS_KEY)
    raw = path.read_bytes() if cached else _get(CLASS_KEY)
    data, stamp = _decode_marks(hdr, raw, expected_sha256)
    if not cached:
        _save(path, raw)
    return data, stamp


def _decode_marks(hdr, raw, expected_sha256):
    """Decode supplied bytes only. Preserve every supported uint8 value."""
    digest = sha256(raw).hexdigest()
    if expected_sha256 is not None:
        require(digest == expected_sha256, "Class shard hash mismatch")
    data = strided(hdr, raw)
    return data, {
        "key": CLASS_KEY,
        "bytes": len(raw),
        "sha256": digest,
        "array_sha256": sha256(data.tobytes()).hexdigest(),
    }


def roster(v, s):
    """Augment the exhaustive roster with sparsity, axis-aligned edges and regions."""
    out = field_report(v, s)
    values = [row["evaluation"] for row in out["sites"]]
    side = out["side"]
    out["incomplete_tail_rc"] = [n % side for n in v.shape]
    out["occupancy"] = {
        "min": min(values, default=0),
        "median": float(np.median(values)) if values else None,
        "max": max(values, default=0),
        "below_ten_percent": sum(10 * n < side**2 for n in values),
        "at_least_half": sum(2 * n >= side**2 for n in values),
        "centers": sum(values),
    }
    ids, count = label(v & s)
    out["regions"] = regions = []
    for i, box in enumerate(find_objects(ids, count), 1):
        regions.append(
            {
                "id": i,
                "bounds_rc_half_open": [[b.start for b in box], [b.stop for b in box]],
                "centers": out["evaluation_4connected_sizes"][i - 1],
                "tiles": 0,
            }
        )
    for row in out["sites"]:
        r, c = row["origin_rc"]
        found = np.unique(ids[r : r + side, c : c + side])
        row["regions"] = [int(i) for i in found if i]
        for i in row["regions"]:
            regions[i - 1]["tiles"] += 1
    return out


def report(directory, fetch=False):
    """Only support masks and headers. Compare all pyramid phases, including holes."""
    for key, asset in GROUPS.items():
        read(directory, key, fetch)
        for level in range(3):
            _header(directory, asset, level, fetch)
    refs = masks(directory, fetch)
    levels = []
    for level, pitch in enumerate(PITCH):
        objects = [source(directory, a, level, fetch) for a in SUPPORT]
        factor = 4 >> level
        levels.append(
            {
                "level": level,
                "shape_rc": [n * factor for n in SHAPE],
                "pitch_um": pitch,
                "stride_to_level2": factor,
                **census(objects, refs, factor),
            }
        )
    return {
        "source_prefix": BASE + PREFIX,
        "source_hashes_sha256": SOURCES,
        "classes_read": False,
        "republished_canvas_offset_yx": list(OFFSET),
        "levels": levels,
        "level2_tiling": roster(*refs),
        "level2_masks_sha256": {
            name: sha256(mask.tobytes()).hexdigest()
            for name, mask in zip(SUPPORT, refs, strict=True)
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument(
        "--fetch", action="store_true", help="Fetch missing support and metadata"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--output", type=Path, help="Write a new report instead of verifying"
    )
    mode.add_argument(
        "--verify", action="store_true", help="Compare the released report (default)"
    )
    a = p.parse_args()
    if a.output and a.output.exists():
        p.error("Output already exists")
    result = report(a.cache, a.fetch)
    if a.output:
        with a.output.open("x") as f:
            json.dump(result, f, sort_keys=True, indent=2)
            f.write("\n")
    else:
        require(
            result == json.loads((ROOT / "support.json").read_bytes()),
            "Support census mismatch",
        )
    print(
        result["levels"][2]["intersection"],
        "eligible centers,",
        len(result["level2_tiling"]["sites"]),
        "complete fields",
    )


if __name__ == "__main__":
    main()
