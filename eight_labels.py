"""PHerc0841 annotation support and the complete field roster. No class values."""

from __future__ import annotations

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import requests
from scipy.ndimage import label

from nine_labels import (
    BASE,
    SUPPORT,
    boolean,
    dimensions,
    parts,
    require,
    strided,
    tiling,
)

ROOT = Path(__file__).resolve().parent / "results" / "eight"
SOURCES = "c18c94c1a585003eb0cb95dcca8e29b7411e2df080c82032ac22b28e0cd3f77c"
SEGMENTS = {
    "20260220213127": ("w00", (4115, 4640), [32.1, 79.4]),
    "20260220214732": ("auto_grown_20260220144552896", (4520, 4600), [0.0, 0.0]),
    "20260221022814": ("auto_grown_20260220174252405", (3665, 4775), [29.5, 49.9]),
}


def prefix(segment):
    require(
        isinstance(segment, str) and segment in SEGMENTS, "Unknown PHerc0841 segment"
    )
    suffix = SEGMENTS[segment][0]
    return (
        f"PHerc0841/segments/{segment}-{suffix}/ink-labels/"
        "2.403um-volume-20260319124803/20260918/"
    )


def pins():
    raw = (ROOT / "label_sources.json").read_bytes()
    require(sha256(raw).hexdigest() == SOURCES, "Changed annotation source list")
    return json.loads(raw)


def read(directory, key, fetch=False):
    """Allow only the fixed support shards and JSON headers."""
    pin = pins().get(key)
    require(pin is not None, "Unknown support object")
    path = Path(directory) / key
    require(not path.is_symlink(), "Unexpected support symlink")
    cached = path.is_file()
    if cached:
        raw = path.read_bytes()
    elif fetch:
        response = requests.get(BASE + key, timeout=30, allow_redirects=False)
        response.raise_for_status()
        require(response.status_code == 200, "Expected complete support object")
        raw = response.content
    else:
        raise FileNotFoundError(key)
    require(sha256(raw).hexdigest() == pin, "Changed support object " + key)
    if not cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(raw)
        os.replace(tmp.name, path)
    return raw


def source(directory, segment, asset, level, fetch=False):
    require(
        asset in SUPPORT and level in (0, 1, 2), "Expected a mask and a pyramid level"
    )
    base = prefix(segment) + f"{asset}.zarr/{level}/"
    hdr = read(directory, base + "zarr.json", fetch)
    shape = SEGMENTS[segment][1]
    require(
        dimensions(hdr)[0] == tuple(n * (4 >> level) for n in shape),
        "Unexpected mask shape",
    )
    return hdr, read(directory, base + "c/0/0", fetch)


def masks(directory, segment, fetch=False):
    """Return Boolean level-2 validation and supervision. Score only their intersection."""
    return tuple(
        boolean(strided(*source(directory, segment, a, 2, fetch))) for a in SUPPORT
    )


def headers(directory, segment, fetch=False):
    """Read only headers for the mark array and verify all three canvases."""
    base = prefix(segment)
    _, shape, offset = SEGMENTS[segment]
    for asset in (*SUPPORT, "inklabels"):
        folder = base + asset + ".zarr/"
        group = json.loads(read(directory, folder + "zarr.json", fetch))
        attrs = group["attributes"]
        rep = attrs["ink_republish"]
        require(
            group["node_type"] == "group"
            and group["zarr_format"] == 3
            and attrs["canvas_size"] == [n * 4 for n in shape]
            and rep["asset"] == asset
            and rep["atlas_sample"] == "PHerc0841"
            and rep["atlas_segment"] == base.split("/")[2]
            and rep["resolution_um"] == 2.403
            and rep["canvas_offset_yx"] == offset,
            "Unexpected annotation canvas",
        )
        multi = attrs["ome"]["multiscales"][0]
        require(
            multi["axes"]
            == [{"name": a, "type": "space", "unit": "micrometer"} for a in "yx"],
            "Unexpected axes",
        )
        for level, pitch in enumerate((2.403, 4.806, 9.612)):
            require(
                multi["datasets"][level]
                == {
                    "path": str(level),
                    "coordinateTransformations": [
                        {"type": "scale", "scale": [pitch, pitch]}
                    ],
                },
                "Unexpected pitch",
            )
            hdr = read(directory, folder + str(level) + "/zarr.json", fetch)
            require(
                dimensions(hdr)[0] == tuple(n * (4 >> level) for n in shape),
                "Unexpected pyramid shape",
            )


def census(objects, refs, factor):
    """Compare each phase with level 2. Keep the smaller supervision mask in memory."""
    require(factor in (1, 2, 4), "Invalid stride")
    result = {}
    blocks = {}
    both = 0
    for name, obj, ref in reversed(list(zip(SUPPORT, objects, refs, strict=True))):
        require(
            dimensions(obj[0])[0] == tuple(n * factor for n in ref.shape),
            "Mismatched reference",
        )
        # First assume all fine samples are fill values. Correct this baseline
        # exactly once for every physically present block, including clipped edges.
        errors = np.full((factor, factor), np.count_nonzero(ref), np.int64)
        count = 0
        for key, a in parts(*obj):
            b = boolean(a)
            count += int(np.count_nonzero(b))
            if name == "supervision":
                blocks[key] = b
            elif key in blocks:
                both += int(np.count_nonzero(b & blocks.pop(key)))
            r, c = (k // factor for k in key)
            coarse = ref[r : r + a.shape[0] // factor, c : c + a.shape[1] // factor]
            errors -= np.count_nonzero(coarse)
            for i, j in np.ndindex(factor, factor):
                errors[i, j] += np.count_nonzero(b[i::factor, j::factor] != coarse)
        result[name] = {
            "pixels": count,
            "mismatches_vs_level2_by_phase_rc": errors.tolist(),
        }
    for name in SUPPORT:
        result[name + "_only"] = result[name]["pixels"] - both
    result["intersection"] = both
    return result


def field_report(v, s):
    """Record complete, aligned fields with at least one evaluated pixel."""
    require(
        v.ndim == 2 and v.shape == s.shape and v.dtype == s.dtype == bool,
        "Expected matching masks",
    )
    both = v & s
    raw = tiling(v, s)
    joint = tiling(both, s)
    sites = []
    for t in joint["validation_sites"]:
        r, c = t["origin_rc"]
        sites.append(
            {
                "origin_rc": [r, c],
                "evaluation": t["validation"],
                "validation": int(np.count_nonzero(v[r : r + 128, c : c + 128])),
                "supervision": t["supervision"],
            }
        )
    ids, n = label(both)
    return {
        "side": 128,
        "complete_tiles": joint["complete_tiles"],
        "counts": {**raw["counts"], "intersection": joint["counts"]["validation"]},
        "evaluation_4connected_sizes": np.bincount(ids.ravel(), minlength=n + 1)[
            1:
        ].tolist(),
        "sites": sites,
    }


def support(directory, segment, fetch=False):
    headers(directory, segment, fetch)
    refs = masks(directory, segment, fetch)
    levels = []
    for level in range(3):
        objects = [source(directory, segment, a, level, fetch) for a in SUPPORT]
        levels.append(
            {
                "level": level,
                "shape_rc": list(dimensions(objects[0][0])[0]),
                "pitch_um": 2.403 * (1 << level),
                **census(objects, refs, 4 >> level),
            }
        )
    return {
        "source_prefix": BASE + prefix(segment),
        "republished_canvas_offset_yx": SEGMENTS[segment][2],
        "levels": levels,
        "level2_tiling": field_report(*refs),
        "level2_masks_sha256": {
            name: sha256(mask.tobytes()).hexdigest()
            for name, mask in zip(SUPPORT, refs, strict=True)
        },
    }


def report(directory, fetch=False):
    return {
        "source_hashes_sha256": SOURCES,
        "classes_read": False,
        "segments": {k: support(directory, k, fetch) for k in SEGMENTS},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument(
        "--fetch", action="store_true", help="Fetch missing mask shards and headers"
    )
    p.add_argument(
        "--output", type=Path, help="New census file instead of verification"
    )
    a = p.parse_args()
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
    for k, row in result["segments"].items():
        print(
            k,
            row["levels"][2]["intersection"],
            "pixels in",
            len(row["level2_tiling"]["sites"]),
            "fields",
        )


if __name__ == "__main__":
    main()
