"""Enumerate the released PHerc1667 w029 validation support without class values."""

from __future__ import annotations

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import requests
from nine_labels import BASE, SUPPORT, boolean, dimensions, require, strided
from scipy.ndimage import find_objects, label

ROOT = Path(__file__).resolve().parent / "results" / "w029"
SAMPLE = "PHerc1667"
SEGMENT = "20251212185248-w029_20251212185248662_flatboi"
VOLUME = "20251217075048"
PREFIX = f"{SAMPLE}/segments/{SEGMENT}/ink-labels/2.399um-volume-{VOLUME}/20260918/"
SHAPE = (9500, 7830)
PITCH_UM = 9.596
OFFSET_YX = [-20.36729567083339, -19.89890869563165]
SIDE = 128
# Only two support payloads. The three group headers may contain source file
# paths, so verify them in memory and cache their hash receipts instead.
PINS = {
    "inklabels.zarr/2/zarr.json": "6fc0a807203c672f1de759890aa4cc4f2f2a572d50cd640d7275b3bbef1f0471",
    "inklabels.zarr/zarr.json": "112d882c71559c87f5312ede9acb2cea711d416f6cbab124777f4010406244cf",
    "supervision.zarr/2/c/0/0": "4eff4f0dab32e76236de4efb65c27064a6c76bf68985eb21dec233a7e3087961",
    "supervision.zarr/2/zarr.json": "6fc0a807203c672f1de759890aa4cc4f2f2a572d50cd640d7275b3bbef1f0471",
    "supervision.zarr/zarr.json": "419cfee017e8536b37b1d930062143c245766f0f011cb60b2efbf5e6256a78b3",
    "validation.zarr/2/c/0/0": "50d46f52374f22374d7a5ae932b3063338a34d0cee76097ca63092f6a2eb8e9b",
    "validation.zarr/2/zarr.json": "6fc0a807203c672f1de759890aa4cc4f2f2a572d50cd640d7275b3bbef1f0471",
    "validation.zarr/zarr.json": "197c311f59660de3db5d81c6561109ff24e769b1bb4ad6a6fce3f620000c7255",
}


def _group(raw, asset):
    group = json.loads(raw)
    attrs = group["attributes"]
    rep = attrs["ink_republish"]
    axes = attrs["ome"]["multiscales"][0]
    require(
        group["zarr_format"] == 3
        and group["node_type"] == "group"
        and attrs["canvas_size"] == [n * 4 for n in SHAPE]
        and rep["asset"] == asset
        and rep["atlas_sample"] == SAMPLE
        and rep["atlas_segment"] == SEGMENT
        and rep["resolution_um"] == 2.399
        and rep["canvas_offset_yx"] == OFFSET_YX
        and [a["name"] for a in axes["axes"]] == ["y", "x"]
        and axes["datasets"][2]
        == {
            "path": "2",
            "coordinateTransformations": [{"type": "scale", "scale": [PITCH_UM] * 2}],
        },
        "Unexpected support canvas or placement",
    )


def _read(cache, name, fetch):
    """Get only exact allowlisted objects from the release's S3 prefix."""
    require(name in PINS, "Unknown support object")
    expected = PINS[name]
    group = name.endswith(".zarr/zarr.json")
    path = Path(cache) / PREFIX / name
    if group:
        path = path.with_name("zarr.json.checked")
    require(not path.is_symlink(), "Unexpected cache symlink")
    if path.is_file():
        data = path.read_bytes()
        require(
            (data == expected.encode())
            if group
            else (sha256(data).hexdigest() == expected),
            "Changed support cache object " + name,
        )
        return data
    if not fetch:
        raise FileNotFoundError(name)
    response = requests.get(BASE + PREFIX + name, timeout=30, allow_redirects=False)
    response.raise_for_status()
    data = response.content
    require(
        response.status_code == 200 and sha256(data).hexdigest() == expected,
        "Changed public support object " + name,
    )
    if group:
        _group(data, name.split(".")[0])
        data = expected.encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, path)
    return data


def masks(cache, fetch=False):
    """Return validation, supervision as Boolean level-2 YX arrays on original UV."""
    result = []
    for asset in (*SUPPORT, "inklabels"):
        prefix = asset + ".zarr/"
        _read(cache, prefix + "zarr.json", fetch)
        header = _read(cache, prefix + "2/zarr.json", fetch)
        require(
            dimensions(header)[0] == SHAPE
            and json.loads(header)["dimension_names"] == ["y", "x"],
            "Unexpected array layout",
        )
        if asset in SUPPORT:
            data = _read(cache, prefix + "2/c/0/0", fetch)
            result.append(boolean(strided(header, data)))
    return tuple(result)


def digest(mask):
    return sha256(np.ascontiguousarray(mask)).hexdigest()


def census(v, s):
    """Every full origin-aligned field with joint support, or fail on edge loss."""
    require(
        v.ndim == 2 and v.shape == s.shape and v.dtype == s.dtype == bool,
        "Expected matching Boolean masks",
    )
    keep = v & s
    n = int(keep.sum())
    require(n > 0, "Validation and supervision have no joint support")
    ny, nx = (k // SIDE for k in keep.shape)
    h, w = ny * SIDE, nx * SIDE
    interior = keep[:h, :w]
    require(int(interior.sum()) == n, "Joint support reaches an incomplete field")
    totals = interior.reshape(ny, SIDE, nx, SIDE).sum(axis=(1, 3))
    fields = []
    for i, j in np.argwhere(totals > 0).tolist():
        r, c = i * SIDE, j * SIDE
        sl = np.s_[r : r + SIDE, c : c + SIDE]
        fields.append(
            {
                "origin": [r, c],
                "n": int(totals[i, j]),
                "mask": digest(keep[sl]),
                "validation": int(v[sl].sum()),
                "supervision": int(s[sl].sum()),
            }
        )
    require(sum(f["n"] for f in fields) == n, "Coverage error")
    # Use a bounding rectangle to avoid a full-size integer label canvas.
    a, b = (np.flatnonzero(keep.any(axis=k)) for k in (1, 0))
    r0, c0, r1, c1 = map(int, (a[0], b[0], a[-1] + 1, b[-1] + 1))
    ids, k = label(keep[r0:r1, c0:c1])
    sizes = np.bincount(ids.ravel(), minlength=k + 1)
    regions = []
    for idx, (r, c) in enumerate(find_objects(ids, k), 1):
        regions.append(
            {
                "id": idx,
                "n": int(sizes[idx]),
                "bounds_rc_half_open": [
                    [r0 + r.start, c0 + c.start],
                    [r0 + r.stop, c0 + c.stop],
                ],
            }
        )
    return {
        "shape_rc": list(v.shape),
        "side": SIDE,
        "complete_fields": ny * nx,
        "incomplete_tail_rc": [v.shape[0] - h, v.shape[1] - w],
        "validation": int(v.sum()),
        "supervision": int(s.sum()),
        "intersection": n,
        "omitted": 0,
        "masks_sha256": {
            "validation": digest(v),
            "supervision": digest(s),
            "intersection": digest(keep),
        },
        "fields": fields,
        "regions_4connected": regions,
    }


def report(cache, fetch=False):
    return dict(
        sample=SAMPLE,
        segment=SEGMENT,
        volume=VOLUME,
        source_prefix=BASE + PREFIX,
        level=2,
        pitch_um=PITCH_UM,
        republished_canvas_offset_yx=OFFSET_YX,
        sha256=PINS,
        classes_read=False,
        **census(*masks(cache, fetch)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch missing pinned headers and support masks only",
    )
    p.add_argument(
        "--record",
        type=Path,
        help="Write a new receipt instead of checking the released receipt",
    )
    a = p.parse_args()
    result = report(a.cache, a.fetch)
    payload = (
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    if a.record:
        a.record.parent.mkdir(exist_ok=True, parents=True)
        with a.record.open("xb") as f:
            f.write(payload)
    else:
        require(
            (ROOT / "support.json").read_bytes() == payload, "Different support census"
        )
    print(
        len(result["fields"]),
        "fields,",
        result["intersection"],
        "joint centers,",
        sha256(payload).hexdigest(),
    )


if __name__ == "__main__":
    main()
