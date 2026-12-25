"""Assemble the offline seven-field CT comparator from the numerical release."""

import argparse
import base64
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from ink import digest
from pitch_plan import read, require
from ray_plan import ROOT

HERE = Path(__file__).resolve().parent


def pack(key, row):
    with np.load(ROOT / (key + ".npz"), allow_pickle=False) as z:
        data = dict(z)
    require({k: digest(a) for k, a in data.items()} == row["arrays"], key)
    valid, stack = data["guard_valid"], data["guard"]
    xyz = np.where(valid, data["xyz"], -1).astype("<f4")
    normal = np.where(valid, data["normal"], 0).astype("<f4")
    side = data["original"].shape[-1]
    require(side in (64, 256) and stack.shape == (21, 256, 256), key)
    arrays = {
        "stack": stack,
        "xyz": xyz,
        "normal": normal,
        "valid": valid.astype("u1"),
        "quad_ok": data["guard_quads"].astype("u1"),
    }
    meta = dict(row["sources"]["guard"])
    meta.update(
        source="https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.9.0",
        license="Vesuvius Challenge, CC BY-NC 4.0. See DATA.md for attribution.",
        changes="Surface interpolation, ray correction and CT resampling with Codex assistance.",
        content={
            "stack.tif": "uint8 ZYX, 21 planes along the stored signed rays",
            "surface.tif": "uint8 YX, plane 10 at zero offset",
            "xyz.tif": "float32 CYX, March volume XYZ, level-zero voxels",
            "normal.tif": "float32 CYX, unit XYZ direction of depth increase",
            "valid.tif": "uint8 YX, 1 if all four incident quads pass including halo",
            "quad_ok.tif": "uint8 YX, 1 if this internal quad passes",
        },
        invalid="Zero stack and direction, XYZ (-1,-1,-1). Valid CT can also be zero.",
        warning="Local geometry only. The grid alone cannot reproduce the ray correction.",
        array_sha256={
            k: digest(v) for k, v in {**arrays, "surface": stack[10]}.items()
        },
    )
    # Store native CT exactly as a sparse list of edits to the guarded stack.
    idx = np.flatnonzero(data["native"].ravel() != stack.ravel()).astype("<u4")
    vals = data["native"].ravel()[idx]
    items = [
        idx,
        vals,
        data["original"],
        *arrays.values(),
        data["native_valid"].astype("u1"),
    ]
    raw = b"".join(a.tobytes() for a in items)
    return {
        "meta": meta,
        "side": side,
        "diff": len(idx),
        "check": row["direct_vs_original"],
        "geometry": row["geometry"],
        "payload": base64.b64encode(raw).decode("ascii"),
    }


def build():
    fields = {k: pack(k, v) for k, v in read(ROOT / "fine.json")["fields"].items()}
    writer, tail = (
        (HERE / "reader_export.js").read_text().split("  function bundle(", 1)
    )
    require(len(fields) == 7 and "function surfaceGrid(" in writer and tail, "Inputs")
    values = {
        "WRITER": writer
        + "  globalThis.RayExport = {zip,tiff,surfaceGrid,utf8};\n})();",
        "APP": (HERE / "ray_app.js").read_text(),
        "MODEL": json.dumps(
            {"fields": fields, "credits": (HERE / "DATA.md").read_text()},
            separators=(",", ":"),
            allow_nan=False,
        ).replace("<", "\\u003c"),
    }
    page = (HERE / "ray.html.in").read_text()
    for k, v in values.items():
        marker = "@@" + k + "@@"
        require(page.count(marker) == 1, marker)
        page = page.replace(marker, v)
    require("@@" not in page, "Unfilled placeholder")
    return page.encode("utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--output", type=Path)
    args = p.parse_args()
    page = build()
    if args.verify:
        require(page == (ROOT / "fine.html").read_bytes(), "Different offline reader")
    else:
        with args.output.open("xb") as f:
            f.write(page)
    print("Verified seven fields", len(page), sha256(page).hexdigest())
