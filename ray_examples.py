"""Build five post-hoc engineering examples and check their individual CT samples."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from scipy.ndimage import map_coordinates

import ct
from ink import digest
from pitch_patch import CREDITS, destination
from pitch_plan import read, require
from ray_plan import ROOT
from ray_render import export, open_volume, render, roster
from reader_oracle import cached

SELECTION = (
    "On each scroll use the site with the largest absolute reduction in reversed "
    "quads from native to guard. Break ties by ascending site ID. These five "
    "post-hoc examples illustrate the workflow and cannot estimate its typical benefit."
)


def examples():
    fields = read(ROOT / "fields.json")
    plan = roster()
    for sample in sorted(fields["samples"]):
        choices = [k for k in sorted(fields["sites"]) if k.startswith(sample + "/")]

        def gain(k):
            row = fields["sites"][k]
            return row["native"]["reversed"] - row["guard"]["reversed"]

        code = max(choices, key=gain)
        name, i = code.rsplit("-", 1)
        _, key = name.split("/")
        origin = plan[name]["sites"][int(i) - 1]["origin_rc"]
        yield sample, key, origin, code, fields["sites"][code]["guard"]


def independent(data):
    """Check all valid plane values by assembling a local ZYX box and using SciPy."""
    meta, stack, p, n, _, valid = data
    require(not stack[:, ~valid].any(), "Unexpected CT outside support")
    keys = np.asarray(meta["chunks_zyx"])
    bottom = keys.min(axis=0)
    shape = (keys.max(axis=0) + 1 - bottom) * 64
    require(np.prod(shape) <= 128 * 64**3, "Unexpected example extent")
    box = np.zeros(shape, dtype=np.uint8)
    present = np.zeros(shape // 64, dtype=bool)
    with patch.object(ct, "fetch", cached):
        vol = open_volume(meta)
        for key in keys:
            block = vol.chunk(tuple(map(int, key)))
            k = ",".join(map(str, key))
            require(digest(block) == meta["chunk_sha256_zyx"][k], "Chunk changed")
            pos = key - bottom
            present[tuple(pos)] = True
            box[tuple(slice(a, a + 64) for a in pos * 64)] = block
    center = p[valid, ::-1]
    direction = n[valid, ::-1]
    d = np.array(meta["depth_voxels"])[:, None, None]
    local = center[None] + d * direction[None] - 64 * bottom
    lo = np.floor(local).astype(int)
    require((lo >= 0).all() and (lo + 1 < shape).all(), "Outside assembled box")
    for corner in product((0, 1), repeat=3):
        indices = ((lo + corner) // 64).reshape(-1, 3).T
        require(present[tuple(indices)].all(), "Missing interpolation support")
    values = map_coordinates(
        box, local.transpose(2, 0, 1), order=1, prefilter=False, output=np.float32
    )
    rounded = np.rint(values).astype(np.uint8)
    require(np.array_equal(rounded, stack[:, valid]), "Independent CT check failed")
    return int(values.size)


def bundle(folder, fetch=False, workers=2):
    destination(folder)
    folder.mkdir()
    records = {}
    members = {"DATA.md": CREDITS.read_bytes()}
    for sample, key, origin, code, expected in examples():
        data = render(sample, key, origin, workers=workers, fetch=fetch)
        meta = data[0]
        require(
            all(expected[k] == v for k, v in meta["geometry"].items()),
            "Different study geometry",
        )
        measurements = independent(data)
        export(folder / sample, data)
        for f in sorted((folder / sample).rglob("*")):
            if f.is_file():
                members[f.relative_to(folder).as_posix()] = f.read_bytes()
        records[sample] = {
            "site": code,
            "origin_rc": origin,
            "volume": meta["volume"],
            "valid": meta["valid_pixels"],
            "verified_uint8": measurements,
            "chunks": len(meta["chunks_zyx"]),
            "stack_sha256": meta["stack_sha256"],
        }
        print(sample, code, measurements, flush=True)
    report = {
        "selection": SELECTION,
        "examples": records,
        "source": "https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.9.0",
        "license": "CC BY-NC 4.0. Credit the Vesuvius Challenge and original contributors in DATA.md.",
        "changes": "Transferred surfaces and guarded CT resampling with OpenAI Codex assistance.",
        "usage": "Load the .tifxyz folder on the indicated December volume. Use stack.tif with valid.tif for the exact rendered samples. Plane 10 is offset from zero by +1.1995 micrometers.",
        "sha256": {k: sha256(v).hexdigest() for k, v in members.items()},
    }
    members["manifest.json"] = (
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        for name, data in sorted(members.items()):
            zi = ZipInfo(name)
            zi.create_system = 3
            zi.external_attr = 0o100644 << 16
            z.writestr(zi, data, compress_type=ZIP_DEFLATED, compresslevel=6)
    return buf.getvalue()


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("folder", type=Path, help="New output directory for five exports")
    a.add_argument("--fetch", action="store_true", help="Allow missing public CT reads")
    a.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    mode = a.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--out", type=Path, help="New ZIP file")
    args = a.parse_args()
    if args.out:
        destination(args.out)
    raw = bundle(args.folder, args.fetch, args.workers)
    if args.verify:
        require(
            (ROOT / "examples.zip").read_bytes() == raw, "Different example archive"
        )
    else:
        with args.out.open("xb") as f:
            f.write(raw)
    print("Verified five examples", len(raw), sha256(raw).hexdigest())
