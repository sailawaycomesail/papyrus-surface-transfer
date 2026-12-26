"""Full-canvas response overlays for the four PHerc0500P2 regions."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import nine_maps
from continuous_blend import encode
from eight_data import pin, read, require
from eight_maps import raster, tiff
from nine_maps import DATA_SHA, MODEL, pinned

from p2_eval import audit_scores, targets
from p2_grid import CANVAS, IDS, PITCH, SAMPLE, SEGMENT
from p2_render import ORDER, ROOT

GUIDE = """PHerc0500P2   |   20250825181859--1   |   {name}

Open paired.tif with valid.tif and set the image range to 0–255. Select
the 128 × 128 field at row 2176, column 1280. Toggle base.tif without
moving the viewport. To compare acquisitions, keep the same coordinates
across the fine, mid and coarse folders. Mid and point use the same scan
with different sampling footprints. Every TIFF uses 6190 rows and 3470
columns on the original fine surface at level 2. The first row and column
are zero. The native grid index is (image index + 0.5) / 5 for each axis.

isolated   One prediction per aligned 128-square input.
base       Complete overlapping windows, stride 64 and Hann weights.
turn       Rotate the input 180 degrees in the image plane, run the same
           model, restore the original orientation and blend as in base.
paired     Equal mean of the two blended probabilities before display.
valid      255 for a supported center in a supplied field. Ignore zeros.
contexts   Number of windows touching a valid center, zero elsewhere.
support    Released validation AND supervision. Use with valid.
marks      Published positive annotations within support.

Only the 248 fields that meet evaluation support have predictions. These
are uncalibrated model responses. All four score TIFFs use a common display
scale, probability times 255 truncated to uint8. Ranking metrics use the
original float32 values. Black may mean a low score or no data. Keep the
masks with the images. An unmarked position outside support is unknown.

The three acquisitions are from one fragment. Geometry and marks are in
the original fine UV layout. Alignment errors and false responses can
remain. The maps do not establish a new reading. See DATA.md for the data
credits and CC BY-NC 4.0 terms, and manifest.json for model and image hashes.
The project used OpenAI Codex for research, implementation and tests.
"""


def build(name, plan, maps, valid, count, y, m):
    i = ORDER.index(name)
    source = "mid" if name == "point" else name
    records = plan["fields"]
    origins = [f["origin"] for f in records]
    gate = valid[:, i]
    require(
        y.dtype == m.dtype == gate.dtype == bool
        and y.shape == m.shape == gate.shape
        and count.shape == m.shape,
        "Mask alignment",
    )
    meta = {
        "sample": SAMPLE,
        "segment": SEGMENT,
        "scan": IDS[source],
        "view": name,
        "axes": "YX",
        "shape_rc": list(CANVAS),
        "origin_rc": [0, 0],
        "source_pitch_um": PITCH[source],
        "control_rc": "(global_rc + 0.5) / 5",
        "source": "Vesuvius Challenge and segmentation contributors, https://scrollprize.org/data",
        "license": "CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/",
    }
    report = {
        **meta,
        "model": MODEL,
        "checkpoint_sha256": read(ROOT / "scores.json")["checkpoint"],
        "predictions_sha256": pin(ROOT / "predictions.json"),
        "classes_sha256": pin(ROOT / "classes.json"),
        "origins_rc": origins,
        "sha256": {},
    }
    buf = BytesIO()
    with ZipFile(buf, "w") as z:

        def add(k, b):
            item = ZipInfo(k, (2026, 12, 26, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            item.compress_type = ZIP_DEFLATED
            z.writestr(item, b, compresslevel=6)
            if k != "manifest.json":
                report["sha256"][k] = sha256(b).hexdigest()

        add(
            "DATA.md",
            pinned(Path(nine_maps.__file__).resolve().parent / "DATA.md", DATA_SHA),
        )
        add("README.txt", GUIDE.format(name=name).encode())
        arrays = {
            "valid": gate.astype("u1") * 255,
            "contexts": count * gate,
            "support": m.astype("u1") * 255,
            "marks": (m & y).astype("u1") * 255,
        }
        for key in ("isolated", "base", "turn", "paired"):
            require(not maps[key][:, i][~gate].any(), "Scores outside support")
            arrays[key] = encode(maps[key][:, i])
        for k, x in arrays.items():
            add(k + ".tif", tiff(raster(CANVAS, origins, x), {**meta, "map": k}))
        add(
            "manifest.json",
            (json.dumps(report, sort_keys=True, indent=2) + "\n").encode(),
        )
    return buf.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label-cache", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    plan, maps, valid, count = audit_scores(args.scores)
    y, m, _ = targets(args.label_cache, plan)
    for scan in ORDER:
        b = build(scan, plan, maps, valid, count, y, m)
        file = "maps-" + scan + ".zip"
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            with (args.output / file).open("xb") as f:
                f.write(b)
        else:
            require((ROOT / file).read_bytes() == b, "Different map archive")
        print(file, len(b), sha256(b).hexdigest(), flush=True)
