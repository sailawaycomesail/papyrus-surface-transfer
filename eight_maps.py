"""Build full-canvas TIFF overlays from PHerc0841 detector results, offline."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import tifffile

from continuous_blend import encode
from eight_data import ROOT, check, pin, read, require, scores
from eight_grid import CANVAS, DONOR, FINE, SAMPLE, SEGMENTS
from nine_maps import DATA_SHA, MODEL, pinned

GUIDE = (
    """PHerc0841    |    Segment {seg}    |    Full level-2 UV images

Open overlap-guard.tif and valid-guard.tif together. Toggle fixed-guard.tif
for a comparison on identical centers. Each image covers the original
{h} rows by {w} columns, including large areas with no predictions.
Zoom to row {r}, column {c} for the first field. No resampling or cropping.
Coordinates refer to the historical surface, not the later t2 canvas.

Use the same 0 to 255 grayscale for all model responses. Higher values
indicate a stronger detector response. They cannot establish text.
Values are truncated after float32 multiplication by 255. The float32
study arrays retain the full precision used for ranking.

contexts.tif   0 absent, 1 to 4 contributing windows before geometry
valid-*.tif    255 valid, 0 omit, shared by both contexts for each method
fixed-*        single 128-square window, no overlapping neighbors
overlap-*      available complete windows on a 64-pixel stride, Hann blend

reference      pooled published 2.403 micrometer surface volume
raw            unmasked one-pixel tangent on the 9.366 micrometer donor
native         same tangent with geometric exclusions in the input
wide           four-pixel tangent with geometric exclusions
smooth         Gaussian directions with geometric exclusions
guard          locally adjusted directions with geometric exclusions

Use contexts > 0 as the mask for reference and raw. For the other four
views, apply valid-* even when inspecting high scores. Set the count to
zero where a method is invalid. Use the intersection for comparisons.
These images include unsupervised pixels in the study fields. A zero
alone means neither absence of ink nor absence of data.

For global row r and column c the centered control indices are
((r+0.5)/5, (c+0.5)/5). Map signatures and acquisition IDs are attached
to each TIFF. See manifest.json for every available field address.
Derived from Vesuvius Challenge data, CC BY-NC 4.0. Keep DATA.md.
Model by ScrollPrize, hybrid seed 42 at step 75000.
"""
    + MODEL
    + "\n"
)


def raster(shape, origins, values):
    require(
        len(set(map(tuple, origins))) == len(origins) > 0
        and values.shape == (len(origins), 128, 128)
        and values.dtype == np.uint8,
        "Invalid tiles",
    )
    out = np.zeros(shape, np.uint8)
    for (r, c), a in zip(origins, values, strict=True):
        require(
            0 <= r <= shape[0] - 128
            and 0 <= c <= shape[1] - 128
            and r % 128 == c % 128 == 0,
            "Misaligned field",
        )
        out[r : r + 128, c : c + 128] = a
    return out


def images(shape, origins, valid, maps, count, order):
    yield "contexts", raster(shape, origins, count)
    for j, key in enumerate(order):
        v = valid[:, j]
        if key not in ("raw", "reference"):
            yield "valid-" + key, raster(shape, origins, v.astype("u1") * 255)
        for context in ("fixed", "overlap") if key == "guard" else ("overlap",):
            tile = np.where(v, encode(maps[context][:, j]), 0).astype("u1")
            yield context + "-" + key, raster(shape, origins, tile)


def tiff(a, meta):
    buf = BytesIO()
    tifffile.imwrite(
        buf,
        a,
        photometric="minisblack",
        metadata=None,
        software=False,
        byteorder="<",
        description=json.dumps(meta, sort_keys=True),
    )
    b = buf.getvalue()
    with tifffile.TiffFile(BytesIO(b)) as f:
        page = f.pages[0]
        require(
            len(f.pages) == 1
            and page.dtype == np.uint8
            and json.loads(page.description) == meta
            and np.array_equal(page.asarray(), a),
            "TIFF mismatch",
        )
    return b


def build(seg):
    check("predictions.json")
    check("freeze.json")
    order = read(ROOT / "plan.json")["order"]
    origins, valid, maps, count = scores(ROOT, seg)
    report = read(ROOT / (seg + "-scores.json"))
    shape = CANVAS[seg]
    tally = np.zeros(shape, "u1")
    for item in report["windows"]:
        r, c = item["origin"]
        tally[r : r + 128, c : c + 128] += 1
    require(np.array_equal(tally, raster(shape, origins, count)), "Different coverage")
    meta = {
        "sample": SAMPLE,
        "segment": seg,
        "reference_volume": FINE,
        "donor_volume": DONOR,
        "axes": "YX",
        "origin_rc": [0, 0],
        "shape_rc": list(shape),
        "control_rc": "(global_rc + 0.5) / 5",
        "nominal_pitch_um": 9.612,
        "predictions_sha256": pin(ROOT / "predictions.json"),
        "source": "Vesuvius Challenge and segmentation contributors, https://scrollprize.org/data",
        "license": "CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/",
    }
    guide = GUIDE.format(
        seg=seg, h=shape[0], w=shape[1], r=origins[0][0], c=origins[0][1]
    )
    manifest = {
        **meta,
        "model": MODEL,
        "checkpoint_sha256": report["checkpoint"],
        "origins_rc": origins,
        "valid_pixels": dict(zip(order, valid.sum((0, 2, 3)).tolist(), strict=True)),
        "sha256": {},
    }
    buf = BytesIO()
    with ZipFile(buf, "w") as z:

        def add(key, raw):
            member = ZipInfo(key, (2026, 12, 25, 0, 0, 0))
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            member.compress_type = ZIP_DEFLATED
            z.writestr(member, raw, compresslevel=6)
            if key != "manifest.json":
                manifest["sha256"][key] = sha256(raw).hexdigest()

        add("DATA.md", pinned(ROOT.parents[1] / "DATA.md", DATA_SHA))
        add("README.txt", guide.encode())
        for name, a in images(shape, origins, valid, maps, count, order):
            add(name + ".tif", tiff(a, {**meta, "map": name}))
        add(
            "manifest.json",
            (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode(),
        )
    return buf.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--segment", choices=SEGMENTS)
    args = p.parse_args()
    for s in [args.segment] if args.segment else SEGMENTS:
        archive = build(s)
        name = "maps-" + s + ".zip"
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            with (args.output / name).open("xb") as f:
                f.write(archive)
        else:
            require((ROOT / name).read_bytes() == archive, "Map archive changed")
        print(name, len(archive), sha256(archive).hexdigest(), flush=True)
