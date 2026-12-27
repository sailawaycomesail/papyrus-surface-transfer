# SPDX-License-Identifier: MIT
"""Build the offline historical-label demo from a complete, pinned local example."""

import argparse
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from canvas_guard import index, lookup
from nine_labels import strided

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results" / "readerstart"
EXAMPLE = (5632, 2304)
BLANK = (5248, 3200)
PARTIAL = (4736, 3968)
SEGMENT = "20250919125754"
INPUTS = "69b10e19c6385d03516da67c2694c1f0be13765271b414f639ee754f00b1eec6"


def insist(condition, message="Input does not match the reference release"):
    if not condition:
        raise ValueError(message)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def b64(a):
    return base64.b64encode(a.tobytes()).decode("ascii")


def read_local(cache, key, digest):
    path = cache
    for name in key.split("/"):
        insist(name not in ("", ".", "..") and "\\" not in name and ":" not in name)
        path = path / name
        insist(not path.is_symlink(), "Use a mirror without symlinks")
    insist(path.is_file() and path.stat().st_size <= 1785856)
    raw = path.read_bytes()
    insist(sha(raw) == digest)
    return raw


def aggregate(a):
    """Count marked pixels within 2-by-2 cells so the page carries derived maps."""
    insist(a.shape == (128, 128) and np.all((a == 0) | (a == 255)))
    return (a > 0).reshape(64, 2, 64, 2).sum(axis=(1, 3), dtype=np.uint8)


def texture(a):
    """One contrast-scaled view of the mean of planes 46 through 62 inclusive."""
    insist(a.shape == (109, 128, 128))
    mean = a[46:63].astype(np.int64).sum(axis=0)
    return np.clip(((mean - 17 * 50) * 255 + 17 * 65) // (17 * 130), 0, 255).astype(
        np.uint8
    )


def scan(cache):
    insist(not cache.is_symlink())
    raw = (DATA / "crop-inputs.json").read_bytes().replace(b"\r\n", b"\n")
    insist(sha(raw) == INPUTS)
    doc = json.loads(raw)
    item = lookup(index(), SEGMENT)
    label_dir = item["labels"]["key"].rsplit("/", 1)[0]
    arrays = {}
    for store in ["inklabels", "supervision", "validation"]:
        name = "label" if store == "inklabels" else store
        keys = [
            f"{label_dir}/{store}.zarr/2/{suffix}" for suffix in ["zarr.json", "c/0/0"]
        ]
        arrays[name] = strided(
            *(read_local(cache, k, doc["shared"][k]["sha256"]) for k in keys)
        )
    fields = []
    for row in doc["fields"]:
        y, x = row["origin"]
        key = item["target"]["key"] + f"/2/0/{y // 128}/{x // 128}"
        a = np.frombuffer(read_local(cache, key, row["image"]), dtype=np.uint8).reshape(
            109, 128, 128
        )
        data = {}
        for name, canvas in arrays.items():
            crop = canvas[y : y + 128, x : x + 128]
            insist(sha(crop.tobytes()) == row[name])
            data[name] = crop
        l, s, v = (data[k] for k in ("label", "supervision", "validation"))
        insist(not np.any((l > 0) & (s == 0)))
        counts = [int(np.count_nonzero(mask)) for mask in (l, s, v, l & v)]
        packed = aggregate(l) + 5 * aggregate(s) + 25 * aggregate(v)
        fields.append(
            {
                "y": y,
                "x": x,
                "totals": counts,
                "image": b64(texture(a)),
                "coverage": b64(packed),
            }
        )
    insist(len(fields) == len({(r["y"], r["x"]) for r in fields}) == 78)
    insist(
        np.sum([r["totals"] for r in fields], axis=0).tolist()
        == [212212, 1101570, 786840, 177666]
    )
    insist(sum(r["totals"][0] == 0 for r in fields) == 32)
    return fields


def snippet(record):
    """Use the full catalog. Never substitute the visible segment-level asset."""
    seg = record["segment"]
    return f'''from vc_reader import Catalog

catalog = Catalog.load("metadata.json")
sample = catalog.samples.get(id="{record["sample"]}")
segment = sample.segments.get(id="{seg}")
label = segment.labels.ink(label_set="20260918", volume="{record["volume"]}")
image = label.surface_volumes.zarr(include_superseded=True)
bucket = "s3://vesuvius-challenge-open-data/"
expected = bucket + "{record["target"]["key"]}"
expected_label = bucket + "{record["labels"]["key"]}"
info = label.source.provenance["artifact"]["creation_info"]
if info["target"]["render"].rstrip("/") != expected:
    raise ValueError("The published target changed. Stop before opening.")
for asset, key in [(label, expected_label), (image, expected)]:
    urls = (asset.storage.location, *asset.storage.alternatives)
    if key not in {{u.rstrip("/") for u in urls if u}}:
        raise ValueError("Different catalog asset. Check before reading.")
print(expected)'''


def catalog_rows():
    return [
        {
            "segment": r["segment"],
            "sample": r["sample"],
            "volume": r["volume"],
            "target": r["target"]["key"].split("/")[-1],
            "shape": r["target"]["shape_zyx"],
            "offset": r["canvas_offset_yx"],
            "flag": r["segment"] == "20251223230000",
            "code": snippet(r),
        }
        for r in index()
    ]


def gallery(rows):
    t = (ROOT / "pair_gallery.html.in").read_text()
    data = {
        "fields": rows,
        "sets": catalog_rows(),
        "examples": [EXAMPLE, BLANK, PARTIAL],
    }
    js = json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    insist(t.count("%%DATA%%") == 1)
    return t.replace("%%DATA%%", js).encode()


def raster(row, restored):
    a = np.frombuffer(base64.b64decode(row["image"]), dtype=np.uint8)
    gray = np.repeat(a.reshape(128, 128, 1), 3, axis=-1).astype(np.int32)
    if not restored:
        return gray.astype(np.uint8)
    packed = np.frombuffer(base64.b64decode(row["coverage"]), dtype=np.uint8)
    score = np.repeat(np.repeat((packed % 5).reshape(64, 64), 2, axis=0), 2, axis=1)
    weight = score[:, :, None].astype(np.int32)
    return ((gray * (5 - weight) + np.array([20, 226, 176]) * weight + 2) // 5).astype(
        np.uint8
    )


def plate(rows):
    from PIL import Image, ImageDraw, ImageFont

    pixels = Image.new("RGB", (1040, 1480), "#f7f6ef")
    draw = ImageDraw.Draw(pixels)
    ink, green, brown, gray = "#133335", "#006354", "#923b1c", "#435658"

    def write(x, y, value, size, fill=ink, anchor="lt", limit=978):
        font = ImageFont.load_default(size=size)
        box = draw.textbbox((x, y), value, font=font, anchor=anchor)
        insist(
            min(box[:2]) >= 0
            and box[2] <= 1040
            and box[3] <= 1480
            and box[2] - box[0] <= limit,
            value,
        )
        draw.text((x, y), value, font=font, fill=fill, anchor=anchor)

    write(34, 26, "PHerc0009B    /    VILLA    /    LEVEL 2", 22, green)
    write(34, 68, "When missing labels look like background", 48)
    write(34, 140, "The same render and supervision mask on both sides", 30, gray)
    write(34, 209, "Label file missing", 35, brown)
    write(550, 209, "Label file restored", 35, green)
    for i, origin in enumerate([EXAMPLE, BLANK]):
        row = next(r for r in rows if (r["y"], r["x"]) == origin)
        y = 266 + 570 * i
        for x, healthy in [(34, False), (550, True)]:
            pane = Image.fromarray(raster(row, healthy)).resize(
                (456, 456), Image.Resampling.NEAREST
            )
            pixels.paste(pane, (x, y))
            count = row["totals"][0] if healthy else 0
            write(
                x,
                y + 472,
                f"{count:,} marked pixels",
                30,
                green if healthy else brown,
                limit=458,
            )
        write(34, y + 520, f"Row {origin[0]:,}   /   Column {origin[1]:,}", 24, gray)
        write(1005, y + 520, "Both masks cover all 16,384 positions", 24, gray, "rt")
        insist(row["totals"][1:3] == [16384, 16384])
    write(
        34,
        1406,
        "Green shows published labels. The second field has none in this release.",
        25,
    )
    write(
        34,
        1450,
        "Vesuvius Challenge and contributors   /   CC BY-NC 4.0   /   OpenAI Codex",
        20,
        gray,
    )
    out = BytesIO()
    pixels.save(out, format="PNG", compress_level=9)
    return out.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument(
        "--output",
        type=Path,
        help="new folder for both files, otherwise verify the release",
    )
    args = p.parse_args()
    rows = scan(args.cache)
    results = {"open.html": gallery(rows), "preview.png": plate(rows)}
    if args.output:
        args.output.mkdir()
    for name, data in results.items():
        if args.output:
            with (args.output / name).open("xb") as f:
                f.write(data)
        else:
            insist(data == (DATA / name).read_bytes(), name)
        print(name, len(data), sha(data))


if __name__ == "__main__":
    main()
