"""Replay the offline crop exporter with Node 18+, Pillow and tifffile."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import tifffile
from PIL import Image, ImageSequence

from cross_surface import DEPTH

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results" / "reader"
NAMES = {"stack", "xyz", "blended", "isolated", "spread", "support", "count"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def decode(raw, expected):
    """Check TIFF series, physical page count and exact sample words in two readers."""
    parts = expected if expected.ndim == 3 else expected[None]
    with tifffile.TiffFile(BytesIO(raw)) as f:
        check(len(f.pages) == len(parts), "Wrong TIFF page count")
        a = f.asarray()
        check(
            a.shape == expected.shape and a.dtype == expected.dtype,
            "Wrong TIFF shape or type",
        )
        check(a.tobytes() == expected.tobytes(), "Different TIFF sample words")
    with Image.open(BytesIO(raw)) as f:
        check(
            f.mode == ("F" if expected.dtype == np.float32 else "L"),
            "Wrong Pillow type",
        )
        for page, wanted in zip(ImageSequence.Iterator(f), parts, strict=True):
            check(
                page.size == wanted.shape[::-1]
                and np.asarray(page).tobytes() == wanted.tobytes(),
                "Pillow readback differs",
            )
    return a


def grid(z, m, xyz, folder, reader, stats):
    good = (np.isfinite(xyz) & (xyz >= 0)).all(0)
    full = good[:-1, :-1] & good[1:, :-1] & good[:-1, 1:] & good[1:, 1:]
    if not full.any():
        check(m["tifxyz"] is None, "Grid without a complete cell")
        return set()
    r, c = m["origin_rc"]
    h, w = good.shape
    uid = f"{m['sample']}-{m['case']}-{m['volume']}-r{r}-c{c}-h{h}-w{w}"
    name = uid + ".tifxyz"
    check(m["tifxyz"] == name, "Incorrect grid identifier")
    target = xyz.copy()
    target[:, ~good] = -1
    bounds = [target[:, good].min(1).tolist(), target[:, good].max(1).tolist()]
    meta = {
        "uuid": uid,
        "format": "tifxyz",
        "type": "seg",
        "scale": [1, 1],
        "bbox": bounds,
    }
    check(json.loads(z.read(name + "/meta.json")) == meta, "Grid metadata mismatch")
    for axis, a in zip("xyz", target, strict=True):
        decode(z.read(f"{name}/{axis}.tif"), a)
    stats.update(grids=1, tiff_pages=3)
    files = ("meta.json", "x.tif", "y.tif", "z.tif")
    if reader is not None:
        from demo import native_grid

        dest = folder / name
        dest.mkdir()
        for file in files:
            (dest / file).write_bytes(z.read(name + "/" + file))
        points, valid, _ = native_grid(reader, dest)
        check(
            np.array_equal(valid, good)
            and np.array_equal(points, np.moveaxis(target, 0, -1)),
            "Villa readback differs",
        )
        stats["villa_grids"] += 1
    return {name + "/" + file for file in files}


def verify(z, row, box, a, extra, folder, reader, stats):
    y, x = row["origin"]
    r, c, h, w = box
    data = {k: v[..., r : r + h, c : c + w] for k, v in a.items()}
    support, score = data["support"], data["blended"]
    checks = {
        "stack": data["stack"],
        "surface": data["stack"][10],
        "xyz": data["xyz"],
        "coverage": data["count"],
        "support": support * 255,
        "score": score,
        "isolated": data["isolated"],
        "spread": data["spread"],
        "ink": (np.nan_to_num(score) * np.float32(255)).astype("u1"),
    }
    check(
        z.testzip() is None
        and all(
            f.compress_type == 0 and f.date_time == (1980, 1, 1, 0, 0, 0)
            for f in z.infolist()
        ),
        "Invalid ZIP or timestamp",
    )
    check(z.read("DATA.md").decode() == extra["credit"], "Different attribution")
    m = json.loads(z.read("map.json"))
    expected = {
        **{k: row[k] for k in ("sample", "case", "volume")},
        "field_id": row["id"],
        "field_origin_rc": row["origin"],
        "field_shape_rc": row["shape"],
        "source": extra["source"],
        "method": extra["method"],
        "ct_offsets_voxels": DEPTH.tolist(),
        "origin_rc": [y + r, x + c],
        "shape_rc": [h, w],
        "box_rchw": box,
        "ct_plane": 10,
        "license": "CC BY-NC 4.0",
        "supported_pixels": int(support.sum()),
        "comparison_pixels": int(
            (support.astype(bool) & np.isfinite(data["isolated"])).sum()
        ),
    }
    check(
        all(m[k] == v for k, v in expected.items()), "Different coordinates or metadata"
    )
    members = {"DATA.md", "map.json"}
    for name, values in checks.items():
        filename = name + ".tif"
        members.add(filename)
        axes = {"stack": "ZYX", "xyz": "CYX"}.get(name, "YX")
        info = {"axes": axes, "dtype": values.dtype.name, "shape": list(values.shape)}
        check(m["arrays"][name] == info, "Different array description")
        got = decode(z.read(filename), values)
        stats["tiff_pages"] += len(got) if got.ndim == 3 else 1
        if name == "stack":
            stack = got
    members |= grid(z, m, data["xyz"], folder, reader, stats)
    check(
        sorted(z.namelist()) == sorted(members), "Duplicate, missing or extra members"
    )
    stats.update(crops=1, missing_only=int(not support.any()))
    return stack


def exercise(row, folder, reader, stats):
    name = row["id"]
    raw = (ROOT / (name + ".npz")).read_bytes()
    check(sha256(raw).hexdigest() == row["sha256"], "Archive changed")
    with np.load(BytesIO(raw), allow_pickle=False) as f:
        check(set(f.files) == NAMES, "Different field keys")
        a = dict(f)
    for key, values in a.items():
        content = values.tobytes()
        check(sha256(content).hexdigest() == row["arrays"][key], "Array changed")
        (folder / (key + ".raw")).write_bytes(content)
    h, w = row["shape"]
    # Split off the 128-grid. Reassemble the four exported stacks without overlap.
    y, x = h // 2 - 3, w // 2 + 7
    tiles = [
        [r, c, n, m] for r, n in ((0, y), (y, h - y)) for c, m in ((0, x), (x, w - x))
    ]
    boxes = tiles + [
        [0, 0, h, w],
        [1, 3, 7, 9],
        [h - 1, w - 1, 1, 1],
        [0, w - 1, h, 1],
        [h - 1, 0, 1, w],
        [17, 21, 2, 2],
    ]
    if name == "46527-edge":
        # Three valid vertices but no quad, a wholly absent patch, and a partial edge.
        boxes += [[64, 19, 2, 2], [100, 100, 28, 28], [64, 64, 64, 64]]
    extra = {
        "credit": (HERE / "DATA.md").read_text(encoding="utf-8"),
        "source": "https://github.com/sailawaycomesail/papyrus-surface-transfer",
        "method": "Single pass without test-time augmentation",
        "offsets": DEPTH.tolist(),
    }
    args = {"row": row, "boxes": boxes, "extra": extra}
    (folder / "input.json").write_text(json.dumps(args), encoding="utf-8")
    subprocess.run(["node", str(HERE / "reader_binary.js"), str(folder)], check=True)
    bits = np.array([0x80000000, 0x3F800000, 0x40000000, 0x7FC12345], "<u4")
    decode((folder / "bits.tif").read_bytes(), bits.view("<f4").reshape(2, 2))
    rebuilt = np.empty_like(a["stack"])
    for i, box in enumerate(boxes):
        with ZipFile(folder / f"{i}.zip") as z:
            stack = verify(z, row, box, a, extra, folder, reader, stats)
        if i < len(tiles):
            r, c, n, m = box
            rebuilt[:, r : r + n, c : c + m] = stack
    check(np.array_equal(rebuilt, a["stack"]), "Off-grid reconstruction differs")
    stats["fields"] += 1


def replay(reader=None):
    rows = json.loads((ROOT / "index.json").read_bytes())
    ids = {f"w016-{group}-{i}" for group in ("fresh", "reserved") for i in (1, 2)}
    ids |= {"46527-reserved-1", "46527-edge"}
    check(sorted(r["id"] for r in rows) == sorted(ids), "Unexpected field list")
    stats = Counter(villa_grids=0)
    for row in rows:
        with TemporaryDirectory() as temp:
            exercise(row, Path(temp), reader, stats)
    check(
        stats["missing_only"] > 0 and stats["grids"] > 0, "Expected edge and grid cases"
    )
    return {
        "exporter_sha256": sha256((HERE / "reader_export.js").read_bytes()).hexdigest(),
        **stats,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--reader", type=Path, help="Optional trusted local demo-villa executable"
    )
    p.add_argument(
        "--receipt", type=Path, help="Save aggregate counts to a new JSON file"
    )
    args = p.parse_args()
    result = json.dumps(
        replay(args.reader.resolve() if args.reader else None), indent=2, sort_keys=True
    )
    if args.receipt:
        with args.receipt.open("x", encoding="utf-8") as file:
            print(result, file=file)
    print(result)
