"""Build a portable papyrus reader from a local continuous.py --context export.

For the six distributed fields, use --verify or --build in the full repository.
A local export needs only NumPy, tifffile, the three templates and DATA.md.
"""

from __future__ import annotations

import argparse
import base64
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results" / "reader"
SOURCE = "https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.7.0"
WEIGHTS = "e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab"
OFFSETS = ((np.arange(21) * 4 + 13 + 1.5 - 54) * (2.399 / 9.362)).tolist()
GRIDS = {
    "w016": ("PHerc0139", "20261223220525", 7020, 7220),
    "46527": ("PHerc0814", "20261223201937", 2130, 3455),
}
PREVIEW = ("w016-fresh-2", "46527-edge")
TYPE = ("id", "case", "sample", "volume", "origin", "shape", "group", "supported")
SINGLE = "Single pass without test-time augmentation"
D4 = "Eight restored in-plane logits averaged before sigmoid"


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(a):
    return sha256(np.ascontiguousarray(a)).hexdigest()


def read(root, name):
    return json.loads((root / name).read_bytes())


def rectangle(origin, shape, bounds, limit=1024):
    require(
        isinstance(origin, list)
        and isinstance(shape, list)
        and len(origin) == len(shape) == 2
        and all(type(i) is int for i in [*origin, *shape])
        and all(
            0 <= o and 1 <= n <= limit and o + n <= b
            for o, n, b in zip(origin, shape, bounds, strict=True)
        ),
        "Out-of-bounds rectangle",
    )


def local(folder):
    """Check the local receipt, strip context padding and expose no local file names."""
    folder = Path(folder)
    meta = read(folder, "map.json")
    require(
        meta.get("mode") == "local" and "context" in meta["arrays"],
        "Run continuous.py with --checkpoint and --context to retain all 21 planes",
    )
    case = meta["case"]
    require(case in GRIDS, "Unknown surface")
    sample, volume, h, w = GRIDS[case]
    rc, hw = meta["origin_rc"], meta["shape_rc"]
    rectangle(rc, hw, (h, w))
    require(
        meta["sample"] == sample
        and meta["volume"] == volume
        and meta["ct_plane"] == 10
        and meta["ct_offsets_voxels"] == OFFSETS
        and meta["window_px"] == 128
        and meta["stride_px"] == 64
        and meta["weights_sha256"] == WEIGHTS
        and meta["augmentation"] in ("none", "D4 mean logit"),
        "Unexpected CT or model settings",
    )
    context = meta["input"]["context_rc"]
    rectangle(context[:2], context[2:], (h, w), 1280)
    r, c = rc[0] - context[0], rc[1] - context[1]
    require(
        r >= 0 and c >= 0 and r + hw[0] <= context[2] and c + hw[1] <= context[3],
        "Crop outside its context",
    )
    area = np.s_[r : r + hw[0], c : c + hw[1]]

    def image(name, kind="u1", axes="YX"):
        path = folder / (name + ".tif")
        shape = tuple(context[2:] if name.startswith("context") else hw)
        if axes != "YX":
            shape = (21 if axes == "ZYX" else 3, *shape)
        info = meta["arrays"][name]
        require(
            info["axes"] == axes
            and info["shape"] == list(shape)
            and info["dtype"] == np.dtype(kind).name,
            "Wrong metadata for " + name,
        )
        with tifffile.TiffFile(path) as f:
            require(
                len(f.pages) == (shape[0] if len(shape) == 3 else 1)
                and all(
                    q.shape == shape[-2:] and q.dtype == np.dtype(kind) for q in f.pages
                ),
                "Unexpected TIFF dimensions or type in " + name,
            )
            a = f.asarray()
        require(
            a.shape == shape
            and a.dtype == np.dtype(kind)
            and digest(a) == info["array_sha256"],
            "Changed local TIFF " + name,
        )
        return a

    block = image("context", axes="ZYX")
    geom = image("context-support")
    require(
        digest(block) == meta["input"]["arrays"]["stack"]
        and digest(geom == 255) == meta["input"]["arrays"]["support"]
        and np.isin(geom, [0, 255]).all(),
        "Context input mismatch",
    )
    valid = geom[area] == 255
    support = image("support")
    use = support == 255
    count = image("coverage")
    xyz = image("xyz", "<f4", "CYX")
    stack = np.ascontiguousarray(block[(slice(None), *area)])
    require(
        np.array_equal(image("surface"), stack[10]) and not stack[:, ~valid].any(),
        "CT plane or mask mismatch",
    )
    require(
        np.isfinite(xyz[:, valid]).all()
        and (xyz[:, valid] >= 0).all()
        and np.isnan(xyz[:, ~valid]).all(),
        "Invalid coordinates",
    )
    a = {"stack": stack, "xyz": xyz, "count": count, "support": use.astype("u1")}
    require(
        use.any()
        and np.isin(support, [0, 255]).all()
        and not (use & ~valid).any()
        and int(use.sum()) == meta["supported_pixels"]
        and np.array_equal(use, count > 0)
        and count.max() <= 9,
        "Coverage mismatch",
    )
    for name, field in [
        ("blended", "score"),
        ("isolated", "isolated"),
        ("spread", "spread"),
    ]:
        v = image(field, "<f4")
        ok = np.isfinite(v)
        require(
            np.isnan(v[~ok]).all()
            and (v[ok] >= 0).all()
            and (v[ok] <= (0.5 if name == "spread" else 1.0)).all(),
            "Invalid " + name,
        )
        if name == "isolated":
            require(
                not (ok & ~valid).any()
                and int((ok & use).sum()) == meta["comparison_pixels"],
                "Bad isolated coverage",
            )
        else:
            require(np.array_equal(ok, use), "Bad support for " + name)
        a[name] = v
    require(
        np.array_equal(image("ink"), (255 * np.nan_to_num(a["blended"])).astype("u1")),
        "Incorrect byte encoding",
    )
    return {
        "id": case + "-local",
        "case": case,
        "sample": sample,
        "volume": volume,
        "origin": rc,
        "shape": hw,
        "group": "local",
        "supported": int(use.sum()),
        "method": SINGLE if meta["augmentation"] == "none" else D4,
    }, a


def section_data(root, record, a, entry):
    name = record["id"]
    require(
        entry["case"] == record["case"]
        and entry["id"] == name
        and entry["radius"] == 80,
        "Section identity",
    )
    with np.load(root / (name + "-sections.npz"), allow_pickle=False) as f:
        b = dict(f)
    expected = {
        "common",
        "previous",
        "unchanged",
        "axial",
        "xy",
        "trace_smooth",
        "trace_unchanged",
        "trace_axial",
    }
    require(
        set(b) == expected and {k: digest(v) for k, v in b.items()} == entry["arrays"],
        "Section arrays changed",
    )
    h, w = record["shape"]
    valid = a["support"].astype(bool)
    smooth = entry["inputs"]["smooth"]
    require(
        smooth["stack"] == digest(a["stack"])
        and smooth["mask"] == digest(valid)
        and smooth["centers"] == digest(np.nan_to_num(a["xyz"].transpose(1, 2, 0))),
        "Wrong geometry or stack",
    )
    for k in ("common", "previous", "unchanged", "axial"):
        require(b[k].dtype == np.uint8 and b[k].shape == (h, w), "Bad auxiliary raster")
    require(
        np.isin(b["common"], [0, 1]).all()
        and not (b["common"].astype(bool) & ~valid).any()
        and int(b["common"].sum()) == entry["metrics"]["common"],
        "Comparison mask mismatch",
    )
    anchors = entry["anchors"]
    require(
        [q["local_rc"] for q in anchors]
        == [[h * i // 4, w * j // 4] for i in (1, 2, 3) for j in (1, 2, 3)],
        "Wrong anchor layout",
    )
    count = 0
    offsets = {"smooth": 0, "unchanged": 0, "axial": 0}
    for q in anchors:
        r, c = q["local_rc"]
        if not valid[r, c]:
            require(q["index"] is None, "Missing point received a slice")
            continue
        xyz = a["xyz"][:, r, c]
        require(
            q["index"] == count
            and q["surface_xyz"] == xyz.tolist()
            and q["center_xyz"] == np.rint(xyz).astype(int).tolist(),
            "XY location mismatch",
        )
        count += 1
        for m, k in offsets.items():
            j, n = q["segments"][m]
            require(k == j and n >= 0, "Misaligned trace array")
            offsets[m] += n
    require(
        b["xy"].shape == (count, 161, 161) and b["xy"].dtype == np.uint8, "Bad XY array"
    )
    for m, n in offsets.items():
        v = b["trace_" + m]
        require(
            v.dtype == np.dtype("<f4") and v.shape == (n, 4) and np.isfinite(v).all(),
            "Bad intersection",
        )
    a.update(b)
    record["anchors"] = anchors
    record["corr"] = {m: entry["metrics"][m]["stack"] for m in offsets}


def encode(a):
    return base64.b64encode(np.ascontiguousarray(a)).decode("ascii")


def document(rows):
    """Use base64 for numeric buffers. Decode just the selected field in the browser."""
    data = []
    buffers = []
    for i, (header, arrays) in enumerate(rows):
        info = dict(header)
        info["buffers"] = {}
        for key in sorted(arrays):
            a = arrays[key]
            require(
                a.dtype in (np.dtype("u1"), np.dtype("<f4")),
                "Unexpected embedded dtype",
            )
            slot = f"raw-{i}-{len(info['buffers'])}"
            buffers.append(
                '<script type="application/octet-stream" id="'
                + slot
                + '">'
                + encode(a)
                + "</script>"
            )
            info["buffers"][key] = [slot, a.dtype.itemsize, int(a.size)]
        data.append(info)
    meta = {
        "fields": data,
        "offsets": OFFSETS,
        "source": SOURCE,
        "credit": (HERE / "DATA.md").read_text(encoding="utf-8"),
    }
    text = (HERE / "reader.html.in").read_text(encoding="utf-8")
    for key, body in [
        (
            "METADATA",
            json.dumps(
                meta, ensure_ascii=True, separators=(",", ":"), allow_nan=False
            ).replace("<", r"\u003c"),
        ),
        ("EXPORT", (HERE / "reader_export.js").read_text(encoding="utf-8")),
        ("APPLICATION", (HERE / "reader_app.js").read_text(encoding="utf-8")),
        ("DATA", "\n".join(buffers)),
    ]:
        tag = "/*" + key + "*/"
        require(text.count(tag) == 1, "Template marker " + key)
        text = text.replace(tag, body)
    return text.encode("utf-8")


def pages(root=ROOT):
    from reader_data import load, verify

    records = verify(root)
    areas = read(root, "sections.json")
    require(len(records) == 6 and len(areas) == 6, "Need the six documented fields")
    rows = []
    for row in records:
        header = {k: row[k] for k in TYPE}
        header["method"] = SINGLE
        a = load(root / (row["id"] + ".npz"))
        section_data(root, header, a, areas[row["id"]])
        rows.append((header, a))
    small = [v for v in rows if v[0]["id"] in PREVIEW]
    require(len(small) == 2, "Preview fields missing")
    yield "pocket.html", document(small)
    yield "reader.html", document(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--verify",
        action="store_true",
        help="Rebuild both published pages in memory and verify exact bytes",
    )
    g.add_argument(
        "--build", action="store_true", help="Build both pages in a new folder"
    )
    g.add_argument(
        "--from-export",
        type=Path,
        help="Turn a continuous.py --context output into one HTML page",
    )
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.verify:
        if args.output:
            p.error("No output path needed for --verify")
        for name, data in pages():
            require((ROOT / name).read_bytes() == data, "Changed " + name)
            print(name, len(data), sha256(data).hexdigest())
        return
    out = args.output
    if not out:
        p.error("Specify --output")
    if args.from_export:
        data = document([local(args.from_export)])
        out.parent.mkdir(exist_ok=True, parents=True)
        with out.open("xb") as f:
            f.write(data)
        print("Local reader", len(data), "bytes")
        return
    out.mkdir(exist_ok=False, parents=True)
    for name, data in pages():
        with (out / name).open("xb") as f:
            f.write(data)
        print(name, len(data), sha256(data).hexdigest())


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise SystemExit(str(exc)) from exc
