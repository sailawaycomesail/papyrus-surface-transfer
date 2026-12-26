# SPDX-License-Identifier: MIT
"""Rebuild the pinned 20260918 preflight index from a local catalog and metadata-only mirror."""

import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path

CATALOG_SHA = "0a354596fb522753a1099151794b5b86b0090317c6813d78ebc1846549238876"
BUCKET = "s3://vesuvius-challenge-open-data/"
LABEL_SET = "20260918"


def require(ok):
    if not ok:
        raise ValueError(
            "Input does not match the pinned catalog or expected descriptor structure"
        )


def segments(path):
    # Stream the pinned text layout to avoid materializing the entire catalog.
    with path.open("rb") as f:
        compressed = f.read(2) == b"\x1f\x8b"
    opener = gzip.open if compressed else open
    digest = hashlib.sha256()
    with opener(path, "rb") as f:
        for block in iter(lambda: f.read(262144), b""):
            digest.update(block)
    require(digest.hexdigest() == CATALOG_SHA)
    with opener(path, "rb") as f:
        for line in f:
            if not re.fullmatch(rb'        "[0-9]{14}": \{\n', line):
                continue
            chunk = [b"{"]
            for line in f:
                if line.rstrip() in (b"        },", b"        }"):
                    break
                chunk.append(line)
            if not any(b'"ink-labels"' in line for line in chunk):
                continue
            row = json.loads(b"".join(chunk) + b"}")
            if "long_id" in row:
                yield row


def descriptor(root, key):
    path = root / key
    require(path.is_file() and not path.is_symlink())
    with path.open("rb") as source:
        data = source.read(65537)
    require(0 < len(data) <= 65536)
    return hashlib.sha256(data).hexdigest(), json.loads(data)


def pair(root, row, label, renders):
    info = label["creation_info"]
    t = info["target"]
    sid, sample, long_id = row["id"], row["sample_id"], row["long_id"]
    require(
        (t["atlas_sample"], t["atlas_segment"], t["volume"])
        == (sample, long_id, label["parameters"]["target_volume"])
    )
    base = f"{sample}/segments/{long_id}/"
    [old] = [x for x in renders if BUCKET + x["origins"][0]["path"] == t["render"]]
    newer_key = old["properties"]["superseded_by"]["path"]
    [new] = [x for x in renders if x["origins"][0]["path"] == newer_key]
    require(old is not new)
    lk = label["origins"][0]["path"] + "inklabels.zarr"
    require(
        lk.startswith(base + "ink-labels/")
        and lk.endswith("/" + LABEL_SET + "/inklabels.zarr")
    )
    ld, lv = descriptor(root, lk + "/zarr.json")
    require((lv["zarr_format"], lv["node_type"]) == (3, "group"))
    attr = lv["attributes"]
    offset = info.get("geometry", {}).get("canvas_offset_yx")
    registration = label["properties"]["registration"]
    require((registration == "native") == (offset is None))
    if offset is not None:
        rep = attr["ink_republish"]
        require(rep["canvas_offset_yx"] == offset and rep["asset"] == "inklabels")
        require(
            all(
                rep[k] == t[k]
                for k in ("atlas_sample", "atlas_segment", "resolution_um")
            )
        )

    def render(entry):
        key = entry["origins"][0]["path"].rstrip("/")
        require(key.startswith(base + "surface-volumes/") and key.endswith(".zarr"))
        ah, attrs = descriptor(root, key + "/.zattrs")
        zh, z = descriptor(root, key + "/0/.zarray")
        require(
            z["zarr_format"] == 2
            and z["shape"] == [attrs["num_slices"], *reversed(attrs["canvas_size"])]
        )
        return {
            "key": key,
            "shape_zyx": z["shape"],
            "zattrs_sha256": ah,
            "zarray_sha256": zh,
        }

    expected = render(old)
    expected["retain_until"] = old["properties"]["superseded_by"]["retain_until"]
    replacement = render(new)
    require(
        expected["shape_zyx"][1:] == attr["canvas_size"] != replacement["shape_zyx"][1:]
    )
    return {
        "segment": sid,
        "sample": sample,
        "volume": t["volume"],
        "resolution_um": t["resolution_um"],
        "registration": registration,
        "canvas_offset_yx": offset,
        "labels": {"key": lk, "zarr_json_sha256": ld, "canvas_yx": attr["canvas_size"]},
        "target": expected,
        "replacement": replacement,
    }


def build(catalog, root):
    rows = []
    seen = 0
    for row in segments(catalog):
        for entry in row["data"]:
            if (
                entry["type"] != "ink-labels"
                or entry["parameters"].get("label_set") != LABEL_SET
            ):
                continue
            seen += 1
            renders = [
                r
                for r in row["data"]
                if r["type"] == "layers-zarr"
                and r["parameters"].get("target_volume")
                == entry["parameters"]["target_volume"]
            ]
            require(len(renders) in (1, 2))
            if len(renders) == 2:
                rows.append(pair(root, row, entry, renders))
    require(seen == 33 and len(rows) == 16 and len({r["segment"] for r in rows}) == 16)
    require(len({r["labels"]["zarr_json_sha256"] for r in rows}) == 16)
    return {
        "schema": 1,
        "source": BUCKET + "metadata.json",
        "catalog_uncompressed_sha256": CATALOG_SHA,
        "label_set": LABEL_SET,
        "attribution": "Vesuvius Challenge and contributors, CC BY-NC 4.0. Selected metadata and descriptor hashes.",
        "pairs": sorted(rows, key=lambda r: (r["sample"], r["segment"])),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalog", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    print(json.dumps(build(args.catalog, args.root), indent=2, sort_keys=True))
