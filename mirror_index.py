# SPDX-License-Identifier: MIT
"""Pack a dated public object listing. No image or annotation payloads are needed."""

import argparse
import base64
import json
from pathlib import Path
import re
from struct import Struct

from canvas_guard import index, sha
from historical_reader import cases, require

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results" / "mirror"
MANIFEST = DATA / "listing.json"
PIN = "a0ffdab3fa7af0bc38f8f0a95b9c38c244fe83d4462507cee54a1367434b4024"
# Fixed-width (length, ETag) entries in tile row order. Zero length is reserved
# for locations absent from this listing. There is no inferred zero pixel.
ENTRY = Struct("<I16s")
DEMO = "20250919125754"
CROPS = "69b10e19c6385d03516da67c2694c1f0be13765271b414f639ee754f00b1eec6"
CREDIT = "Vesuvius Challenge and contributors, CC BY-NC 4.0. Public object metadata and derived measurements. Prepared with OpenAI Codex."


def text(data):
    return (
        json.dumps(data, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
        + "\n"
    )


def profile_data():
    raw = MANIFEST.read_bytes().replace(b"\r\n", b"\n")
    require(sha(raw) == PIN, "Restore the matching results/mirror/listing.json.")
    return json.loads(raw)["profiles"]


def unpack(profile):
    raw = base64.b64decode(profile["tiles"], validate=True)
    ny, nx = profile["grid"]
    require(len(raw) == ny * nx * ENTRY.size, "Unexpected inventory length.")
    return [(n, token.hex()) for n, token in ENTRY.iter_unpack(raw)]


def stored(key):
    require(re.fullmatch(r"[0-9a-f]{32}", key), "Unsupported object identifier.")
    return key


def demo_proofs():
    b = (
        (ROOT / "results" / "readerstart" / "crop-inputs.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    require(sha(b) == CROPS, "Restore the historical crop manifest.")
    q = json.loads(b)
    require(
        len(q["fields"]) == 78 and q["segment"] == DEMO, "Unexpected example roster."
    )
    return q


def build(folder):
    def read(k):
        return json.loads((folder / k).read_bytes())

    labels = read("inventory.json")
    label_crc = read("annotation-crc.json")
    extra = read("extra.json")
    fields = demo_proofs()
    rows = index()
    ids = {r["segment"] for r in rows}
    require(
        len(labels) == len(ids) == 16
        and {s["segment"] for s in labels} == set(label_crc) == set(extra) == ids,
        "Wrong segment inventory.",
    )
    profiles = {}
    for r in rows:
        sid = r["segment"]
        spec = next(s for s in labels if s["segment"] == sid)
        listing = read(f"images/{sid}.json")
        raw = (folder / "metadata" / (sid + "-L2.json")).read_bytes()
        meta = json.loads(raw)
        d, h, w = meta["shape"]
        ny, nx = (h + 127) // 128, (w + 127) // 128
        sep = meta["dimension_separator"]
        tp = r["target"]["key"] + "/2/"
        lp = r["labels"]["key"].rsplit("/", 1)[0] + "/"
        require(
            listing["prefix"] == tp
            and spec["label_prefix"].rstrip("/") + "/" == lp
            and listing["segment"] == sid,
            "Mixed render versions.",
        )
        require(
            [ny, nx] == [listing["ny"], listing["nx"]]
            and sep == listing["sep"]
            and sep in ("/", ".")
            and meta["chunks"] == [d, 128, 128]
            and 0 < d <= 128
            and d == r["target"]["shape_zyx"][0],
            "Unknown tiling.",
        )
        require(
            meta["dtype"] == "|u1"
            and meta["order"] == "C"
            and meta["filters"] is None
            and meta["fill_value"] == 0
            and meta["compressor"] in (None, {"id": "blosc", "clevel": 3}),
            "Unknown array format.",
        )
        require(
            sha(raw) == spec["descriptor"]["sha256"]
            and len(raw) == spec["descriptor"]["size"],
            "Level 2 descriptor changed.",
        )
        data = bytearray(ENTRY.size * ny * nx)
        for k, (n, tag) in listing["objects"].items():
            require(
                str(int(k)) == k
                and 0 <= int(k) < ny * nx
                and 0 < n <= 2097152
                and (meta["compressor"] is not None or n == d * 128 * 128),
                "Unexpected listed tile.",
            )
            ENTRY.pack_into(data, int(k) * ENTRY.size, n, bytes.fromhex(stored(tag)))
        roles = cases()[sid]["arrays"]
        require(
            set(roles) == set(label_crc[sid]) == {s["role"] for s in spec["roles"]},
            "Mask count changed.",
        )
        ann = {}
        for s in spec["roles"]:
            name = s["role"]
            k = f"{name}.zarr/0/c/0/0"
            require(
                s["keys"] == [k]
                and 0 < s["size"] <= 2097152
                and s["shape"] == r["labels"]["canvas_yx"],
                "Unexpected annotation grid.",
            )
            ann[k] = {
                "size": s["size"],
                "etag": stored(s["etag"].strip('"')),
                "crc64": label_crc[sid][name],
            }
            require(
                len(base64.b64decode(ann[k]["crc64"], validate=True)) == 8, "Bad CRC."
            )
            if sid == DEMO:
                ann[k]["sha256"] = fields["shared"][lp + k]["sha256"]
        ex = extra[sid]
        require(
            set(ex) == {f"{a}.zarr/{l}/zarr.json" for a in roles for l in range(1, 6)},
            "Missing annotation headers.",
        )
        for obj in ex.values():
            require(
                set(obj) == {"sha256", "size"}
                and 0 < obj["size"] <= 65536
                and re.fullmatch("[0-9a-f]{64}", obj["sha256"]),
                "Bad descriptor.",
            )
        known = {}
        if sid == DEMO:
            for field in fields["fields"]:
                y, x = field["origin"]
                i = (y // 128) * nx + x // 128
                require(
                    str(i) in listing["objects"], "An example tile has disappeared."
                )
                known[str(i)] = field["image"]
        profiles[sid] = {
            "shape": [d, h, w],
            "grid": [ny, nx],
            "separator": sep,
            "listed": len(listing["objects"]),
            "level2": {"size": len(raw), "sha256": sha(raw)},
            "headers": ex,
            "annotations": ann,
            "known": known,
            "tiles": base64.b64encode(data).decode("ascii"),
        }
    return text(
        {
            "credit": CREDIT,
            "format": "Little-endian uint32 byte count, 16 ETag bytes per cell, row-major, base64. Absent keys have count 0 and are not interpreted.",
            "profiles": profiles,
        }
    ).encode()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--write",
        type=Path,
        help="Write candidate bytes to a new file instead of comparing",
    )
    a = p.parse_args()
    b = build(a.folder)
    if a.write:
        with a.write.open("xb") as f:
            f.write(b)
    else:
        require(
            sha(b) == PIN and b == MANIFEST.read_bytes(),
            "Different snapshot. Review the listing and do not silently repin.",
        )
    print(len(b), sha(b))
