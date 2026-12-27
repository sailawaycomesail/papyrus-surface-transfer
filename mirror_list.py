# SPDX-License-Identifier: MIT
"""Rebuild the December 2026 Vesuvius pair inventory from public S3 metadata.

Use --output NEW --fetch once, then --output NEW to replay the saved evidence offline.
The live run uses about 26 MB of listings and descriptors, no image or annotation
payloads. Historical availability can change. A different snapshot fails verification.
Preserve the Vesuvius Challenge CC BY-NC 4.0 credits. Prepared with OpenAI Codex.
"""

import argparse
import hashlib
import http.client
import json
from pathlib import Path
import re
import ssl
from urllib.parse import urlencode
from xml.etree import ElementTree as ET

from canvas_guard import Refused, index
from historical_reader import cases
import mirror_s3 as s3

DIGEST = "ad29a0f55bad75a1b879cef3d5918e84fe158f3d2917d5b0e3e1f2ff3d093b73"
PAGE_LIMIT = 800000
HEADER_LIMIT = 4096


def require(ok, message="Inventory changed. Do not replace a pinned snapshot."):
    if not ok:
        raise ValueError(message)


def encode(doc, pretty=False):
    text = (
        json.dumps(doc, indent=2) if pretty else json.dumps(doc, separators=(",", ":"))
    )
    return (text + "\n").encode("ascii")


def pin(data):
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def page(prefix, count, token):
    query = {"list-type": "2", "prefix": prefix, "max-keys": str(count)}
    if token is not None:
        query["continuation-token"] = token
    conn = http.client.HTTPSConnection(
        s3.HOST, timeout=s3.TIMEOUT, context=ssl.create_default_context()
    )
    try:
        conn.request(
            "GET", "/?" + urlencode(query), headers={"Accept-Encoding": "identity"}
        )
        with conn.getresponse() as reply:
            require(
                reply.status == 200
                and "Content-Range" not in reply.headers
                and "Content-Encoding" not in reply.headers,
                "No complete listing response.",
            )
            raw = reply.read(PAGE_LIMIT + 1)
            require(0 < len(raw) <= PAGE_LIMIT, "Invalid listing size.")
            return raw
    finally:
        conn.close()


def descriptor(key, item):
    require(
        key.endswith(("/zarr.json", "/2/.zarray")) and 0 < item["size"] <= HEADER_LIMIT
    )
    # Only the pinned schema builds keys. Listing contents never decide what to fetch.
    conn = http.client.HTTPSConnection(
        s3.HOST, timeout=s3.TIMEOUT, context=ssl.create_default_context()
    )
    try:
        conn.request(
            "GET",
            "/" + key,
            headers={
                "Accept-Encoding": "identity",
                "x-amz-checksum-mode": "ENABLED",
                "If-Match": '"' + item["etag"] + '"',
            },
        )
        with conn.getresponse() as reply:
            h = s3._headers(reply)
            require(h["size"] == item["size"] and h["etag"] == item["etag"])
            raw = reply.read(h["size"] + 1)
            s3.verify(raw, h)
            return raw
    finally:
        conn.close()


class Archive:
    def __init__(self, root, online):
        self.root = root
        self.online = online
        require(
            not any(p.is_symlink() for p in (root, *root.parents)),
            "Use a directory without symlinks.",
        )
        if online:
            root.mkdir(mode=0o700, parents=False, exist_ok=False)
        require(root.is_dir(), "A saved inventory directory is required for replay.")

    def record(self, name, limit, produce):
        path = self.root
        for part in name.split("/"):
            require(re.fullmatch("[A-Za-z0-9_.-]+", part) and part not in (".", ".."))
            path = path / part
            require(not path.is_symlink(), "Unexpected link in inventory.")
        if self.online:
            data = produce()
            require(0 < len(data) <= limit)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(data)
        else:
            require(
                path.is_file() and 0 < path.stat().st_size <= limit,
                "Invalid or missing inventory record.",
            )
            with path.open("rb") as f:
                data = f.read(limit + 1)
            require(0 < len(data) <= limit)
        return data

    def result(self, name, data):
        require(
            self.record(name, len(data), lambda: data) == data,
            "Saved output differs from replay.",
        )


def parse_page(raw, prefix, count, token):
    require(raw.startswith(b"<?xml") and b"<!" not in raw and b"\x00" not in raw)
    root = ET.fromstring(raw)
    require(root.tag == "{http://s3.amazonaws.com/doc/2006-03-01/}ListBucketResult")
    require(root.findtext("{*}Name") == "vesuvius-challenge-open-data")
    require(
        root.findtext("{*}Prefix") == prefix
        and root.findtext("{*}MaxKeys") == str(count)
    )
    require(root.findtext("{*}ContinuationToken") == token)
    entries = root.findall("{*}Contents")
    require(
        root.findtext("{*}KeyCount") == str(len(entries)) and 0 < len(entries) <= count
    )
    result = {}
    for entry in entries:
        key = entry.findtext("{*}Key")
        require(key and key.startswith(prefix))
        rel = key[len(prefix) :]
        require(
            rel
            and rel not in result
            and not any(t in ("", ".", "..") for t in rel.split("/"))
        )
        require(
            entry.findtext("{*}ChecksumAlgorithm") == "CRC64NVME"
            and entry.findtext("{*}ChecksumType") == "FULL_OBJECT"
        )
        size = entry.findtext("{*}Size", "")
        require(re.fullmatch("[1-9][0-9]{0,6}", size) and int(size) <= s3.LIMIT)
        result[rel] = {"size": int(size), "etag": s3._etag(entry.findtext("{*}ETag"))}
    more = root.findtext("{*}IsTruncated")
    nxt = root.findtext("{*}NextContinuationToken")
    require(
        (more == "false" and nxt is None)
        or (more == "true" and nxt and len(nxt) < 4096 and nxt != token)
    )
    return result, nxt


def listing(store, seg, prefix, capacity, labels=False):
    count = 90 if labels else 1000
    token = None
    merged = {}
    for n in range((capacity + count - 1) // count):
        name = f"metadata/{seg}.xml" if labels else f"pages/{seg}-{n:02d}.xml"
        raw = store.record(
            name, PAGE_LIMIT, lambda token=token: page(prefix, count, token)
        )
        entries, token = parse_page(raw, prefix, count, token)
        require(merged.keys().isdisjoint(entries))
        merged.update(entries)
        require(len(merged) <= capacity)
        if token is None:
            return merged
    raise ValueError("Truncated inventory. Stop before using any result.")


def image_records(store, row):
    seg = row["segment"]
    prefix = row["target"]["key"] + "/2/"
    z, h, w = row["target"]["shape_zyx"]
    ny, nx = (h + 511) // 512, (w + 511) // 512
    items = listing(store, seg, prefix, ny * nx + 1)
    key = prefix + ".zarray"
    item = items.pop(".zarray")
    raw = store.record(
        f"metadata/{seg}-L2.json", HEADER_LIMIT, lambda: descriptor(key, item)
    )
    array = json.loads(raw)
    require(
        len(raw) == item["size"] and array["shape"] == [z, (h + 3) // 4, (w + 3) // 4]
    )
    require(
        array["chunks"] == [z, 128, 128]
        and array["dtype"] == "|u1"
        and array["order"] == "C"
    )
    sep = array.get("dimension_separator", ".")
    require(sep in (".", "/"))
    spec = dict(
        level2_shape=array["shape"],
        chunks=array["chunks"],
        dtype=array["dtype"],
        compressor=array["compressor"],
        order=array["order"],
        sep=sep,
        **pin(raw),
    )
    tiles = {}
    for rel, meta in items.items():
        parts = rel.split(sep)
        require(
            len(parts) == 3
            and parts[0] == "0"
            and all(re.fullmatch("0|[1-9][0-9]{0,3}", k) for k in parts)
        )
        y, x = map(int, parts[1:])
        require(0 <= y < ny and 0 <= x < nx)
        require(array["compressor"] is not None or meta["size"] == z * 128 * 128)
        tiles[y * nx + x] = [meta["size"], meta["etag"]]
    # Explicitly sort row-major before making string keys for JSON.
    images = {
        "segment": seg,
        "prefix": prefix,
        "sep": sep,
        "ny": ny,
        "nx": nx,
        "objects": {str(k): tiles[k] for k in sorted(tiles)},
    }
    return key, spec, images


def annotations(store, row, case):
    seg = row["segment"]
    prefix = row["labels"]["key"].rsplit("/", 1)[0] + "/"
    items = listing(store, seg, prefix, 90, True)
    require(len(items) == 13 * len(case["arrays"]))
    heads = {}
    extras = {}
    labels = []
    for role in case["arrays"]:
        require(role in ("inklabels", "supervision", "validation"))
        path = role + ".zarr/"
        payload = path + "0/c/0/0"
        item = items[payload]
        raw = store.record(
            f"heads/{seg}/{role}.json",
            512,
            lambda payload=payload: encode(s3.head(prefix + payload)),
        )
        response = s3._metadata(json.loads(raw))
        require(response["etag"] == item["etag"] and response["size"] == item["size"])
        heads[role] = response["crc64"]
        for level in range(6):
            suffix = path + str(level) + "/zarr.json"
            described = items[suffix]
            raw = store.record(
                f"extra/{seg}/{suffix}",
                HEADER_LIMIT,
                lambda suffix=suffix, described=described: descriptor(
                    prefix + suffix, described
                ),
            )
            require(len(raw) == described["size"])
            a = json.loads(raw)
            require(a["node_type"] == "array" and a["zarr_format"] == 3)
            if level:
                extras[suffix] = pin(raw)
                continue
            require(pin(raw)["sha256"] == case["extras"][suffix])
            shape = a["shape"]
            grid = a["chunk_grid"]["configuration"]["chunk_shape"]
            inner = a["codecs"][0]["configuration"]["chunk_shape"]
            require(
                shape == row["labels"]["canvas_yx"]
                and len(grid) == 2
                and all(g >= x for g, x in zip(grid, shape))
            )
            require(a["codecs"][0]["name"] == "sharding_indexed")
            labels.append(
                {
                    "role": role,
                    "shape": shape,
                    "grid": grid,
                    "inner": inner,
                    "keys": [payload],
                    "size": item["size"],
                    "algorithm": "CRC64NVME",
                    "kind": "FULL_OBJECT",
                    "etag": '"' + item["etag"] + '"',
                }
            )
    return prefix, labels, heads, extras, len(items)


def rebuild(root, online=False):
    rows = index()
    records = cases()
    require(len(rows) == len(records) == 16)
    store = Archive(root, online)
    inventory = []
    images = {}
    extra = {}
    crc = {}
    for row in rows:
        seg = row["segment"]
        key, desc, images[seg] = image_records(store, row)
        prefix, roles, crc[seg], extra[seg], n = annotations(store, row, records[seg])
        inventory.append(
            {
                "segment": seg,
                "sample": row["sample"],
                "label_prefix": prefix,
                "image": key,
                "descriptor": desc,
                "roles": roles,
                "other": [],
                "all_objects": n,
            }
        )
    require(sum(map(len, crc.values())) == 42 and sum(map(len, extra.values())) == 210)
    require(sum(len(r["objects"]) for r in images.values()) == 58684)
    canonical = json.dumps(
        [inventory, images, extra, crc], sort_keys=True, separators=(",", ":")
    ).encode("ascii")
    require(hashlib.sha256(canonical).hexdigest() == DIGEST)
    for seg, doc in images.items():
        store.result("images/" + seg + ".json", encode(doc))
    for name, values in [
        ("inventory", inventory),
        ("extra", extra),
        ("annotation-crc", crc),
    ]:
        store.result(name + ".json", encode(values, True))
    print(
        "16 segments, 58,684 level-2 image objects, 42 annotation shards, 210 additional headers."
    )
    print("Inventory verified.", DIGEST)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output",
        required=True,
        type=Path,
        help="New directory for acquisition, existing directory for offline replay.",
    )
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Acquire pinned metadata from public S3. Requires a new directory.",
    )
    args = p.parse_args()
    try:
        rebuild(args.output, args.fetch)
    except (
        ValueError,
        IndexError,
        KeyError,
        TypeError,
        OSError,
        Refused,
        ET.ParseError,
        http.client.HTTPException,
    ):
        p.exit(
            1,
            "STOP. Check the S3 snapshot, local evidence and output directory. Discard incomplete inventories.\n",
        )
